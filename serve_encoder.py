"""Local CPU inference for a three-layer BERT. No remote model code"""

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F


class Encoder:
    def __init__(self, directory):
        tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tok.enable_truncation(max_length=32)
        tok.no_padding()
        w = load_file(str(directory / "model.safetensors"))
        for i in range(3):
            prefix = f"encoder.layer.{i}.attention.self."
            for attr in ["weight", "bias"]:
                w[prefix + "qkv." + attr] = torch.cat(
                    [w[prefix + k + "." + attr] for k in ("query", "key", "value")]
                )
        self.tok, self.w = tok, w

    def norm(self, x, k):
        w = self.w
        return F.layer_norm(x, (312,), w[k + ".weight"], w[k + ".bias"], 1.0e-12)

    def lin(self, x, k):
        w = self.w
        return F.linear(x, w[k + ".weight"], w[k + ".bias"])

    @torch.inference_mode()
    def encode(self, strings):
        tok, w = self.tok, self.w
        norm, lin = self.norm, self.lin
        ids = [v.ids for v in tok.encode_batch(strings)]
        lengths = np.array(list(map(len, ids)))
        order = np.argsort(lengths)
        result = np.empty((len(strings), 312), np.float32)
        for j in range(0, len(ids), 512):
            inds = order[j : j + 512]
            B, L = len(inds), int(lengths[inds[-1]])
            x = torch.tensor([ids[k] + [0] * (L - len(ids[k])) for k in inds], dtype=torch.int64)
            mask = x[:, None, None, :] != 0
            h = (
                w["embeddings.word_embeddings.weight"][x]
                + w["embeddings.token_type_embeddings.weight"][0]
                + w["embeddings.position_embeddings.weight"][:L]
            )
            h = norm(h, "embeddings.LayerNorm")
            for layer in range(3):
                p = f"encoder.layer.{layer}."
                q, k, v = (
                    lin(h, p + "attention.self.qkv")
                    .view(B, L, 3, 12, 26)
                    .permute(2, 0, 3, 1, 4)
                    .unbind()
                )
                att = (
                    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                    .transpose(1, 2)
                    .reshape(B, L, 312)
                )
                if layer == 2:
                    att, h = att[:, :1], h[:, :1]
                h = norm(
                    h + lin(att, p + "attention.output.dense"), p + "attention.output.LayerNorm"
                )
                h = norm(
                    h + lin(F.gelu(lin(h, p + "intermediate.dense")), p + "output.dense"),
                    p + "output.LayerNorm",
                )
            result[inds] = F.normalize(h[:, 0], dim=-1).numpy()
        return result

    def features(self, q, titles, pp):
        ids = {s: i for i, s in enumerate(dict.fromkeys([q, *titles]))}
        emb = self.encode(list(ids))
        x = emb[[ids[t] for t in titles]]
        qcos = x @ emb[ids[q]]
        typ = x @ x.mean(axis=0)
        sim = x @ x.T
        np.fill_diagonal(sim, 0)
        hi = sim @ pp - pp * sim.sum(axis=1)
        near = np.clip((sim - 0.5) * 2, 0, 1) ** 4
        out = np.column_stack(
            [
                qcos,
                typ,
                sim.max(axis=1),
                (sim > 0.85).sum(axis=1),
                (near @ pp - near.sum(axis=1) * pp) / (0.02 + near.sum(axis=1)),
                hi / len(pp),
                np.std(qcos) * np.ones(len(pp)),
                sim.std(axis=1),
                near.sum(axis=1),
                (near @ qcos - near.sum(axis=1) * qcos) / (0.02 + near.sum(axis=1)),
            ]
        )
        keys = "cos typ max dup dp hi sd div mass dq".split()
        return {"em_" + k: v.astype("f4") for k, v in zip(keys, out.T)}
