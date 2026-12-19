"""Audit preselected components on the four reserved partitions, without choosing weights here"""

import json
from pathlib import Path
import numpy as np
from compare import get, blend
from common import load, Groups
from rerank import rerank
from refine import delta, mixed


def audit():
    cfg = json.loads(Path(__file__).with_name("ensemble.json").read_text())
    m = np.load("meta.npz")
    mask = m["day"] == 4
    g = Groups(m["group"][mask])
    y = m["y"][mask]
    a = load()
    e = a[(a["day"] == 4) & (a["use"] > 0)]
    del a
    # Group likely related searches conservatively. Inexact proxy for a buyer
    r = e[g.st]
    keys = np.column_stack(
        [
            r["loc"],
            r["views"],
            r["vcat"],
            np.nan_to_num(r["median"], nan=-1),
            np.where(r["views"] > 0, 0, r["query"] + 1),
        ]
    )
    _, idx = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(idx)
    all_scores = []
    for seed in range(2510, 2514):
        mode = f"r{seed}"
        p = get(cfg["models"], 4, "_" + mode)
        v2 = blend(g, p[:3], "z", [2, 1, 1])
        v4 = blend(g, p, "z", cfg["weights"]) + rerank(mode)
        s = v4 + delta(mode, 4)
        with np.load(f"new_{mode}.npz") as pack:
            pieces = dict(
                v2=v2,
                v4=v4,
                v5=s,
                without_mixed=s - mixed(g, e["p"]),
                without_lex=s - np.load("lp4.npy"),
                without_penalty=s - pack["negative"],
                without_transfer=s - pack["affinity"],
                without_reaction=s - pack["reaction"],
            )
        all_scores.append([g.ndcg(y, z) for z in pieces.values()])
    avg = np.mean(all_scores, axis=0)
    out = {"average": dict(zip(pieces, avg.mean(axis=1))), "blocks": len(counts)}
    for j, k in enumerate(["v2", "v4"]):
        rng = np.random.default_rng(2026)
        dif = np.bincount(idx, weights=avg[2] - avg[j])
        res = []
        for _ in range(40):
            bs = rng.integers(len(counts), size=(100, len(counts)))
            res.extend(dif[bs].sum(1) / counts[bs].sum(1))
        out["paired_gain_vs_" + k] = np.quantile(res, [0.025, 0.975]).tolist()
    report = json.dumps(out, indent=2)
    print(report)
    Path(__file__).with_name("audit.json").write_text(report)


if __name__ == "__main__":
    audit()
