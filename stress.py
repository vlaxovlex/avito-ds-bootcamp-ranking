"""Evaluate the fixed ensemble under a four-day item-view delay on the held-out partitions"""

import json
from pathlib import Path
import numpy as np
from common import load, Groups
from compare import blend
from fit2 import matrix
from serve import load_predictor, NO_CONTEXT
from history import censor
from rerank import rerank
from refine import delta
from transfer import transfer


def run():
    import torch

    torch.set_num_threads(4)
    cfg = json.loads(Path(__file__).with_name("ensemble.json").read_text())
    m = np.load("meta.npz")
    idx = np.flatnonzero(m["day"] == 4)
    g = Groups(m["group"][idx])
    y = m["y"][idx]
    seeds = [2510, 2511, 2512, 2513]
    b = load()
    b = b[b["day"] == 4].copy()
    b["vitem"][b["hitem"] < 96] = 0
    values = {s: [] for s in seeds}
    for name in cfg["models"]:
        folder = Path("validation_models")
        keys = [tuple(k) for k in json.loads((folder / (name + ".json")).read_text())]
        model = load_predictor(folder, name, keys, threads=6)
        X, _ = matrix([], idx, keys)
        censor(X, keys, g, np.full(len(idx), 4))
        for seed in seeds:
            with np.load(f"rep{seed}.npz") as pack:
                for j, (block, key) in enumerate(keys):
                    if block in NO_CONTEXT:
                        X[:, j] = pack[key]
            values[seed].append(model(X))
        print(name, flush=True)
    results = {}
    for seed, arr in values.items():
        name = f"r{seed}"
        v2 = blend(g, arr[:3], "z", [2, 1, 1])
        v4 = blend(g, arr, "z", cfg["weights"]) + rerank(name)
        with np.load(f"new_{name}.npz") as f:
            v5 = v4 + delta(name, 4) - f["affinity"] + transfer(b, 3, seed)
        results[seed] = {
            k: float(g.ndcg(y, v).mean()) for k, v in zip(("v2", "v4", "v5"), [v2, v4, v5])
        }
        print(seed, results[seed], flush=True)
    Path(__file__).with_name("stress.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
