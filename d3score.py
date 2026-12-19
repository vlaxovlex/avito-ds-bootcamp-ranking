"""Additional temporal transfer check. Models must be fitted on days 0-2"""

import sys, json
from pathlib import Path
import numpy as np
from common import Groups, load
from serve import load_predictor
from fit2 import matrix
from history import censor
from compare import blend
from rerank import bonus


def evaluate():
    import torch

    if "--make-context" in sys.argv:
        from repeats import split

        rows = load()
        b = rows[rows["day"] == 3]
        for seed in [613, 614, 615]:
            split(b, 3, seed, 3)
        del rows, b
    from refine import delta, generate, variants

    if "--make-context" in sys.argv:
        generate(3, variants(3), Path("validation_models/d3"), True)
    torch.set_num_threads(4)
    cfg = json.loads(Path(__file__).with_name("ensemble.json").read_text())
    m = np.load("meta.npz")
    idx = np.flatnonzero(m["day"] == 3)
    y = m["y"][idx]
    g = Groups(m["group"][idx])
    folder = Path("validation_models")
    a = np.memmap(
        "rows.dat", dtype=np.dtype([tuple(v) for v in json.load(open("schema.json"))]), mode="r"
    )
    tr = a[a["day"] < 2]
    items, count = np.unique(tr["item"], return_counts=True)
    ids = np.intersect1d(items[count < 10], np.unique(tr["item"][tr["y"] > 0]), assume_unique=True)
    val = a[(a["day"] == 3) & (a["use"] > 0)]
    hist = bonus(val["item"], ids)
    del tr, a, val
    scores = {k: [] for k in (613, 614, 615)}
    for name in cfg["models"]:
        tag = name + "d3"
        keys = [tuple(k) for k in json.loads((folder / (tag + ".json")).read_text())]
        model = load_predictor(folder, tag, keys, threads=7)
        X, _ = matrix([], idx, keys)
        for seed in scores:
            Z = X.copy(order="F")
            lag = np.random.default_rng(seed + 27).choice(
                5, len(g.st), p=[0.203, 0.211, 0.193, 0.207, 0.186]
            )[g.g]
            censor(Z, keys, g, lag)
            with np.load(f"rep{seed}.npz") as pack:
                for j, (block, key) in enumerate(keys):
                    if block in ("session", "context", "sequence", "jumps"):
                        Z[:, j] = pack[key]
            scores[seed].append(model(Z))
        print(tag, flush=True)
    out = {}
    for seed, values in scores.items():
        p = blend(g, values, "z", cfg["weights"])
        from rerank import signals

        v = hist + signals(np.load(f"signals_r{seed}.npy"))
        out[seed] = [float(g.ndcg(y, z).mean()) for z in [p, p + v, p + v + delta(f"r{seed}", 3)]]
        print(seed, out[seed], flush=True)

    avg = np.mean(list(out.values()), axis=0)
    print(avg, avg[2] - avg[1], flush=True)
    Path(__file__).with_name("d3result.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    evaluate()
