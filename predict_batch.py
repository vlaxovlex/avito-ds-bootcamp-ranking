"""Apply the bundled models to test features, with and without other searches"""

import gc
import json
from pathlib import Path

import numpy as np

from fit2 import matrix
from serve import NO_CONTEXT, load_predictor


def main():
    import torch

    torch.set_num_threads(5)
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / "ensemble.json").read_text())
    folder = root / "models"
    Path("preds").mkdir(exist_ok=True)
    meta = np.load("meta.npz")
    indices = np.flatnonzero(meta["day"] >= 8)
    for name in cfg["models"]:
        keys = json.loads((folder / (name + ".json")).read_text())
        model = load_predictor(folder, name, keys, threads=8)
        context = [j for j, (pack, k) in enumerate(keys) if pack in NO_CONTEXT]
        full = []
        online = []
        for part in np.array_split(indices, 3):
            X, _ = matrix([], part, keys)
            full.append(model(X))
            if not X.flags.writeable:
                X = X.copy()
            X[:, context] = np.nan
            online.append(model(X))
            del X
            gc.collect()
        for suffix, parts in [("", full), ("_noctx", online)]:
            p = np.concatenate(parts)
            assert np.isfinite(p).all()
            np.save("preds/" + name + "_5" + suffix + ".npy", p)
        print(name, len(indices), flush=True)


if __name__ == "__main__":
    main()
