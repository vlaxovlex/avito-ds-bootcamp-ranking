"""Test fixed models on independent query partitions and with censored view history"""

import sys, json
import numpy as np
from pathlib import Path
from common import Groups
from serve import load_predictor
from fit2 import matrix

from history import censor


def main():
    import torch

    torch.set_num_threads(4)
    m = np.load("meta.npz")
    idx = np.flatnonzero(m["day"] == 4)
    g = Groups(m["group"][idx])
    folder = Path("validation_models")
    lag = np.random.default_rng(108).choice(5, len(g.st), p=[0.203, 0.211, 0.193, 0.207, 0.186])[
        g.g
    ]
    print("lag count", np.bincount(lag[g.st]))
    check_only = "--check-only" in sys.argv
    for tag in [v for v in sys.argv[1:] if v != "--check-only"]:
        keys = [tuple(k) for k in json.loads((folder / (tag + ".json")).read_text())]
        model = load_predictor(folder, tag, [list(k) for k in keys], threads=6)
        X, _ = matrix([], idx, keys)
        if not check_only and tag.startswith(("deep", "local")):
            pred = model
            prefix = f"preds/{tag}_4"
            np.save(prefix, pred(X))
            mask = X[:, keys.index(("session", "ss_p_sec"))] > 0 if tag.startswith("deep") else None
            tmp = X.copy()
            for j, (block, key) in enumerate(keys):
                if block in ("session", "context", "sequence", "jumps"):
                    if key.startswith(("ss_p_", "cx_prev_")):
                        tmp[~mask, j] = np.nan
                    else:
                        tmp[:, j] = np.nan
            np.save(prefix + "_past", pred(tmp))
            for j, (block, key) in enumerate(keys):
                if block in ("session", "context", "sequence", "jumps"):
                    tmp[:, j] = np.nan
            np.save(prefix + "_noctx", pred(tmp))
            for fold in [2, 3]:
                for block, name in [
                    ("session", "thin"),
                    ("context", "ctx"),
                    ("sequence", "seq"),
                    ("jumps", "jump"),
                ]:
                    with np.load(f"{name}{fold}.npz") as pack:
                        for j, (b, k) in enumerate(keys):
                            if b == block:
                                tmp[:, j] = pack[k]
                np.save(prefix + f"_thin{fold}", pred(tmp))
            del tmp
        for seed in (
            [1491, 1492]
            if check_only
            else [701, 702, 703, 704, 8931, 1117, 1118, 1119, 1491, 1492, 2510, 2511, 2512, 2513]
        ):
            if seed in (8931, 1117, 1118, 1119, 1491, 1492, 2510, 2511, 2512, 2513):
                if seed != 1491 or not check_only:
                    X, _ = matrix([], idx, keys)
                newlag = np.random.default_rng(921 if seed == 8931 else seed + 27).choice(
                    5, len(g.st), p=[0.203, 0.211, 0.193, 0.207, 0.186]
                )[g.g]
                censor(X, keys, g, newlag)
            if seed == 702:
                censor(X, keys, g, lag)
            with np.load(f"rep{seed}.npz") as pack:
                for j, (block, key) in enumerate(keys):
                    if block in ("session", "context", "sequence", "jumps"):
                        X[:, j] = pack[key]
            p = model(X)
            np.save(f"preds/{tag}_4_r{seed}", p)
        print(tag, flush=True)


if __name__ == "__main__":
    main()
