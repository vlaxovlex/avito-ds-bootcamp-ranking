"""Cross-fitted density weighting as a sensitivity check only. No weights enter submissions"""

import json
from pathlib import Path
import numpy as np
from common import load, Groups
from compare import get, blend
from session import edges
from rerank import rerank
from refine import delta
from scipy.stats import rankdata
import lightgbm as lgb


def describe(b, folds=1, seed=0):
    g = Groups(b["group"])
    parts = (np.random.default_rng(seed).permutation(len(g.st)) % folds)[g.g]
    dt = np.full(len(b), np.nan)
    for k in range(folds):
        for day in np.unique(b["day"]):
            take = np.flatnonzero((parts == k) & (b["day"] == day))
            i, j, t = edges(b[take], None)
            dt[take[i]] = t
    p = b["p"]
    lp = np.log1p(b["price"])

    def sd(x):
        return np.sqrt(g.mean((x - g.mean(x)) ** 2))

    features = [
        g.n,
        b["known"],
        b["category"],
        b["loc"],
        b["views"],
        b["vcat"],
        b["median"],
        g.mean(np.log1p(b["age"])),
        g.mean(p),
        sd(p),
        g.max(p),
        g.mean(lp),
        sd(lp),
        g.mean(np.isfinite(dt)),
        g.mean(dt >= 90),
        g.mean(dt >= 600),
    ]
    return np.column_stack([f[g.st] for f in features])


def weights(x, z):
    a = np.vstack([x, z])
    y = (np.arange(len(a)) >= len(x)).astype(float)
    fold = np.random.default_rng(2026).permutation(len(y)) % 4
    s = np.empty(len(y))
    for k in range(4):
        fit = fold != k
        m = lgb.train(
            dict(
                objective="binary",
                num_threads=4,
                verbose=-1,
                learning_rate=0.07,
                num_leaves=12,
                lambda_l2=10,
                min_data_in_leaf=200,
                seed=242,
            ),
            lgb.Dataset(a[fit], label=y[fit]),
            65,
        )
        s[~fit] = m.predict(a[~fit], raw_score=True, num_threads=4)
    auc = (rankdata(s)[len(x) :].mean() - (len(z) + 1) / 2) / len(x)
    return np.clip(np.exp(s[: len(x)]) * len(x) / len(z), 0.25, 4.0), auc


def main():
    a = load()
    x = a[a["day"] == 4]
    z = a[a["day"] >= 8]
    del a
    test = describe(z)
    keep = x["use"][Groups(x["group"]).st] > 0
    m = np.load("meta.npz")
    k = m["day"] == 4
    g = Groups(m["group"][k])
    y = m["y"][k]
    params = json.loads(Path(__file__).with_name("ensemble.json").read_text())
    out = {}
    for seed in range(2510, 2514):
        w, auc = weights(describe(x, 3, seed), test)
        w = w[keep]
        name = "r" + str(seed)
        predictions = get(params["models"], 4, "_" + name)
        v2 = blend(g, predictions[:3], "z", [2, 1, 1])
        v4 = blend(g, predictions, "z", params["weights"]) + rerank(name)
        v5 = v4 + delta(name, 4)
        scores = np.array([np.average(g.ndcg(y, v), weights=w) for v in (v2, v4, v5)])
        out[seed] = dict(
            auc=float(auc),
            effective_n=float(w.sum() ** 2 / np.sum(w * w)),
            v2=scores[0],
            v4=scores[1],
            v5=scores[2],
            gain=float(scores[2] - scores[0]),
        )
        print(seed, out[seed], flush=True)
    Path(__file__).with_name("domain.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
