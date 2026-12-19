"""An empirical second scale for pctr. Values stay within a single search"""

import numpy as np

from common import Groups


def adjusted(p):
    # The direction of changes in the central band was estimated from
    # repeated impressions on training days 0-2. Keep the original value too
    t = np.rint(p.astype("f8") * 100000).astype("i4")
    inside = (t >= 23056) & (t < 27985)
    return np.where(inside, (51040 - t) / 1.0e5, p).astype("f4")


def local(p, g, match, lp, ratio):
    p2 = adjusted(p).astype(float)
    out = {}

    def put(k, x):
        out["ad_" + k] = np.asarray(x, "f4")

    avg = g.mean(p2)
    sd = np.sqrt(g.mean((p2 - avg) ** 2))
    z = (p2 - avg) / (0.006 + sd)
    put("score", p2)
    put("shift", p2 - p)
    put("rank", g.stats(p2))
    put("desc", g.n * (1.0 - g.stats(p2)))
    put("mean", avg)
    put("sd", sd)
    put("z", z)
    put("dmax", p2 - g.max(p2))
    put("share", p2 / (0.0001 + g.sum(p2)))
    put("ratio", p2 / (0.0001 + g.max(p2)))
    score = z + 0.48 * match
    put("joint", score)
    put("rank_joint", g.stats(score))
    put("gap", score - g.max(score))
    budget = np.nan_to_num(abs(ratio), nan=1.5)
    put("intent_rank", g.stats(score - 0.4 * np.clip(budget, 0, 3)))
    put("price", g.stats(z - 0.55 * np.clip(budget, 0, 3)))
    put("text", g.stats(z + 0.23 * match))
    put("skew", g.mean(z**3))
    put("corr", g.mean(z * match))
    put("sep", g.mean(z * (lp - g.mean(lp))))
    return out


if __name__ == "__main__":
    from common import load

    a = load()
    a = a[a["use"] == 1]
    d = local(
        a["p"],
        Groups(a["group"]),
        np.load("intent.npz")["it_rel"],
        np.log1p(a["price"].astype("i8")),
        a["ratio"],
    )
    np.savez("recal.npz", **d)
