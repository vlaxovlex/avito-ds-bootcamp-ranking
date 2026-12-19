"""Price and age relative to the most relevant competing titles"""

import numpy as np

from common import Groups, load

a = load()
a = a[a["use"] == 1]
g = Groups(a["group"])
p = a["p"].astype(float)
lp = np.log1p(a["price"])
age = np.log1p(a["age"])
lex = np.load("lex.npz")
em = np.load("emb.npz")


def standard(x):
    delta = x - g.mean(x)
    return delta / (0.04 + np.sqrt(g.mean(delta**2)))


d = {}


def put(k, x):
    d["it_" + k] = np.asarray(x, "f4")


sim = standard(lex["lx_char"]) + 0.9 * standard(em["em_cos"]) + 0.5 * standard(lex["lx_cov"])
pscore = (p - g.mean(p)) / (0.01 + np.sqrt(g.mean((p - g.mean(p)) ** 2)))
pscore = np.clip(pscore, -3, 3)
blend = sim + pscore
put("rel", sim)
put("rank", g.stats(sim))
put("diff", pscore - 0.5 * sim)
put("blend", blend)
put("rblend", g.stats(blend))
put("dev", blend - g.max(blend))
put("p_abs", np.abs(p - g.mean(p)))
put("mean_pos", g.mean(p > 0))
put("sep", g.mean(pscore * sim))
put("ratio_est", g.mean((lp - g.mean(lp)) * pscore))
put("age_est", g.mean((age - g.mean(age)) * pscore))
put("uncommon", lex["lx_unique"] * lex["lx_ntok"])
for k, x in [
    ("query", sim),
    ("high", pscore * 1.35),
    ("price", -np.nan_to_num(abs(a["ratio"]), nan=2)),
]:
    w = np.exp(np.clip(x, -5, 4)) * (lp > 0) + 0.001

    def neighbors(x):
        return np.divide(
            g.sum(w * x) - w * x, g.sum(w) - w, out=np.full(len(p), np.nan), where=g.n > 1
        )

    delta = lp - neighbors(lp)
    put(k + "_lp", delta)
    put(k + "_abs", abs(delta))
    put(k + "_age", age - neighbors(age))
    put(k + "_p", p - neighbors(p))
    put(k + "_v", delta / np.sqrt(0.1 + np.maximum(0, neighbors(lp**2) - neighbors(lp) ** 2)))
# Local density in the joint space of price and age, and quality among nearby candidates
features = np.zeros((len(a), 7), "f4")
for size in np.unique(g.size):
    starts = g.st[g.size == size]
    for j in range(0, len(starts), 600):
        ix = starts[j : j + 600, None] + np.arange(size)[None, :]

        def diff(x):
            z = x[ix]
            return z[:, :, None] - z[:, None, :]

        def vs(x, mask):
            return np.sum(diff(x) * mask, axis=-1) / (0.1 + mask.sum(axis=-1))

        pr = np.abs(diff(lp))
        dt = np.abs(diff(a["age"]))
        off = ~np.eye(size, dtype=bool)[None, :, :]
        same = (pr < 0.15) & off
        joint = (pr < 0.15) & (dt < 1) & off
        better = (diff(sim) < 0.2) & (diff(p) < 0.005) & off
        features[ix] = np.stack(
            [
                vs(p, same),
                vs(sim, same),
                vs(age, same),
                joint.sum(axis=-1),
                vs(p, joint),
                (better & (diff(lp) > 0.01)).sum(axis=-1),
                better.sum(axis=-1),
            ],
            axis=-1,
        )
for k, x in zip(
    "sameprice_p sameprice_sim sameprice_age joint joint_p cheaper dominators".split(), features.T
):
    put(k, x)
np.savez("intent.npz", **d)
