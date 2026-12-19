"""One-search versions of fixed.py and intent.py, with explicit history coverage"""

import numpy as np


def fixed(a, g, gap, new_model):
    p = a["p"].copy()
    age = a["age"].copy()
    pr = a["price"].astype("i8")
    lp = np.log1p(pr)
    d = {}

    def put(k, x):
        d[k] = np.asarray(x, dtype="f4")

    def stats(k, x):
        put(k, x)
        g.relative(x, k, d, True)

    def distance(k, x, windows):
        idx = np.lexsort((x, g.g))
        sx = x[idx]
        back = np.empty(len(sx))
        ahead = np.empty(len(sx))
        back[idx] = np.where(g.pos > 0, sx - np.roll(sx, 1), 1e9)
        ahead[idx] = np.where(g.pos < g.n - 1, np.roll(sx, -1) - sx, 1e9)
        put(k + "_near", np.minimum(back, ahead))
        if k == "p":
            put(k + "_gap_up", ahead)
            put(k + "_gap_lo", back)

        # Integer ticks keep inclusion of the endpoints independent of other groups
        scale = {"p": 1e6, "age": 1e2, "price": 1e7}[k]
        v = np.rint(sx * scale).astype(np.int64)
        stride = int(np.ceil(max(windows) * scale)) * 2 + int(v.max()) + 10
        v += g.g.astype(np.int64) * stride
        for r in windows:
            ticks = round(r * scale)
            n = np.empty(len(sx), "i4")
            n[idx] = np.searchsorted(v, v + ticks, "right") - np.searchsorted(v, v - ticks)
            put(k + "_near_" + str(r).replace(".", "_"), n)

    put("size", g.n)
    put("category", a["category"])
    put("new_model", np.full(len(a), new_model))
    stats("p", p)
    put("p_zero", p == 0)
    put("p_relmax", p / (g.max(p) + 1e-6))
    put("p_share", p / (g.sum(p) + 1e-6))
    put("p_desc", g.n * (1.0 - d["p_rk"]))
    put("p_log_z", np.log(0.002 + p) - g.mean(np.log(0.002 + p)))
    distance("p", p, [0.001, 0.005])
    for k, x in [("age", np.log1p(age)), ("price", lp)]:
        stats(k, x)
        rk, med, lo, hi = g.stats(x, True)
        put(k + "_dmed", x - med)
        put(k + "_absmed", abs(x - med))
        put(k + "_iq", hi - lo)
        put(k + "_robust", (x - med) / (0.05 + hi - lo))
        put(k + "_rank", g.n * rk)
        put(k + "_min", x - g.min(x))
    distance("age", age * 86400, [10, 120, 3600])
    distance("price", lp, [0, 0.04])
    put("age_fr", age % 1)
    put("age_frac_rounded", abs(age % 1 - 0.5))
    put("price_zero", pr <= 1)
    put("zero_freq", g.mean(pr <= 1))
    put("price_end", pr % 100)
    put("price_endk", pr % 1000)
    put("price_nines", (pr % 100 >= 90) | (pr % 10 == 9))
    n0 = sum((pr % 10**i == 0).astype("i1") for i in range(1, 8))
    put("price_zeros", n0)
    put("price_precision", np.floor(np.log10(np.maximum(1, pr))) + 1 - n0)
    put("price_mant", np.log10(np.maximum(1, pr)) % 1)
    put("price_dist1000", abs((pr + 500) % 1000 - 500))
    W = 7 - gap
    for k in ["known", "hist", "share", "ratio", "median"]:
        put(k, a[k])
    put("views", a["views"] / W)
    put("vc", a["vcat"] / W)
    put("seen", a["vitem"] > 0)
    put("seen_count", np.minimum(4, a["vitem"]))
    put("seen_in_group", g.sum(d["seen"]))
    put("seen_share", a["vitem"] / (a["vcat"] + 1))
    for k in ["hcat", "hitem"]:
        adj = a[k] - 24 * gap
        put(k + "_adj", adj)
        put(k + "_rel", adj - g.min(np.nan_to_num(adj, nan=1e5)))
    put("cat_hist", np.isfinite(a["hcat"]))
    sh = np.nan_to_num(a["share"], nan=-1)
    put("cat_share_max", sh - g.max(sh))
    put("share_rk", g.stats(sh))
    put("abs_ratio", abs(a["ratio"]))
    put("abs_rk", g.stats(np.nan_to_num(abs(a["ratio"]), nan=1.0e5)))
    put("ratio_price", np.log(1 + pr) - np.log(1 + a["median"]))
    put("median_vs_search", d["price_mean"] - np.log(1 + a["median"]))
    put("view_price_gap", abs(lp - g.sum(lp * d["seen"]) / np.maximum(1, d["seen_in_group"])))
    return d


def intent(a, g, lex, em):
    p = a["p"].astype(float)
    lp = np.log1p(a["price"])
    age = np.log1p(a["age"])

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
        "sameprice_p sameprice_sim sameprice_age joint joint_p cheaper dominators".split(),
        features.T,
    ):
        put(k, x)
    return d
