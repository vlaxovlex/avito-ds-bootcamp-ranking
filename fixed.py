"""Within-search features, including price formatting and simultaneous posting"""

import numpy as np

from common import Groups, load

a = load()
a = a[a["use"] == 1]
g = Groups(a["group"])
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
put("new_model", a["day"] >= 3)
stats("p", p)
put("p_zero", p == 0)
put("p_relmax", p / (g.max(p) + 1e-6))
put("p_share", p / (g.sum(p) + 1e-6))
put("p_desc", g.n * (1.0 - d["p_rk"]))
put("p_log_z", np.log(0.002 + p) - g.mean(np.log(0.002 + p)))
distance("p", p, [0.001, 0.005])
print("p")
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
print("price age")
W = np.minimum(7, 15 - a["day"])
for k in ["known", "hist", "share", "ratio", "median"]:
    put(k, a[k])
put("views", a["views"] / W)
put("vc", a["vcat"] / W)
put("seen", a["vitem"] > 0)
put("seen_count", np.minimum(4, a["vitem"]))
put("seen_in_group", g.sum(d["seen"]))
put("seen_share", a["vitem"] / (a["vcat"] + 1))
for k in ["hcat", "hitem"]:
    adj = a[k] - 24 * np.maximum(0, a["day"] - 8).astype(float)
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
np.savez("fixed.npz", **d)
print(len(d), "features")


del a, d
for name, keys, full in [
    ("lex", "char tfidf word cov scov sjac typ hi close ntok len unique", "char typ ntok"),
    ("emb", "cos typ max", "cos typ"),
]:
    import pathlib

    if not pathlib.Path(name + ".npz").exists():
        continue
    pack = np.load(name + ".npz")
    d = {}
    for k in keys.split():
        key = ("lx_" if name == "lex" else "em_") + k
        g.relative(pack[key], key, d, k in full.split())
    np.savez(name + "_rel.npz", **d)
    print(name, len(d))
