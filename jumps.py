"""Additional same-day evidence on the recalibrated pctr scale"""

import numpy as np

from common import Groups, load
from recal import adjusted
from sequence import links, local_change


def one(b, day):
    g = Groups(b["group"])
    p = adjusted(b["p"]).astype(float)
    i, j, t = links(b, g.g)
    mask = (b["vitem"][i] == b["vitem"][j]) & (
        (b["median"][i] == b["median"][j]) | (np.isnan(b["median"][i]) & np.isnan(b["median"][j]))
    )
    gap = 3600 * (b["hcat"][j] - b["hcat"][i])
    mask &= np.isnan(gap) | (abs(gap - t) < np.maximum(5, b["age"][i] * 0.015))
    i, j, t = i[mask], j[mask], t[mask]
    code = g.g[i].astype("i8") * (g.g[-1] + 1) + g.g[j]
    _, inv, counts = np.unique(code, return_inverse=True, return_counts=True)
    x, y = p[i], p[j]
    err, z, sigma, expected = local_change(x, y, inv, counts)
    dp = y - x
    rel = err / (0.05 + x)
    adj = np.where(x < 0.18, err / 0.024, err / 0.041)
    strength = adj * np.sqrt(np.minimum(1, t / 105)) * (1 + np.minimum(4, np.maximum(0, z)) / 4)
    d = {}

    def put(k, idx, v):
        a = np.full(len(b), np.nan, dtype="f4")
        a[idx] = v
        d["jp_" + k] = a

    order = np.lexsort((t, i))

    def after(sec):
        sub = order[t[order] >= sec]
        return sub[np.r_[True, np.diff(i[sub]) != 0]] if len(sub) else sub

    a = after(0)
    for k, v in [
        ("err", err),
        ("z", z),
        ("dp", dp),
        ("rel", rel),
        ("sec", t),
        ("sig", sigma),
        ("lag", strength),
        ("exp", expected),
        ("next", y),
        ("shares", counts[inv]),
    ]:
        put(k, i[a], v[a])
    for name, v in [("recent", err), ("late_z", z), ("norm", adj), ("jump", strength)]:
        put(name, i[a], v[a] if day >= 3 else np.nan)
    for sec in [90, 240]:
        k = after(sec)
        put("err" + str(sec), i[k], err[k])
        put("z" + str(sec), i[k], z[k])
    order = np.lexsort((-strength, i))
    a = order[np.r_[True, np.diff(i[order]) != 0]]
    put("max", i[a], strength[a])
    put("max_z", i[a], z[a])
    put("max_dt", i[a], t[a])
    put("new", i[a], strength[a] if day >= 3 else np.nan)
    d["jp_dist"] = d["jp_max"] - g.max(np.nan_to_num(d["jp_max"], nan=0))
    return d


def generate(n=1):
    a = load()
    use = a["use"] == 1
    if n != 1:
        use &= a["day"] == 4
    out = {}
    for d in np.unique(a["day"][use]):
        rows = a["day"] == d
        ix = np.flatnonzero(rows[use])
        b = a[rows]
        keep = b["use"] == 1
        g = Groups(b["group"])
        folds = (np.random.default_rng({2: 43, 3: 42, 1: 0}[n]).permutation(len(g.st)) % n)[g.g]
        for j in range(n):
            sel = folds == j
            pack = one(b[sel], d)
            for k, v in pack.items():
                if k not in out:
                    out[k] = np.empty(use.sum(), "f4")
                out[k][ix[sel[keep]]] = v[keep[sel]]
        print("jumps", d, n, flush=True)
    np.savez("jumps.npz" if n == 1 else f"jump{n}.npz", **out)


if __name__ == "__main__":
    for n in [1, 2, 3]:
        generate(n)
