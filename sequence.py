"""Batch features from repeated impressions on the same day

The order of visits is estimated from age and the user's category clock.
Subtract a robust local trend estimated using other common listings. Compare
several subsequent observations because the pCTR change may be delayed
"""

import numpy as np

from common import load
from session import median


def links(b, g):
    # Allow matching when a buyer changes the location filter. Require other
    # evidence for these pairs, especially for users with no view history
    keys = ("item", "known", "views", "vcat")
    order = np.lexsort((b["hcat"], b["age"], *(b[k] for k in keys[::-1])))
    i, j = order[:-1], order[1:]
    ok = np.isfinite(b["age"][i]) & np.isfinite(b["age"][j])
    for k in keys:
        ok &= b[k][i] == b[k][j]
    i, j = i[ok], j[ok]
    nxt = np.full(len(b), -1, "i4")
    nxt[i] = j
    sources, targets = [], []
    for _ in range(7):
        sources.append(i)
        targets.append(j)
        take = (nxt[j] >= 0) & (b["age"][j] - b["age"][i] < 0.25)
        i, j = i[take], nxt[j[take]]
        if not len(i):
            break
    i, j = np.concatenate(sources), np.concatenate(targets)
    elapsed = (b["age"][j] - b["age"][i]) * 86400
    h = (b["hcat"][j] - b["hcat"][i]) * 3600
    consistent = np.abs(h - elapsed) < np.maximum(4, 0.012 * b["age"][i])
    elapsed = np.where(consistent, h, elapsed)
    # An old listing may have an age rounded to several seconds. The median
    # signed interval across a pair of result pages helps recover their order
    key = np.minimum(g[i], g[j]).astype("i8") * (g[-1] + 1) + np.maximum(g[i], g[j])
    _, pair, count = np.unique(key, return_inverse=True, return_counts=True)
    sign = np.where(g[i] < g[j], 1, -1)
    dt = median(elapsed * sign, pair, count)[pair] * sign
    ok = (
        (b["loc"][i] == b["loc"][j])
        | (consistent & (b["views"][i] > 0))
        | ((count[pair] >= 3) & (np.abs(dt) <= 7200))
    )
    forward = dt >= 0
    return np.where(forward, i, j)[ok], np.where(forward, j, i)[ok], np.abs(dt[ok])


def local_change(x, y, pair, count):
    # Robust weighted regression dp ~ a + b*x within each pair of pages
    # Compute leave-one-out sums so a jump cannot fit its own trend
    dp = y - x
    center = median(dp, pair, count)[pair]
    spread = median(abs(dp - center), pair, count)[pair]
    noise = 0.0015 + 0.005 * x
    w = 1 / (1 + ((dp - center) / (2 * spread + noise)) ** 2)

    def others(v):
        return np.bincount(pair, v)[pair] - v

    n = others(w)
    sx, sy = others(w * x), others(w * dp)
    cov = others(w * x * dp) - sx * sy / (n + 1e-8)
    vx = np.maximum(0, others(w * x * x) - sx * sx / (n + 1e-8))
    slope = np.clip(cov / (vx + 0.001), -0.8, 0.8)
    prediction = (sy + slope * (x * n - sx)) / (n + 0.45)
    err = dp - prediction
    # Estimate dispersion independently of the current item's residual
    var = np.maximum(0.0, others(w * dp * dp) - sy**2 / (n + 1e-8) - slope * cov)
    sigma = np.sqrt(var / (n + 0.5) + (0.006 / (n + 1)) ** 2 + noise**2)
    return err, err / sigma, sigma, prediction


def by_day(b, day):
    g = np.cumsum(np.r_[False, np.diff(b["group"]) != 0], dtype="i4")
    i, j, t = links(b, g)
    code = g[i].astype("i8") * (g[-1] + 1) + g[j]
    _, pair, count = np.unique(code, return_inverse=True, return_counts=True)
    x, y = b["p"][i].astype("f8"), b["p"][j].astype("f8")
    e, z, sigma, shift = local_change(x, y, pair, count)
    scaled = e / np.sqrt(0.015 + x)
    out = {}

    def put(key, idx, vals):
        v = np.full(len(b), np.nan, "f4")
        v[idx] = vals
        out["sq_" + key] = v

    order = np.lexsort((t, i))

    def first_after(seconds):
        k = order[t[order] >= seconds]
        return k[np.r_[True, np.diff(i[k]) != 0]] if len(k) else k

    a = first_after(0)
    for name, val in [
        ("err", e),
        ("z", z),
        ("sig", sigma),
        ("trend", shift),
        ("scaled", scaled),
        ("dt", t),
        ("move", b["loc"][i] != b["loc"][j]),
    ]:
        put(name, i[a], val[a])
    # The number of comparable observations matters for delayed updates
    put("obs", i[a], np.bincount(i)[i[a]])
    for sec in (45, 180):
        k = first_after(sec)
        put(f"z{sec}", i[k], z[k])
        put(f"e{sec}", i[k], e[k])
    # Isolate a sharp step from a drift spread across multiple observations
    k = np.lexsort((t, j))
    prev = k[np.r_[True, np.diff(j[k]) != 0]]
    put("prev_z", j[prev], z[prev])
    put("prev_e", j[prev], e[prev])
    put("step", i[a], e[a] - out["sq_prev_e"][i[a]])
    # Prefer changes first seen soon after a realistic update delay
    trust = np.minimum(1.0, (t + 25) / 110.0) * np.sqrt(900.0 / (900.0 + t))
    strength = trust * (z + 70 * scaled)
    order = np.lexsort((-strength, i))
    k = order[np.r_[True, np.diff(i[order]) != 0]]
    for name, val in [("peak_z", z), ("peak_e", e), ("peak_dt", t), ("peak_strength", strength)]:
        put(name, i[k], val[k])
    put("persist", i[a], np.bincount(i, np.clip(z, -10, 10))[i[a]] / np.bincount(i)[i[a]])
    # pCTR changes regime around day 3. Estimate jumps separately thereafter
    put("new_peak", i[k], strength[k] if day >= 3 else np.nan)
    put("new_z", i[a], z[a] if day >= 3 else np.nan)
    put("new_e", i[a], scaled[a] if day >= 3 else np.nan)
    put("new_abs", i[a], abs(z[a]) if day >= 3 else np.nan)
    return out


def generate(path, folds, seed, mode):
    # Each day is read separately, releasing mapped pages before computing
    rows = load()
    days = rows["day"].copy()
    keep = rows["use"] == 1
    del rows
    if mode == "val":
        keep &= days == 4
    rng = np.random.default_rng(seed)
    out = {}
    for d in np.unique(days[keep]):
        if mode == "sample" and d >= 5:
            continue
        rows = load()
        b = rows[days == d]
        del rows
        active = np.flatnonzero(days[keep] == d)
        use = b["use"] == 1
        group = np.cumsum(np.r_[False, np.diff(b["group"]) != 0], dtype="i4")
        split = (rng.permutation(group[-1] + 1) % folds)[group]
        for f in range(folds):
            selected = split == f
            data = by_day(b if folds == 1 else b[selected], d)
            for name, v in data.items():
                if name not in out:
                    out[name] = np.full(keep.sum(), np.nan, "f4")
                out[name][active[selected[use]]] = v[use[selected]]
            del data
        print(path, d, len(active), np.isfinite(out["sq_z"][active]).sum(), flush=True)
        del b
    assert len(out) <= 24
    for name, v in out.items():
        assert np.isfinite(v).any() and not np.isinf(v).any(), name
    np.savez(path, **out)


if __name__ == "__main__":
    generate("sequence.npz", 1, 0, "full")
    generate("seq2.npz", 2, 43, "val")
    generate("seq3.npz", 3, 42, "val")
    generate("seqsample.npz", 2, 108, "sample")
