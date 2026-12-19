"""Differences in pCTR after the first two minutes, plus relative outliers.
All transductive features use other feature rows, never their target values
"""

import numpy as np

from common import Groups, load
from session import edges, median


def by_day(b, d):
    g = Groups(b["group"])
    p = b["p"].astype(float)
    v = g.g
    i, j, dt = edges(b, v)
    nxt = np.full(len(b), -1, "i4")
    nxt[i] = j
    sec = np.full(len(b), 1e8)
    sec[i] = dt
    features = {}

    def put(k, x):
        features["cx_" + k] = np.asarray(x, "f4")

    def scatter(k, i, x):
        a = np.full(len(b), np.nan, dtype="f4")
        a[i] = x
        put(k, a)
        return a

    def pair(src, dst):
        code = v[src].astype("i8") * len(g.st) + v[dst]
        _, inv, count = np.unique(code, return_inverse=True, return_counts=True)
        return inv, count

    def trends(i, j, dt, late):
        inv, count = pair(i, j)
        dp = p[j] - p[i]

        def med(x):
            return median(x, inv, count)[inv]

        center = med(dp)
        n = count[inv]
        share = np.minimum(1, (n - 1) / 5)
        residual = dp - center * share
        mad = med(abs(dp - center)) * share
        dr = np.log((p[j] + 0.015) / (p[i] + 0.015))
        # Gap in units of local dispersion; low score pairs generally move less
        z = residual / (mad + 0.0015 + 0.007 * p[i])
        rel = dr - med(dr) * share
        if late:
            for k, x in [
                ("after_dp", dp),
                ("after_z", z),
                ("after_s", dt),
                ("after_log", rel),
                ("after_scaled", residual / np.sqrt(0.015 + p[i])),
            ]:
                scatter(k, i, np.where(d >= 3, x, np.nan))
            return
        val = scatter("z", i, z)
        scatter("absz", i, abs(z))
        scatter("late_abs", i, np.where(d >= 3, abs(residual), np.nan))
        scatter("scale", i, residual / np.sqrt(0.015 + p[i]))
        scatter("next_p", i, p[j])
        scatter("frac", i, n / g.n[i])
        scatter("ratio", i, (p[j] + 0.002) / (p[i] + 0.002))
        scatter("original", i, p[i] - med(p[i]))
        scatter("logdt", i, np.log1p(dt))
        scatter("prev_z", j, z)
        scatter("prev_abs", j, abs(residual))
        scatter(
            "samehistory",
            i,
            (b["vcat"][i] == b["vcat"][j])
            & (np.abs(b["hcat"][j] - b["hcat"][i] - dt / 3600) < 0.01),
        )
        scatter("sameprice", i, b["price"][i] == b["price"][j])
        scatter("nref", i, g.n[j])
        m = g.sum(np.isfinite(val))
        put("count", m)
        put("n_frac", m / g.n)
        put("n_late", g.sum((sec >= 100) & (sec < 1e8)))
        mx = g.max(np.nan_to_num(abs(val), nan=0))
        put("maxz", mx)
        put("diff", abs(val) - mx)
        put("sumz", g.sum(np.nan_to_num(abs(val), nan=0)))
        put("max_next_p", g.max(np.where(np.isfinite(val), p, 0)))
        put("relative_p", p - g.max(np.where(np.isfinite(val), p, 0)))
        put("near_dt", g.min(sec))
        put("p_outside", p - g.max(np.where(np.isnan(val), p, 0)))

    trends(i, j, dt, False)
    other = j.copy()
    elapsed = dt.copy()
    for _ in range(5):
        jump = (elapsed < 105) & (nxt[other] >= 0)
        if not jump.any():
            break
        elapsed[jump] += sec[other[jump]]
        other[jump] = nxt[other[jump]]
    ok = elapsed >= 105
    trends(i[ok], other[ok], elapsed[ok], True)
    return features


def collect(a, k=1, seed=None):
    use = a["use"] == 1
    dest = {}
    for d in np.unique(a["day"]):
        b = a[a["day"] == d]
        active = np.flatnonzero(a["day"][use] == d)
        g = Groups(b["group"])
        folds = (np.random.default_rng(seed).permutation(len(g.st)) % k)[g.g]
        keep = b["use"] == 1
        for part in range(k):
            who = folds == part
            out = by_day(b[who], d)
            for name, x in out.items():
                if name not in dest:
                    dest[name] = np.empty(use.sum(), dtype="f4")
                dest[name][active[who[keep]]] = x[keep[who]]
        print("context", d, k, flush=True)
    return dest


if __name__ == "__main__":
    a = load()
    np.savez("context.npz", **collect(a))
    for k, seed in [(2, 43), (3, 42)]:
        np.savez(f"ctx{k}.npz", **collect(a[a["day"] == 4], k, seed))
