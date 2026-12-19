"""Transfer to candidates other than the neighbor items themselves"""

import numpy as np

from common import Groups
from jumps import one
from recal import adjusted


def transfer(b, folds, seed):
    """Single day in input order. Return delta on selected rows, matching buyer.context"""
    g = Groups(b["group"])
    r = b[g.st]
    part = np.random.default_rng(seed).permutation(len(r)) % folds
    clock = np.rint(r["hcat"] * 3600)
    use = np.isfinite(clock) & (r["views"] > 0) & (r["vcat"] > 0)
    key = (part, r["loc"], r["views"], r["vcat"], r["median"])
    idx = np.lexsort((clock, *key[::-1]))
    idx = idx[use[idx]]
    gap = np.diff(clock[idx])
    same = gap <= 2400
    for v in key:
        same &= v[idx[:-1]] == v[idx[1:]]
    i, j = idx[:-1][same], idx[1:][same]
    keep = b["use"] > 0
    dwell = np.zeros(len(r))
    dwell[i] = np.clip(np.log((clock[j] - clock[i] + 1) / 70), -1, 1)
    p = adjusted(b["p"])
    z = np.clip((p - g.mean(p)) / (0.01 + np.sqrt(g.mean((p - g.mean(p)) ** 2))), -2.5, 2.5)
    jump = np.zeros(len(b))
    for f in range(folds):
        take = part[g.g] == f
        v = one(b[take], b["day"][0])
        jump[take] = np.nan_to_num(np.clip((v["jp_max"] - 0.4) * 0.5, 0, 1.5))
    offset = np.cumsum(keep.astype("i4")) - 1
    age = np.log1p(b["age"])
    lp = np.log1p(b["price"].astype("i8"))
    out = np.zeros((keep.sum(), 4), "f4")
    for seq in np.split(idx, 1 + np.flatnonzero(~same)):
        if len(seq) < 2:
            continue
        for s in seq:
            if not keep[g.st[s]]:
                continue
            sel = np.arange(g.st[s], g.st[s] + g.size[s])
            others = seq[(seq != s) & (abs(clock[seq] - clock[s]) <= 2400)]
            for direction, js in enumerate(
                [others[clock[others] < clock[s]], others[clock[others] > clock[s]]]
            ):
                if not len(js):
                    continue
                rows = np.concatenate([np.arange(g.st[k], g.st[k] + g.size[k]) for k in js])
                pool = rows[~np.isin(b["item"][rows], b["item"][sel])]
                if not len(pool):
                    continue
                dist = np.exp(-np.abs(lp[sel, None] - lp[pool][None, :]) / 0.3)
                old = np.exp(-np.abs(age[sel, None] - age[pool][None, :]) / 0.6)
                wt = 1 / np.sqrt(1 + np.abs(clock[s] - clock[g.g[pool]]) / 600)
                events = jump[pool]
                seen = (b["vitem"][pool] > 0).astype(float)
                out[offset[sel], 0] += (dist @ (events * wt)) / (events.sum() + 0.7)
                out[offset[sel], 1] += (dist @ (seen * wt)) / (seen.sum() + 0.7)
                out[offset[sel], 2] += (old @ (events * wt)) / (events.sum() + 0.7)
                if direction:
                    kernel = dist * old * wt
                    out[offset[sel], 3] = (
                        kernel @ (z[pool] * dwell[g.g[pool]]) / (kernel.sum(axis=1) + 2)
                    )
    return 0.45 * (out[:, 0] + out[:, 1] + out[:, 2]) + 0.325 * out[:, 3]
