"""Likelihood of an action conditional on next and previous observations"""

import numpy as np
from common import Groups
from session import median
from sequence import links, local_change
from recal import adjusted


def corrected(p, cat):
    # The direction of local pctr changes reverses in different bands across categories
    # These empirical cutoffs are fixed before evaluating the reserved partitions
    t = np.rint(p.astype("f8") * 1e5)
    hi = np.isin(cat, [6, 31, 98, 99, 101])
    lo = np.isin(cat, [5, 10, 27, 28])
    return np.where(
        hi & (t >= 24978) & (t < 31055), (56032 - t) * 1.0e-5, np.where(lo, adjusted(p), p)
    )


def examples(b):
    g = Groups(b["group"])
    p = corrected(b["p"], b["category"])
    i, j, t = links(b, g.g)
    gap = 3600 * (b["hcat"][j] - b["hcat"][i])
    ok = (b["vitem"][i] == b["vitem"][j]) & (
        np.isnan(gap) | (abs(gap - t) < np.maximum(5, b["age"][i] * 0.015))
    )
    i, j, t = i[ok], j[ok], t[ok]
    code = g.g[i].astype("i8") * len(g.st) + g.g[j]
    _, inv, n = np.unique(code, return_inverse=True, return_counts=True)
    x = p[i]
    y = p[j]
    dp = y - x
    e, z, sig, ex = local_change(x, y, inv, n)
    lp = np.log1p(b["price"])

    def norm(a, s):
        u = a - g.mean(a)
        return u / (s + np.sqrt(g.mean(u * u)))

    zp = norm(p, 0.005)
    price = norm(lp, 0.12)
    pr = g.stats(p)

    def med(v):
        return median(v, inv, n)[inv]

    def mean(v):
        return np.bincount(inv, v)[inv] / n[inv]

    def rank(v):
        o = np.lexsort((-v, inv))
        q = np.empty(len(v))
        q[o] = np.arange(len(v)) - (np.cumsum(n) - n)[inv[o]]
        return q

    def first(idx):
        o = np.lexsort((t, idx))
        return o[np.r_[True, np.diff(idx[o]) != 0]]

    start = first(i)
    end = first(j)
    past = np.zeros((len(b), 4))
    past[j[end]] = np.column_stack([t, e, z, x])[end]
    past[past[:, 0] == 0] = np.nan
    v = np.log(0.02 + y) - np.log(0.02 + x)
    scaled = dp / np.sqrt(0.015 + x)
    var = scaled - med(scaled)
    dp2 = b["p"][j] - b["p"][i]
    rise = np.where(n[inv] > 2, e, dp)
    dpr = pr[j] - pr[i]
    pc = g.mean(p)
    nextmean = pc[j]
    age = norm(np.log1p(b["age"]), 0.2)
    static = [
        b["day"][i] >= 3,
        b["views"][i] > 0,
        b["price"][i],
        price[i],
        b["age"][i],
        age[i],
        b["ratio"][i],
        b["p"][i],
        x,
        zp[i],
        pr[i],
        g.n[i],
        pc[i],
        (t > 0),
        t,
        n[inv],
        b["query"][i] == b["query"][j],
        g.n[j],
        price[j],
        age[j],
        *past[i].T,
    ]
    delta = [
        b["p"][j],
        y,
        zp[j],
        pr[j],
        nextmean,
        dpr,
        dp,
        dp2,
        e,
        z,
        sig,
        ex,
        v,
        v - med(v),
        var,
        scaled,
        b["p"][j] - med(b["p"][j]),
        dp - med(dp),
        np.abs(e),
        rise / np.sqrt(x + 0.01),
        rank(rise),
        rank(y),
        rank(x),
        rank(dpr),
        mean(rise > 0.01),
        mean(abs(rise) > 0.005),
        med(np.abs(dp - med(dp))),
        med(abs(dp)),
        mean(y),
        mean(x),
        mean(dp),
        dp - (nextmean - pc[i]),
        mean(np.abs(e)),
        mean(np.sign(dp)),
        rise / (0.01 + sig),
        rank(z),
        rank(v),
        rank(dp),
        rise / (0.05 + x),
        mean(rise > 0),
    ]
    v0 = rise * np.sqrt(np.minimum(1, t / 90)) * np.minimum(4, np.maximum(1, z))
    o = np.lexsort((-v0, i))
    best = o[np.r_[True, np.diff(i[o]) != 0]]
    for val in [t, rise, z, y]:
        delta.append(val[best][np.searchsorted(i[best], i)])
    return i[start], np.column_stack(static + delta)[start].astype("f4"), len(static)
