"""Approximate a delayed history snapshot for the item-specific fields"""

import numpy as np


def censor(X, keys, g, lag):
    def col(k):
        return X[:, keys.index(("fixed", k))]

    h = col("hitem_adj")
    remove = h < lag * 24
    h[remove] = np.nan
    h -= lag * 24
    seen = col("seen")
    for k in ("seen", "seen_count", "seen_share"):
        col(k)[remove] = 0
    if ("fixed", "hitem_rel") in keys:
        col("hitem_rel")[:] = h - g.min(np.nan_to_num(h, nan=1e5))
    col("seen_in_group")[:] = g.sum(seen)
    lp = col("price")
    if ("fixed", "view_price_gap") in keys:
        col("view_price_gap")[:] = abs(lp - g.sum(lp * seen) / np.maximum(1, g.sum(seen)))
