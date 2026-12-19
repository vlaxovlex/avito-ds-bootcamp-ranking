"""Evaluate the ensemble, compare fixed ablations and cross-check a second NDCG implementation"""

import math

import numpy as np


def scalar_ndcg(y, s, g):
    # The stream is ordered by item_id within each search. Python sort is stable
    dc = [1 / math.log2(i + 2) for i in range(10)]

    def total(v):
        return sum(a * b for a, b in zip(dc, v))

    scores = []
    for start, n in zip(g.st, g.size):
        sub = s[start : start + n]
        t = y[start : start + n].tolist()
        ranking = sorted(range(n), key=lambda j: -sub[j])
        ideal = total(sorted(t, reverse=True))
        if ideal:
            scores.append(total(t[j] for j in ranking[:10]) / ideal)
    return np.asarray(scores)
