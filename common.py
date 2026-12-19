import json

import numpy as np


def load():
    """Provide feature builders with the candidate fields, excluding the label"""
    data = np.memmap(
        "rows.dat", dtype=np.dtype([tuple(v) for v in json.load(open("schema.json"))]), mode="r"
    )
    return data[[name for name in data.dtype.names if name != "y"]]


class Groups:
    def __init__(self, group):
        self.st = np.r_[0, np.flatnonzero(group[:-1] != group[1:]) + 1]
        self.size = np.diff(np.r_[self.st, len(group)])
        self.g = np.repeat(np.arange(len(self.st), dtype="i4"), self.size)
        self.n = self.size[self.g]
        self.pos = np.arange(len(group)) - self.st[self.g]

    def sum(self, x):
        return np.add.reduceat(x, self.st)[self.g]

    def mean(self, x):
        return self.sum(x.astype("f8")) / self.n

    def max(self, x):
        return np.maximum.reduceat(x, self.st)[self.g]

    def min(self, x):
        return np.minimum.reduceat(x, self.st)[self.g]

    def stats(self, x, median=False):
        order = np.lexsort((x, self.g))
        a = x[order]
        bd = np.r_[0, np.flatnonzero((a[1:] != a[:-1]) | (self.g[1:] != self.g[:-1])) + 1, len(x)]
        cnt = np.diff(bd)
        rank = np.empty(len(x), "f4")
        rank[order] = (np.repeat(0.5 * (bd[:-1] + bd[1:] + 1), cnt) - self.st[self.g]) / self.n
        if not median:
            return rank
        mid = self.st + self.size // 2
        return (
            rank,
            ((a[mid] + a[mid - 1 + self.size % 2]) * 0.5)[self.g],
            a[(self.st + 0.25 * self.size).astype(int)][self.g],
            a[(self.st + 0.75 * self.size).astype(int)][self.g],
        )

    def sort(self, p):
        # prepare.py has already checked ascending item_id order, lexsort is stable
        return np.lexsort((-p, self.g))

    def dcg(self, y, p):
        j = self.pos < 10
        return np.bincount(self.g[j], weights=y[self.sort(p)[j]] / np.log2(2 + self.pos[j]))

    def ndcg(self, y, p):
        denom = self.dcg(y, y)
        return self.dcg(y, p)[denom > 0] / denom[denom > 0]

    def relative(self, x, k, d, full=False):
        mean = self.mean(x)
        delta = x - mean
        sd = np.sqrt(self.mean(delta**2))
        d[k + "_rk"] = self.stats(x)
        d[k + "_z"] = (delta / (sd + 1e-6)).astype("f4")
        if full:
            d[k + "_d"] = delta.astype("f4")
            d[k + "_mx"] = (x - self.max(x)).astype("f4")
            d[k + "_mean"] = mean.astype("f4")
            d[k + "_sd"] = sd.astype("f4")
