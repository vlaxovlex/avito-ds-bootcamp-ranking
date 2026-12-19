"""Стресс-тест для валидации при меньшей плотности повторных показов"""

import numpy as np

from common import load
from session import by_day, query_features


def partition(b, group, mask, k, seed):
    searches, row = np.unique(b["group"], return_inverse=True)
    # Делим целые выдачи, включая выдачи без целевых действий
    folds = (np.random.default_rng(seed).permutation(len(searches)) % k)[row]
    keep = b["use"] == 1
    assert np.array_equal(b["group"][keep], group[mask])
    neighbors = np.full((2, int(group[-1]) + 1), -1, "i4")
    out = {}
    seen = np.zeros(keep.sum(), "i1")
    for f in range(k):
        subset = folds == f
        data, ids, alt = by_day(b[subset], 4)
        neighbors[:, ids] = alt
        dst = subset[keep]
        seen[dst] += 1
        for key, x in data.items():
            if key not in out:
                out[key] = np.empty(len(seen), "f4")
            out[key][dst] = x[keep[subset]]
    assert (seen == 1).all()
    # strings.jsonl содержит все активные группы. Группы других дней
    # пропускаются, так как их массив соседних запросов заполнен -1
    text = {}
    query_features(group, neighbors, text)
    out.update((key, x[mask]) for key, x in text.items())
    with np.load("session.npz") as full:
        assert list(out) == full.files
        assert not (np.isfinite(out["ss_n_dp"]) & np.isnan(full["ss_n_dp"][mask])).any()
    for x in out.values():
        assert x.dtype == np.float32 and len(x) == mask.sum()
        assert not np.isinf(x).any()
    np.savez(f"thin{k}.npz", **out)


if __name__ == "__main__":
    rows = load()
    day4 = rows[rows["day"] == 4]
    del rows
    with np.load("meta.npz") as meta:
        group = meta["group"]
        mask = meta["day"] == 4
    for k, seed in [(3, 42), (2, 43)]:
        partition(day4, group, mask, k, seed)
    for name in ["session", "thin3", "thin2"]:
        with np.load(name + ".npz") as data:
            ids = mask if name == "session" else slice(None)
            nxt = np.isfinite(data["ss_n_dp"][ids])
            prev = np.isfinite(data["ss_p_dp"][ids])
            high = (data["ss_n_res"][ids] > 0.012) & (data["ss_n_z"][ids] > 2.5)
            print(
                name,
                len(nxt),
                "next",
                nxt.sum(),
                nxt.mean(),
                "any",
                (nxt | prev).mean(),
                "strong",
                high.sum(),
            )
