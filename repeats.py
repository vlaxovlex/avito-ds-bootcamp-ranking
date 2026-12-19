"""Independent repeats of the sparse validation. All groups on the selected day participate"""

import numpy as np
from common import load, Groups
import session, context, sequence, jumps


def split(b, n, seed, day=4):
    g = Groups(b["group"])
    parts = (np.random.default_rng(seed).permutation(len(g.st)) % n)[g.g]
    keep = b["use"] == 1
    groups = np.load("meta.npz")
    neighbors = np.full((2, int(groups["group"][-1]) + 1), -1, "i4")
    out = {}
    for f in range(n):
        who = parts == f
        rows = b[who]
        data, ids, alt = session.by_day(rows, day)
        neighbors[:, ids] = alt
        data.update(context.by_day(rows, day))
        data.update(sequence.by_day(rows, day))
        data.update(jumps.one(rows, day))
        for k, v in data.items():
            if k not in out:
                out[k] = np.full(keep.sum(), np.nan, "f4")
            out[k][who[keep]] = v[keep[who]]
    text = {}
    session.query_features(groups["group"], neighbors, text)
    out.update({k: v[groups["day"] == day] for k, v in text.items()})
    print(seed, len(out), np.isfinite(out["ss_n_sec"]).mean(), flush=True)
    np.savez(f"rep{seed}.npz", **out)


if __name__ == "__main__":
    a = load()
    b = a[a["day"] == 4]
    del a
    for n, seed in [
        (3, 701),
        (3, 702),
        (2, 703),
        (3, 704),
        (3, 8931),
        (3, 1117),
        (3, 1118),
        (3, 1119),
        (3, 1491),
        (3, 1492),
        (3, 2510),
        (3, 2511),
        (3, 2512),
        (3, 2513),
    ]:
        split(b, n, seed)
