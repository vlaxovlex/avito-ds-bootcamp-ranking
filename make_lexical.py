import itertools
import json
import time

import numpy as np

from common import load
from lexical import compute

t = time.time()
a = load()
u = a["use"] == 1
p = a["p"][u]
lp = np.log1p(a["price"][u]).astype("f4")
age = a["age"][u].astype("f4")
del a, u
ix = 0
out = {}
with open("strings.jsonl", encoding="utf8") as f:
    while True:
        batch = [json.loads(r) for r in itertools.islice(f, 1800)]
        if not batch:
            break
        names = [t for q, ts in batch for t in ts]
        s = slice(ix, ix + len(names))
        ix += len(names)
        g = np.repeat(np.arange(len(batch), dtype="i4"), [len(ts) for q, ts in batch])
        d = compute([q for q, ts in batch], names, g, p[s], lp[s], age[s])
        if not out:
            out = {k: np.empty(len(p), dtype="f4") for k in d}
        for k in d:
            out[k][s] = d[k]
        print(ix, round(time.time() - t, 1))
assert ix == len(p)
np.savez("lex.npz", **out)
