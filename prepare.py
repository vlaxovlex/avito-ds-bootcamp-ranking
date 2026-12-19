"""Stream the two Avito archives. Preserve the lexicographic item order for ties"""

import csv
import gzip
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

start = time.time()
path = Path(sys.argv[1]) if len(sys.argv) > 1 else next(Path("data").rglob("train.csv.gz")).parent
# IDs are stored as 96-bit binary strings, no hash collisions
dtype = np.dtype(
    [
        ("group", "i4"),
        ("item", "V12"),
        ("day", "i1"),
        ("p", "f4"),
        ("price", "f8"),
        ("age", "f8"),
        ("category", "i4"),
        ("loc", "i4"),
        ("query", "i4"),
        ("title", "V12"),
        ("known", "i1"),
        ("hist", "i1"),
        ("views", "i4"),
        ("vitem", "i4"),
        ("vcat", "i4"),
        ("hitem", "f8"),
        ("share", "f4"),
        ("hcat", "f8"),
        ("median", "f8"),
        ("ratio", "f4"),
        ("y", "i1"),
        ("use", "i1"),
    ]
)
from hashlib import blake2b

qmap = {}
g = 0
last = 0
with open("rows.dat", "wb") as out, open("strings.jsonl", "w", encoding="utf8") as texts:
    for source in ["train", "test"]:
        with gzip.open(path / (source + ".csv.gz"), "rt", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            print(next(reader))
            rows = []
            prev = ""
            for sid, block in itertools.groupby(reader, key=lambda r: r[0]):
                assert prev < sid
                prev = sid
                block = list(block)
                assert all(a[1] < b[1] for a, b in zip(block, block[1:]))
                use = source == "test" or any(r[20] != "0" for r in block)
                query = block[0][8]
                q = qmap.setdefault(query, len(qmap))
                if use:
                    texts.write(
                        json.dumps([query, [r[9] for r in block]], ensure_ascii=False) + "\n"
                    )
                for r in block:
                    rows.append(
                        (
                            g,
                            bytes.fromhex(r[1]),
                            r[2],
                            r[3] or "nan",
                            r[4] or "nan",
                            r[5] or "nan",
                            r[6] or -1,
                            r[7] or -1,
                            q,
                            blake2b(r[9].encode(), digest_size=12).digest(),
                            r[10] or 0,
                            r[11] or 0,
                            r[12] or 0,
                            r[13] or 0,
                            r[14] or 0,
                            r[15] or "nan",
                            r[16] or "nan",
                            r[17] or "nan",
                            r[18] or "nan",
                            r[19] or "nan",
                            r[20] if source == "train" else -1,
                            int(use),
                        )
                    )
                g += 1
                if len(rows) > 50000:
                    np.array(rows, dtype=dtype).tofile(out)
                    rows = []
                if g % 20000 == 0:
                    print(round(time.time() - start), g, out.tell() // dtype.itemsize, flush=True)
            np.array(rows, dtype=dtype).tofile(out)
            print(source, g, out.tell() // dtype.itemsize, flush=True)
json.dump(dtype.descr, open("schema.json", "w"))
json.dump(list(qmap), open("queries.json", "w", encoding="utf8"), ensure_ascii=False)
a = np.memmap("rows.dat", dtype=dtype, mode="r")
np.savez("meta.npz", **{k: a[k][a["use"] == 1] for k in ["group", "day", "p", "y"]})
for d in np.unique(a["day"]):
    m = a["day"] == d
    print(
        d,
        m.sum(),
        a["use"][m].sum(),
        len(np.unique(a["group"][m])),
        len(np.unique(a["group"][m & (a["use"] == 1)])),
    )
