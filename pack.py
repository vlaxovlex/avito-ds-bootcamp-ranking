"""Generate a complete CSV in the sample order. Check that the official packing
reproduces the same top 10 for each search. No third-party code apart from the
competition packer is executed here
"""

import base64
import csv
import gzip
import hashlib
import itertools
import subprocess
import sys
import zlib

import numpy as np


def write_csv(data, destination, score):
    digest = hashlib.sha256()
    start = 0
    expected = []
    count = 0
    with (
        open(data / "sample_submission.csv", encoding="utf-8-sig", newline="") as sample,
        gzip.open(data / "test.csv.gz", "rt", encoding="utf-8-sig", newline="") as test,
        open(destination, "w", encoding="utf-8", newline="") as f,
    ):
        reader = csv.reader(sample)
        assert next(reader) == ["search_id", "item_id", "score"]
        test = csv.reader(test)
        assert next(test)[:2] == ["search_id", "item_id"]
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["search_id", "item_id", "score"])
        prev = ""
        for sid, block in itertools.groupby(reader, key=lambda r: r[0]):
            assert prev < sid
            prev = sid
            items = [row[1] for row in block]
            assert items == sorted(set(items))
            n = len(items)
            v = score[start : start + n]
            assert sorted(map(int, v)) == list(range(1, n + 1))
            for item, x in zip(items, v):
                assert next(test)[:2] == [sid, item]
                digest.update(f"{len(sid)}:{sid}{len(item)}:{item}".encode())
                writer.writerow((sid, item, int(x)))
            expected.extend(np.argsort(-v.astype(int))[:10])
            start += n
            count += 1
        assert next(test, None) is None and start == len(score)
    print(
        start, "rows", count, "searches", len(expected), "positions", digest.hexdigest(), flush=True
    )
    return digest.hexdigest(), np.array(expected, dtype="u1")


def unpack(path):
    head, key, encoded = path.read_text(encoding="ascii").splitlines()
    assert head == "BOOTCAMP-TOP10-1"
    return key, np.frombuffer(zlib.decompress(base64.b64decode(encoded, validate=True)), np.uint8)


def export(data, out, score):
    out.mkdir(exist_ok=True, parents=True)
    filename = out / "submission.csv"
    packed = out / "submission-top10.txt"
    if packed.exists() or filename.exists():
        raise FileExistsError("Use an empty output directory.")
    key, expected = write_csv(data, filename, score)
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(data / "pack_submission.py"),
            str(filename),
            "--candidates",
            str(data / "test.csv.gz"),
            "--output",
            str(packed),
        ],
        check=True,
    )
    ref, idx = unpack(packed)
    assert ref == key and np.array_equal(expected, idx)
    print("Official file verified. All positions match.")
