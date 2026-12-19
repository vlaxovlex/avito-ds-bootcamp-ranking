"""Smoke-test inference against the cached no-context prediction on independent searches"""

import argparse
import csv
import gzip
import itertools
import json
import time
from pathlib import Path

import numpy as np

from common import Groups
from compare import blend, get
from serve import Ranker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    model = Ranker()
    if args.compare:
        cfg = json.loads(Path(__file__).with_name("ensemble.json").read_text("utf8"))
        baseline = get(cfg["models"], 5, "_noctx")
    from refine import delta

    if args.compare:
        local = delta("online", 8)
    seen = matches = order_equal = diff = total = offset = 0
    elapsed = []
    sizes = []
    with gzip.open(args.data / "test.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        for i, (_, group) in enumerate(
            itertools.groupby(csv.DictReader(f), key=lambda r: r["search_id"])
        ):
            rows = list(group)
            if i >= args.count:
                break
            gap = max(0, int(rows[0]["day"]) - 8)
            start = time.perf_counter()
            score = np.asarray(model.score(rows, history_gap_days=gap))
            dt = time.perf_counter() - start
            assert np.isfinite(score).all() and len(score) == len(rows)
            if i > 0:
                elapsed.append(dt * 1000)
            sizes.append(len(rows))
            if i < 10:
                check = np.asarray(model.score(rows[::-1], history_gap_days=gap))[::-1]
                np.testing.assert_array_equal(score, check)
            if args.compare:
                sel = slice(offset, offset + len(rows))
                pred = blend(
                    Groups(np.zeros(len(rows))),
                    [x[sel] for x in baseline],
                    cfg["blend"],
                    cfg["weights"],
                )
                pred += 0.35 * np.array([r["item_id"] in model.popular for r in rows])
                pred += local[sel]
                rank1 = np.argsort(-pred, kind="stable")[:10]
                rank2 = np.argsort(-score, kind="stable")[:10]
                matches += int(rank1[0] == rank2[0])
                order_equal += int(np.array_equal(rank1, rank2))
                diff += len(set(rank1) - set(rank2))
                total += len(rank1)
            offset += len(rows)
            seen += 1
    print("queries", seen, "items", offset, "median size", np.median(sizes))
    if args.compare:
        print(
            "top-1 same",
            matches,
            "all positions same",
            order_equal,
            "top-10 set overlap",
            1 - diff / total,
        )
    if elapsed:
        print("milliseconds median / p95", np.round(np.percentile(elapsed, [50, 95]), 2))


if __name__ == "__main__":
    main()
