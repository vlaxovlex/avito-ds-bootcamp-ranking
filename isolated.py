"""Evaluate day 4 one search at a time through the serving feature function"""

import argparse
import csv
import gzip
import itertools
import json
import time
from pathlib import Path

import numpy as np

from common import Groups
from compare import blend
from serve import Encoder, feature_matrix, feature_packs, load_predictor


def build(data):
    enc = Encoder(Path("encoder"))
    schema = json.loads(Path("validation_models/boost.json").read_text())
    size = 0
    counts = []
    ys = []
    start = time.time()
    with (
        gzip.open(Path(data) / "train.csv.gz", "rt", encoding="utf-8-sig", newline="") as f,
        open("isolated.f32", "wb") as dest,
    ):
        for _, raw in itertools.groupby(csv.DictReader(f), key=lambda r: r["search_id"]):
            rows = list(raw)
            if int(rows[0]["day"]) != 4:
                continue
            y = [int(r.pop("target")) for r in rows]
            if not any(y):
                continue
            order, g, packs = feature_packs(rows, enc, history_gap_days=0)
            assert order == list(range(len(rows)))
            feature_matrix(packs, schema).tofile(dest)
            counts.append(len(rows))
            ys.extend(y)
            size += len(rows)
            if len(counts) % 500 == 0:
                print(len(counts), size, round(time.time() - start, 1), flush=True)
    np.savez("isolated_meta.npz", counts=counts, y=ys)
    Path("isolated.json").write_text(json.dumps(schema))


def evaluate():
    params = json.loads(Path(__file__).with_name("ensemble.json").read_text())
    z = np.load("isolated_meta.npz")
    counts = z["counts"]
    y = z["y"]
    g = Groups(np.repeat(np.arange(len(counts)), counts))
    meta = np.load("meta.npz")
    np.testing.assert_array_equal(y, meta["y"][meta["day"] == 4])
    schema = json.loads(Path("isolated.json").read_text())
    X = np.memmap("isolated.f32", dtype="f4", mode="r", shape=(len(y), len(schema)))
    scores = []
    for tag in params["models"]:
        folder = Path("validation_models")
        keys = json.loads((folder / (tag + ".json")).read_text())
        model = load_predictor(folder, tag, keys, threads=8)
        cols = [schema.index(t) for t in keys]
        scores.append(model(np.ascontiguousarray(X[:, cols])))
    pred = blend(g, scores, params["blend"], params["weights"])
    pred += np.load("prior_valid.npy")
    from refine import mixed

    pred += mixed(g, X[:, schema.index(["fixed", "p"])]) + np.load("lp4.npy")
    result = float(g.ndcg(y, pred).mean())
    print("Isolated day-4 NDCG@10", result)
    Path("isolated_score.json").write_text(
        json.dumps(dict(ndcg10=result, searches=len(counts), rows=len(y)), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    if not args.evaluate_only:
        build(args.data)
    if not args.build_only:
        evaluate()
