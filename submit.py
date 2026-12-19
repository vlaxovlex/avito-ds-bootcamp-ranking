"""Export the batch and the single-search ranking from the same base models"""

import json
import sys
from pathlib import Path

import numpy as np
from pack import export
from rerank import rerank
from refine import delta

from common import Groups
from compare import blend, get


def generate(data, out, cfg):
    meta = np.load("meta.npz")
    q = meta["day"] >= 8
    groups = Groups(meta["group"][q])
    assert groups.size.max() < 256
    for name, suffix in [("competition", ""), ("online", "_noctx")]:
        pred = get(cfg["models"], 5, suffix)
        score = blend(groups, pred, cfg["blend"], cfg["weights"])
        score += rerank("online" if suffix else "test")
        score += delta("online" if suffix else "test", 8)
        assert len(score) == q.sum() and np.isfinite(score).all()
        rank = np.empty(len(score), dtype="u1")
        rank[groups.sort(score)] = groups.n - groups.pos
        export(Path(data), Path(out) / name, rank)


if __name__ == "__main__":
    cfg = json.loads(Path(__file__).with_name("ensemble.json").read_text(encoding="utf8"))
    generate(sys.argv[1], sys.argv[2], cfg)
