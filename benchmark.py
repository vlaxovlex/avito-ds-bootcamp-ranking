import json
from pathlib import Path

import numpy as np

from common import Groups
from compare import blend, get
from validate import scalar_ndcg
from rerank import rerank
from refine import delta as correction, variants


def score_table(spec, day=4):
    m = np.load("meta.npz")
    q = m["day"] == day
    g = Groups(m["group"][q])
    y = m["y"][q]
    rows = {}
    individuals = {}
    previous = {}
    v4 = {}
    v2 = {}
    delta_v2 = {}
    differences = {}
    for mode in (
        "full",
        "thin2",
        "thin3",
        "r701",
        "r702",
        "r703",
        "r704",
        "r8931",
        "r1117",
        "r1118",
        "r1119",
        "r1491",
        "r1492",
        "r2510",
        "r2511",
        "r2512",
        "r2513",
        "past",
        "noctx",
    ):
        if day != 4 and mode.startswith("thin"):
            continue
        ext = "" if mode == "full" else "_" + mode
        p = get(spec["models"], day, ext)
        scores = blend(g, p, spec["blend"], spec["weights"])
        old = g.ndcg(y, scores)
        scores = scores + rerank(mode)
        ref = g.ndcg(y, scores)
        v4[mode] = float(ref.mean())
        scores += correction(mode, day)
        assert np.isfinite(scores).all()
        ndcg = g.ndcg(y, scores)
        np.testing.assert_allclose(scalar_ndcg(y, scores, g), ndcg, atol=1e-12, rtol=0.0)
        base = blend(g, get(["boost", "seq0", "xcorr"], day, ext), "z", [2, 1, 1])
        v2[mode] = float(g.ndcg(y, base).mean())
        delta_v2[mode] = ndcg - g.ndcg(y, base)
        previous[mode] = float(old.mean())
        differences[mode] = ndcg - ref
        rows[mode] = float(ndcg.mean())
        individuals[mode] = {k: float(g.ndcg(y, v).mean()) for k, v in zip(spec["models"], p)}
    paired = {}
    for label, scenarios in [
        ("third", [m for m in variants(4) if m not in ("thin2", "full", "r703")]),
        ("final_check", ["r2510", "r2511", "r2512", "r2513"]),
        ("additional", ["r8931", "r1117", "r1118", "r1119", "r1491", "r1492"]),
        ("dev", ["thin3", "r701", "r702", "r704"]),
        ("half", ["thin2", "r703"]),
    ]:
        # Keep each query as one observation across all scenarios
        delta = np.mean([differences[s] for s in scenarios], axis=0)
        diffs = []
        rng = np.random.default_rng(2026)
        for _ in range(40):
            diffs.extend(rng.choice(delta, (100, len(delta))).mean(1))
        paired[label] = dict(
            v2=float(np.mean([v2[m] for m in scenarios])),
            v3=float(np.mean([previous[m] for m in scenarios])),
            v4=float(np.mean([v4[m] for m in scenarios])),
            v5=float(np.mean([rows[m] for m in scenarios])),
            delta=float(delta.mean()),
            interval=np.quantile(diffs, [0.025, 0.975]).tolist(),
        )
    report = {
        "paired": paired,
        "v2": v2,
        "v3": previous,
        "v4": v4,
        "day": day,
        "searches": len(g.st),
        "rows": int(q.sum()),
        "pctr": float(g.ndcg(y, m["p"][q]).mean()),
        "ensemble": rows,
        "model_scores": individuals,
    }
    return report


if __name__ == "__main__":
    spec = json.loads(Path(__file__).with_name("ensemble.json").read_text(encoding="utf-8-sig"))
    report = score_table(spec)
    print(json.dumps(report, indent=2))
    Path(__file__).with_name("metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
