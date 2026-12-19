"""Audit the coverage of the proposed time check. Does not feed into predictions"""

import json
from pathlib import Path
import numpy as np
from common import load
from session import edges


def audit():
    x = load()
    result = {}
    for name, mask in [("day4", x["day"] == 4), ("test", x["day"] >= 8)]:
        b = x[mask]
        i, j, dt = edges(b, None)
        same = b["day"][i] == b["day"][j]
        i, j, dt = i[same], j[same], dt[same]
        gap = (b["hcat"][j] - b["hcat"][i]) * 3600
        err = abs(gap - dt)
        bad = err > np.maximum(4, b["age"][i] * 0.012)
        result[name] = dict(
            rows=len(b),
            links=len(i),
            clock_known=int(np.isfinite(err).sum()),
            mismatch=int(bad.sum()),
        )
    # Adjacent observations within an item, history and location key. Up to 24 h apart
    keys = ["item", "loc", "known", "views"]
    order = np.lexsort((b["age"], *(b[k] for k in keys[::-1])))
    i, j = order[:-1], order[1:]
    ok = b["day"][i] + 1 == b["day"][j]
    for k in keys:
        ok &= b[k][i] == b[k][j]
    i, j = i[ok], j[ok]
    dt = (b["age"][j] - b["age"][i]) * 86400
    gap = (b["hcat"][j] - b["hcat"][i]) * 3600
    timed = (dt > 0) & (dt < 86400)
    good = abs(dt - gap) < np.maximum(3, b["age"][i] * 0.012)
    result["test_adjacent_days"] = dict(
        candidates=int(timed.sum()),
        clock_known=int((timed & np.isfinite(gap)).sum()),
        consistent=int((timed & good).sum()),
    )
    result["seen_by_day"] = {
        int(d): float(np.mean(b["vitem"][b["day"] == d] > 0)) for d in np.unique(b["day"])
    }
    return result


if __name__ == "__main__":
    report = json.dumps(audit(), indent=2)
    Path(__file__).with_name("link_report.json").write_text(report)
    print(report)
