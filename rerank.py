"""Training-only item statistics and a within-day reranking signal"""

import json
from pathlib import Path
import numpy as np


def bonus(items, prior):
    return 0.35 * np.isin(items, prior)


def prepare():
    rows = np.memmap(
        "rows.dat", dtype=np.dtype([tuple(v) for v in json.load(open("schema.json"))]), mode="r"
    )
    for day, cutoff, name in [(4, 3, "valid"), (8, 5, "test")]:
        # Only impressions with a completed 24-hour outcome window
        tr = rows[rows["day"] < cutoff]
        positive = np.unique(tr["item"][tr["y"] > 0])
        key, count = np.unique(tr["item"], return_counts=True)
        prior = np.intersect1d(positive, key[count < 10], assume_unique=True)
        mask = (rows["day"] == day) if day == 4 else (rows["day"] >= day)
        items = rows["item"][mask & (rows["use"] > 0)]
        effect = bonus(items, prior)
        print(name, len(prior), len(items), np.count_nonzero(effect))
        np.save("prior_" + name, effect)
        if name == "test":
            Path("models").mkdir(exist_ok=True)
            np.save("models/popularity.npy", prior)


def rerank(mode):
    delta = np.load("prior_test.npy" if mode in ("test", "online") else "prior_valid.npy")
    if mode in ("noctx", "past", "online"):
        return delta
    a = np.load("signals_" + mode + ".npy")
    return delta + signals(a)


def signals(a):
    reformulation = 0.2 * (a[:, 1] - a[:, 0]) + 0.4 * a[:, 2]
    lexical = a[:, 5] + a[:, 6] + 0.45 * (a[:, 4] - a[:, 3])
    price = 0.5 * a[:, 7] + 0.35 * a[:, 8]
    age = 0.35 * a[:, 9] - 0.12 * a[:, 10]
    return reformulation + lexical + price + age


if __name__ == "__main__":
    prepare()
