"""Unlabelled buyer intent from other same-day searches. No cross-day edges"""

import json, sys
import numpy as np
from common import load, Groups
from words import canonical, TOKEN, STOP
from functools import lru_cache


@lru_cache(maxsize=100000)
def tokens(t):
    return frozenset(
        canonical(s)
        for s in TOKEN.findall(t.lower().replace("ё", "е"))
        if len(s) > 1 and s not in STOP
    )


def context(b, selected, text, queries, folds, seed):
    g = Groups(b["group"])
    r = b[g.st]
    part = np.random.default_rng(seed).permutation(len(r)) % folds
    # Reference history from the first candidate in lexicographic item order
    clock = r["hcat"] * 3600
    use = np.isfinite(clock) & (r["views"] > 0) & (r["vcat"] > 0)
    key = (part, r["loc"], r["views"], r["vcat"], r["median"])
    idx = np.lexsort((clock, *key[::-1]))
    idx = idx[use[idx]]
    gap = np.diff(clock[idx])
    same = gap <= 3600
    for v in key:
        same &= v[idx[:-1]] == v[idx[1:]]
    pieces = np.split(idx, 1 + np.flatnonzero(~same))
    out = np.zeros((len(selected), 11), "f4")
    offsets = np.full(len(b), -1, "i4")
    offsets[selected] = np.arange(len(selected))
    lp = np.log1p(b["price"])
    from recal import adjusted
    from collections import Counter

    p = adjusted(b["p"])
    z0 = (p - g.mean(p)) / (0.01 + np.sqrt(g.mean((p - g.mean(p)) ** 2)))
    z = np.clip(z0, -2, 2)
    age = np.log1p(b["age"])
    agez = np.clip((age - 4.65) / 1.82, -2, 2)
    for seq in pieces:
        if len(seq) < 2:
            continue
        for si in seq:
            k = g.st[si]
            pos = offsets[k]
            if pos < 0:
                continue
            base = tokens(queries[r["query"][si]])
            others = seq[(seq != si) & (abs(clock[seq] - clock[si]) <= 2400)]
            if not len(others):
                continue
            local = np.arange(k, k + g.size[si])
            names = [tokens(s) - base for s in text[int(r["group"][si])]]
            titles = set(b["item"][local].tolist())
            cur = Counter(w for candidates in names for w in candidates)
            pr = lp[local]
            p0 = np.median(pr)
            rows = slice(pos, pos + len(local))
            # The signed change in the price distribution around a reformulation
            prices = [[], []]
            additions = {}
            for j in others:
                if r["query"][si] == r["query"][j]:
                    continue
                alt = tokens(queries[r["query"][j]])
                extra = alt - base
                if not extra:
                    continue
                direction = int(clock[j] > clock[si])
                prices[direction].append(np.median(lp[g.st[j] : g.st[j] + g.size[j]]))
                if direction:
                    dt = clock[j] - clock[si]
                    power = (1 if alt & base else 0.65) / np.sqrt(1 + dt / 500) / len(extra) ** 0.5
                    for w in extra:
                        additions[w] = max(additions.get(w, 0), power)
            for direction in (0, 1):
                if prices[direction]:
                    out[rows, direction] = np.clip(
                        abs(pr - p0) - abs(pr - np.median(prices[direction])), -1.2, 1.2
                    )
            for l, terms in enumerate(names):
                out[pos + l, 2] = sum(
                    additions.get(w, 0) * (1 - cur[w] / len(names)) for w in terms
                )

            # Transfer associations with words and price bands from other listings
            for direction, js in enumerate(
                [others[clock[others] < clock[si]], others[clock[others] > clock[si]]]
            ):
                if not len(js):
                    continue
                cnt = Counter()
                total = 0
                resp = Counter()
                valid = []
                for j in js:
                    weight = 1 / (1 + abs(clock[j] - clock[si]) / 600) ** 0.5
                    for row, title in enumerate(text[int(r["group"][j])], g.st[j]):
                        if b["item"][row].tobytes() in titles:
                            continue
                        valid.append(row)
                        total += weight
                        for w in tokens(title):
                            if w in cur:
                                cnt[w] += weight
                                resp[w] += z[row] * weight
                if not valid:
                    continue
                if total >= 3:
                    for l, terms in enumerate(names):
                        if not terms:
                            continue
                        out[pos + l, 3 + direction] = (
                            sum(cnt[w] / total for w in terms) / len(terms) ** 0.5
                        )
                        out[pos + l, 5 + direction] = (
                            sum(resp[w] / (cnt[w] + 5) for w in terms) / len(terms) ** 0.5
                        )
                if direction:
                    kernel = np.exp(-abs(pr[:, None] - lp[valid][None, :]) / 0.3)
                    weights = np.exp(np.clip(z0[valid], -2, 2))
                    out[rows, 7] = np.average(kernel, axis=1, weights=weights)
                    out[rows, 8] = (kernel @ z[valid]) / (kernel.sum(axis=1) + 3)
                if len(valid) >= 5:
                    similar = np.exp(-abs(age[local, None] - age[valid][None, :]) / 0.6)
                    out[rows, 9] += similar @ z[valid] / (similar.sum(axis=1) + 4)
                    if direction:
                        out[rows, 10] = (agez[local] - agez[local].mean()) * agez[valid].mean()
    return out


def build(mode):
    a = load()
    meta = np.load("meta.npz")

    target_day = 3 if mode == "day3" else 4
    mask = (a["day"] == target_day) if mode != "test" else a["day"] >= 8
    take = (meta["day"] == target_day) if mode != "test" else meta["day"] >= 8
    block = a[mask]
    del a
    text = {}
    gids = np.unique(block["group"])
    with open(
        {"val": "train", "day3": "d3", "test": "test"}[mode] + "_titles.jsonl", encoding="utf8"
    ) as f:
        for i, line in zip(gids, f, strict=True):
            text[int(i)] = json.loads(line)
    queries = json.load(open("queries.json", encoding="utf8"))
    variants = (
        [
            ("full", 1, 0),
            ("thin3", 3, 42),
            ("r701", 3, 701),
            ("r702", 3, 702),
            ("r704", 3, 704),
            ("r8931", 3, 8931),
            ("thin2", 2, 43),
            ("r703", 2, 703),
        ]
        if mode == "val"
        else [("test", 1, 0)]
    )
    if mode == "val":
        variants.extend((f"r{k}", 3, k) for k in [1117, 1118, 1119])
    if mode == "val":
        variants.extend((f"r{k}", 3, k) for k in [1491, 1492, 2510, 2511, 2512, 2513])
    if mode == "day3":
        variants = [(f"r{k}", 3, k) for k in (613, 614, 615)]
    for name, n, seed in variants:
        res = np.zeros((take.sum(), 11), "f4")
        for d in np.unique(block["day"]):
            sub = block[block["day"] == d]
            idx = np.flatnonzero(sub["use"] > 0)
            res[meta["day"][take] == d] = context(sub, idx, text, queries, n, seed)
        np.save("signals_" + name, res)
        print(name, np.count_nonzero(res[:, 0]), np.count_nonzero(res[:, 4]), flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
