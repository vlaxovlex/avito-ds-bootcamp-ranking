"""Historical query and category term preferences, using only mature training days

Run after prepare.py and intent.py. No extra files beyond those outputs are needed
"""

import json
from array import array
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path

import numpy as np

from common import Groups
from recal import adjusted
from words import STOP, TOKEN, canonical


def terms(s):
    return {
        canonical(w)
        for w in TOKEN.findall(s.lower().replace("ё", "е"))
        if len(w) > 1 and w not in STOP
    }


@lru_cache(maxsize=65536)
def key(s):
    return int.from_bytes(blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def itemkey(item):
    try:
        if len(item) == 24:
            return int.from_bytes(bytes.fromhex(item[:16]), "little")
    except ValueError:
        pass
    return key(item)


def lookup(index, keys, values=None):
    idx = np.minimum(np.searchsorted(index, keys), len(index) - 1)
    ok = index[idx] == keys
    return ok if values is None else np.where(ok, values[idx], 0.0)


class LexPrior:
    def __init__(self, path):
        with np.load(path) as data:
            self.items = data["items"]
            self.qk = data["qk"]
            self.qv = data["qv"]
            self.ck = data["ck"]
            self.cv = data["cv"]

    def score(self, rows):
        query = rows[0].get("query") or ""
        base = terms(query)
        q = key("Q:" + query)
        ids = np.asarray([itemkey(r["item_id"]) ^ q for r in rows], dtype="u8")
        out = 0.2 * lookup(self.items, ids)
        terms_by_row = [terms(r.get("title") or "") - base for r in rows]
        cnt = np.asarray([len(t) for t in terms_by_row])
        idx = np.repeat(np.arange(len(rows)), cnt)
        wordkeys = np.array([key(w) for t in terms_by_row for w in sorted(t)], dtype="u8")
        categories = np.array([int(float(r.get("category") or -1)) for r in rows], dtype="i8").view(
            "u8"
        )
        qa = lookup(self.qk, wordkeys ^ np.uint64(q), self.qv)
        ca = lookup(self.ck, wordkeys ^ categories[idx], self.cv)
        out += 0.7 * np.bincount(idx, weights=qa + 0.3 * ca, minlength=len(rows)) / np.sqrt(1 + cnt)
        return out


def train(raw, queries, day, path):
    import scipy.sparse as sp

    cutoff = min(day - 1, 5)
    eligible = raw["day"] < cutoff
    qkeys = np.asarray([key("Q:" + s) for s in queries], dtype="u8")
    ids = raw["item"][eligible].view("u4").reshape(-1, 3)[:, :2].copy().view("u8").ravel()
    items = np.unique(qkeys[raw["query"][eligible]] ^ ids)
    del ids
    active = raw["use"] > 0
    mask = eligible[active]
    b = raw[eligible & active]
    n = len(b)
    g = Groups(b["group"])
    y = b["y"].astype(float)
    w = y / g.dcg(y, y)[g.g]
    p = adjusted(b["p"])
    z = (p - g.mean(p)) / (0.02 + g.mean((p - g.mean(p)) ** 2) ** 0.5)
    text = np.load("intent.npz")["it_rel"][mask]
    textz = (text - g.mean(text)) / (0.05 + g.mean((text - g.mean(text)) ** 2) ** 0.5)
    prob = np.exp(0.6 * z + 0.3 * textz)
    expected = g.sum(w) * (prob / g.sum(prob))
    del p, z, text, textz, prob, g
    vocab = {}
    ids = array("i")
    ind = array("i", [0])
    offset = 0
    with open("strings.jsonl", encoding="utf-8") as f:
        for line in f:
            if len(ind) - 1 == n:
                break
            query, titles = json.loads(line)
            if mask[offset]:
                base = terms(query)
                for title in titles:
                    ids.extend(vocab.setdefault(a, len(vocab)) for a in sorted(terms(title) - base))
                    ind.append(len(ids))
            offset += len(titles)
    assert len(ind) == n + 1
    x = sp.csr_matrix(
        (np.ones(len(ids), "f4"), np.array(ids), np.array(ind)), shape=(n, len(vocab))
    )
    del ids, ind
    words = np.asarray([key(s) for s in vocab], dtype="u8")
    del vocab

    def table(index, den, smooth, topkeys):
        def aggregate(z):
            return sp.csr_matrix((z, (index, np.arange(n))), shape=(int(index.max() + 1), n)) @ x

        counts = aggregate(den).tocoo()
        actual = aggregate(w)
        actual = np.asarray(actual[counts.row, counts.col]).ravel()
        scores = np.log((actual + smooth) / (counts.data + smooth))
        k = words[counts.col] ^ topkeys[counts.row]
        order = np.argsort(k)
        ordered = k[order]
        if np.any(ordered[1:] == ordered[:-1]):
            raise ValueError("Duplicate query or category term keys")
        return ordered, scores[order]

    qk, qv = table(b["query"], np.full(n, 0.035), 2, qkeys)
    ck, cv = table(b["category"], expected, 6, np.arange(b["category"].max() + 1, dtype="u8"))
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, items=items, qk=qk, qv=qv, ck=ck, cv=cv)


def build(day, path=None, fit=True):
    if path is None:
        path = (
            Path("models/lexprior.npz")
            if day >= 8
            else Path(f"validation_models/lexprior{day}.npz")
        )
    raw = np.memmap(
        "rows.dat",
        dtype=np.dtype([tuple(v) for v in json.loads(Path("schema.json").read_text())]),
        mode="r",
    )
    queries = json.loads(Path("queries.json").read_text(encoding="utf-8"))
    if fit:
        train(raw, queries, day, path)
    print(day, path, Path(path).stat().st_size, flush=True)
    model = LexPrior(path)
    active = raw["use"] > 0
    mask = (raw["day"] == day if day < 5 else raw["day"] >= 8)[active]
    b = raw[active][mask]
    out = np.empty(len(b))
    off = 0
    pos = 0
    with open("strings.jsonl", encoding="utf-8") as f:
        for line in f:
            if pos == len(out):
                break
            query, titles = json.loads(line)
            if mask[off]:
                group = b[pos : pos + len(titles)]
                rows = [
                    {
                        "query": query,
                        "title": title,
                        "category": cat,
                        "item_id": item.hex(),
                    }
                    for title, cat, item in zip(titles, group["category"], group["item"].tolist())
                ]
                out[pos : pos + len(titles)] = model.score(rows)
                pos += len(titles)
            off += len(titles)
    assert pos == len(out)
    return out


if __name__ == "__main__":
    import sys

    for d in map(int, (s for s in sys.argv[1:] if s != "--pretrained")):
        np.save(f"lp{d}.npy", build(d, fit=d != 8 or "--pretrained" not in sys.argv))
