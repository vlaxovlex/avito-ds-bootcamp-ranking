"""Локальные текстовые признаки. Все сравнения проводятся внутри одной выдачи"""

import re

import numpy as np
from scipy.sparse import csr_matrix

_TOKEN = re.compile(r"[а-яa-z]+|[0-9]+")
_LATIN = re.compile("[a-z]")
_UPPER = re.compile("[А-ЯЁA-Z]")
_PUNCT = re.compile(r"[^\s\w]")
_NEW = re.compile(r"\b(?:нов(?:ый|ых|ая|ые|ое)|новинк\w*|new|запечатан\w*|с бирк\w*)\b")
_USED = re.compile(r"\b(?:б[ /.-]?у|неисправ\w*|на запчасти|в ремонт|дефект\w*|разбор\w*)\b")
_BUNDLE = re.compile(r"\b(?:набор\w*|пакет\w*|лот\w*|комплект\w*|опт\w*|шт|вместе)\b")
_AUTH = re.compile(r"\b(?:ориг\w*|orig\w*|натурал\w*)\b")
_FIELDS = (
    "q_len q_ntok len ntok upper latin punct hidden new used bundle auth "
    "word cov scov sjac extra num num_hit num_miss substr first end prefix"
).split()


def _trigrams(s):
    s = " " + s + " "
    return dict.fromkeys(s[i : i + 3] for i in range(len(s) - 2))


def _block(queries, titles, group, pctr, price, age):
    # Distinct vocabularies ensure that sparse matrix products stay within searches
    n = len(group)
    m = len(queries)
    sizes = np.bincount(group, minlength=m)
    bounds = np.r_[0, sizes.cumsum()]
    terms, qwidth, width = [], [], []
    tf = np.empty((n, len(_FIELDS)), np.float32)
    counts = np.empty(n, np.int32)
    offset = 0
    for j, query in enumerate(queries):
        query = query or ""
        qw = _TOKEN.findall(query.lower().replace("ё", "е"))
        q = " ".join(qw)
        qs = set(qw)
        qnum = {s for s in qs if s.isdigit()}
        qstem = {s if s.isdigit() else s[:5] for s in qs}
        vocab = {s: k + offset for k, s in enumerate(_trigrams(q))}
        qwidth.append(len(vocab))
        for i in range(bounds[j], bounds[j + 1]):
            raw = titles[i] or ""
            low = raw.lower().replace("ё", "е")
            tw = _TOKEN.findall(low)
            t = " ".join(tw)
            ts = set(tw)
            tstem = {s if s.isdigit() else s[:5] for s in ts}
            match, partial = len(ts & qs), len(tstem & qstem)
            nt, nq = max(1, len(ts)), max(1, len(qs))
            num = len(qnum & ts)
            length = max(1, len(raw))
            tf[i] = (
                len(query),
                len(qw),
                len(raw),
                len(tw),
                len(_UPPER.findall(raw)) / length,
                len(_LATIN.findall(low)) / length,
                len(_PUNCT.findall(low)),
                "[скрыто]" in low,
                bool(_NEW.search(low)),
                bool(_USED.search(low)),
                bool(_BUNDLE.search(low)),
                bool(_AUTH.search(low)),
                match / (nt * nq) ** 0.5,
                match / nq,
                partial / max(1, len(qstem)),
                partial / max(1, len(tstem) + len(qstem) - partial),
                len(tstem) - partial,
                sum(s.isdigit() for s in tw),
                num,
                len(qnum) - num,
                bool(q and q in t),
                bool(qw and tw and qw[0][:5] == tw[0][:5]),
                bool(qw and qw[-1][:5] in tstem),
                bool(q and t.startswith(q)),
            )
            grams = _trigrams(t)
            counts[i] = len(grams)
            terms.extend([vocab.setdefault(s, len(vocab) + offset) for s in grams])
        width.append(len(vocab))
        offset += len(vocab)

    f = dict(zip(_FIELDS, tf.T))
    col = np.asarray(terms, np.int32)
    del terms
    row = np.repeat(np.arange(n, dtype=np.int32), counts)
    term_group = np.repeat(np.arange(m, dtype=np.int32), width)
    in_q = np.arange(offset) < (np.cumsum(width) - width + qwidth)[term_group]
    qn = np.maximum(1, np.asarray(qwidth)[group])
    dot = np.bincount(row, in_q[col], minlength=n)
    f["char"] = dot / np.sqrt(qn * np.maximum(1, counts))
    # Binary TF, smoothed IDF. Only titles contribute to document frequencies
    df = np.bincount(col, minlength=offset)
    w = 1.0 + np.log((1 + sizes[term_group]) / (1 + df))
    q2 = np.bincount(term_group, w * w * in_q, minlength=m)[group]
    t2 = np.bincount(row, w[col] ** 2, minlength=n)
    prod = np.bincount(row, (w * w * in_q)[col], minlength=n)
    f["tfidf"] = prod / np.sqrt(np.maximum(q2 * t2, 1))
    f["char_cov"] = prod / np.maximum(q2, 1)
    f["unique"] = np.bincount(row, df[col] == 1, minlength=n) / np.maximum(1, counts)

    # Pairwise cosine. Exclude the current item from all neighborhood statistics
    norm = w[col] / np.sqrt(t2[row])
    x = csr_matrix((norm, col, np.r_[0, counts.cumsum()]), shape=(n, offset))
    sim = x @ x.T
    sim.setdiag(0.0)
    sim.eliminate_zeros()
    denom = np.maximum(1, sizes[group] - 1)
    mass = sim @ np.ones(n)
    f["typ"] = mass / denom
    f["close"] = sim.max(axis=1).toarray().ravel()
    f["dupes"] = (sim > 0.8).sum(axis=1).A1
    avg = np.bincount(group, pctr, minlength=m)[group] / sizes[group]
    std = np.sqrt(np.bincount(group, (pctr - avg) ** 2, minlength=m)[group] / sizes[group])
    high = (pctr > avg + 0.7 * std).astype(float)
    nhigh = np.bincount(group, high, minlength=m)[group] - high
    f["hi"] = (sim @ high) / np.maximum(1, nhigh)
    f["hi_delta"] = f["hi"] - f["typ"]
    # Squared similarities emphasize close substitutes. Shrink to the same item
    # when there are no sufficiently similar neighbors
    sim.data **= 2
    sqmass = sim @ np.ones(n)
    for key, value in [("price", price), ("pctr", pctr), ("age", np.log1p(np.maximum(age, 0)))]:
        f["d_" + key] = (sqmass * value - sim @ value) / (0.15 + sqmass)
    return f


def compute(queries, titles, group, pctr, logprice, age):
    """Return one float32 vector per feature. Group ids must be sorted, 0..Q-1"""
    out = {}
    start = 0
    while start < len(group):
        end = np.searchsorted(group, group[min(start + 16000, len(group) - 1)], side="right")
        left, right = group[start], group[end - 1] + 1
        sl = slice(start, end)
        data = _block(
            queries[left:right],
            titles[sl],
            group[sl] - left,
            np.nan_to_num(pctr[sl], posinf=0, neginf=0),
            np.nan_to_num(logprice[sl], posinf=0, neginf=0),
            np.nan_to_num(age[sl], posinf=0, neginf=0),
        )
        for name, vec in data.items():
            if name not in out:
                out[name] = np.empty(len(group), np.float32)
            out[name][sl] = vec
        start = end
    return {"lx_" + name: arr for name, arr in out.items()}
