"""Relevance of model, brand, modifiers and non-query words inside one search

Reads aligned titles from strings.jsonl and pctr from meta.npz. No fitted vocabulary,
corpus frequencies, identifiers or target statistics are needed
"""

import json
import re
import time
from functools import lru_cache
from math import log

import numpy as np

TOKEN = re.compile(r"[а-яёa-z]+|[0-9]+")
STOP = set("и с у на в по для от под за к из или без б о до the and for with купить продам".split())
ALIAS = {
    "айфон": "iphone",
    "айфона": "iphone",
    "айфонa": "iphone",
    "айфоны": "iphone",
    "эпл": "apple",
    "айпад": "ipad",
    "макбук": "macbook",
    "про": "pro",
    "макс": "max",
    "плюс": "plus",
    "ультра": "ultra",
    "мини": "mini",
    "лайт": "lite",
    "гб": "gb",
    "тб": "tb",
    "самсунг": "samsung",
    "галакси": "galaxy",
    "хуавей": "huawei",
    "хонор": "honor",
    "ксиаоми": "xiaomi",
    "сяоми": "xiaomi",
    "редми": "redmi",
    "поко": "poco",
    "плейстейшен": "playstation",
    "пс": "ps",
    "playstation": "ps",
    "иксбокс": "xbox",
    "сони": "sony",
    "нинтендо": "nintendo",
    "бмв": "bmw",
    "мерседес": "mercedes",
    "хендай": "hyundai",
    "хундай": "hyundai",
    "киа": "kia",
    "ауди": "audi",
    "тойота": "toyota",
    "тойоты": "toyota",
    "фольксваген": "volkswagen",
    "ниссан": "nissan",
    "рено": "renault",
    "шкода": "skoda",
    "пежо": "peugeot",
    "форд": "ford",
    "найк": "nike",
    "адидас": "adidas",
    "зара": "zara",
    "манго": "mango",
    "женские": "жен",
    "женская": "жен",
    "женский": "жен",
    "мужские": "муж",
    "мужская": "муж",
    "мужской": "муж",
    "мужское": "муж",
    "женское": "жен",
}
CYR = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e yu ya".split(),
        )
    )
)
SUFFIX = re.compile(
    r"(?:ыми|ами|ого|его|ому|ыми|ими|ая|яя|ой|ое|ее|ие|ые|ый|ий|ую|юю|ых|их|ам|ом|ов|ок|ах|ям|ев|ет|а|и|ы|я|у|е|о)$"
)
ACCESSORY = re.compile(
    r"\b(?:чехол|чехлы|адаптер|кабель|запчаст\w*|коробк\w*|ремонт\w*|стекл\w*|защит\w*|пленк\w*|аренд\w*|насадк\w*|разбор\w*|аккумулятор\w*|копия|реплик\w*|аналог\w*|заправк\w*|прокат)\b"
)
PROMO = re.compile(
    r"\b(?:отправк\w*|скидк\w*|доставк\w*|гаранти\w*|рассрочк\w*|в наличии|на заказ|акци\w*|опт\w*|бесплатн\w*|срочн\w*|торг)\b"
)
VARIANTS = set("max pro plus ultra mini lite slim super ti fe se air premium".split())


@lru_cache(maxsize=16384)
def canonical(token):
    """Cache only a deterministic conversion of one word, never its frequency"""
    token = ALIAS.get(token, token)
    if token.isascii():
        return token
    if len(token) >= 5:
        token = SUFFIX.sub("", token)
    return token.translate(CYR).replace("_", "")


def parse(text):
    words = [w for w in TOKEN.findall(text) if w not in STOP]
    normalized = [canonical(w) for w in words]
    latin = [n for w, n in zip(words, normalized) if len(w) > 1 and w.isascii() and w.isalpha()]
    nums = [w for w in words if w.isdigit()]
    return normalized, latin, nums


FIELDS = (
    "coverage idf bm25 span offset purity pair num_extra num_dist variant part promo "
    "latin_hit latin_extra latin_freq detail_freq detail_ctr detail_max idf_rank idf_z "
    "bm_rank bm_gap better stronger"
).split()


def one_search(query, titles, pctr):
    q, brands, numbers = parse(query.lower().replace("ё", "е"))
    qtokens = list(dict.fromkeys(q))
    qs = set(qtokens)
    special = qs & VARIANTS
    qn = set(numbers)
    pairs = set(zip(q, q[1:]))
    n = len(titles)
    out = np.empty((n, len(FIELDS)), np.float32)
    rows = []
    freq, ctr = {}, {}
    length = 0
    for raw, prob in zip(titles, pctr.tolist()):
        low = raw.lower().replace("ё", "е")
        tw, latin, nums = parse(low)
        length += len(tw)
        tok = dict.fromkeys(tw)
        for w in tok:
            freq[w] = freq.get(w, 0) + 1
            ctr[w] = ctr.get(w, 0.0) + prob
        rows.append((tw, tok, latin, nums, low))
    mean_len = max(length / n, 1.0)
    mean = float(pctr.mean())
    spread = 0.01 + float(pctr.std())
    # Dampen the penalty for query terms absent in all candidates. Their absence
    # is consistent with a typo, an implicit attribute or a different spelling
    weight = {
        w: (1.35 if w.isdigit() or w in brands else 1.0) * (0.2 + log((n + 2) / (freq[w] + 1)))
        if w in freq
        else 0.15
        for w in qtokens
    }
    total = sum(weight.values()) or 1.0
    for i, (tw, tok, latin, nums, low) in enumerate(rows):
        hits = [j for j, w in enumerate(tw) if w in qs]
        matched = [w for w in qtokens if w in tok]
        num = set(nums)
        cover = sum(weight[w] for w in matched) / total
        span = hits[-1] - hits[0] + 1 if hits else 0
        dist = 0.0
        if qn and num and not qn.issubset(num):
            dist = max(min(abs(int(x) - int(y)) / (1 + int(x)) for y in num) for x in qn)
        other = [w for w in tok if w not in qs and len(w) > 1]
        latin_other = [w for w in latin if w not in qs]
        # Compare extra words against their *other* occurrences in the same list
        extra = [
            (ctr[w] - float(pctr[i]) - (freq[w] - 1) * mean) / (spread * (freq[w] + 1))
            for w in other
            if freq[w] > 1
        ]
        out[i, :18] = (
            len(matched) / max(1, len(qtokens)),
            cover,
            cover / (0.7 + 0.3 * len(tw) / mean_len),
            len(matched) / max(1, span),
            hits[0] if hits else -1,
            len(matched) / max(1, len(tok)),
            sum(pair in pairs for pair in zip(tw, tw[1:])),
            len(num - qn),
            min(10.0, dist),
            len((VARIANTS & tok.keys()) ^ special),
            bool(ACCESSORY.search(low)),
            bool(PROMO.search(low)),
            sum(w in tok for w in brands),
            len(latin_other),
            max((freq[w] for w in latin_other), default=0) / n,
            max((freq[w] for w in other), default=0) / n,
            sum(extra) / max(1, len(extra)),
            max(extra, default=0.0),
        )
    w, b = out[:, 1], out[:, 2]
    out[:, 18] = (w[:, None] < w).mean(1)
    out[:, 19] = (w - w.mean()) / (0.03 + w.std())
    out[:, 20] = (b[:, None] < b).mean(1)
    out[:, 21] = b - b.max()
    high = pctr[:, None] < pctr
    out[:, 22] = (high & (w[:, None] <= w)).sum(1)
    out[:, 23] = (high & (b[:, None] < b)).sum(1)
    return out


def main():
    t = time.monotonic()
    with np.load("meta.npz") as source:
        p = np.nan_to_num(source["p"])
    output = np.empty((len(p), len(FIELDS)), "f4")
    start = 0
    with open("strings.jsonl", encoding="utf8") as stream:
        for j, line in enumerate(stream):
            query, titles = json.loads(line)
            end = start + len(titles)
            output[start:end] = one_search(query, titles, p[start:end])
            start = end
            if j % 10000 == 0:
                print(start, round(time.monotonic() - t, 1), flush=True)
    assert start == len(p)
    assert all(np.isfinite(v).all() for v in output.T)
    np.savez("words.npz", **{"wd_" + k: v for k, v in zip(FIELDS, output.T)})
    print(start, "rows,", len(FIELDS), "features,", round(time.monotonic() - t, 1), "s")


if __name__ == "__main__":
    main()
