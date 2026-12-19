"""Контекст других выдач того же дня. Признаки для пакетного ранжирования

Доступны только исходные признаки. Повторный показ определяется приближенно,
идентификатора пользователя в данных нет. Часть признаков опирается на более
поздние показы, поэтому для онлайна этот модуль в таком виде не подходит
"""

import json
import re
import time

import numpy as np

from common import load


def median(x, group, counts):
    """По одному значению на группу; group может быть не отсортирован"""
    end = np.cumsum(counts)
    order = np.lexsort((x, group))
    hi = end - 1 - (counts - 1) // 2
    lo = end - 1 - counts // 2
    return 0.5 * (x[order[lo]] + x[order[hi]])


def edges(b, g):
    """Пары показов одного объявления в сходном пользовательском контексте"""
    keys = ("item", "loc", "views", "known")
    order = np.lexsort((b["hcat"], b["age"], *(b[k] for k in keys[::-1])))
    i, j = order[:-1], order[1:]
    ok = np.isfinite(b["age"][i]) & np.isfinite(b["age"][j])
    for key in keys:
        ok &= b[key][i] == b[key][j]
    i, j = i[ok], j[ok]
    seconds = (b["age"][j] - b["age"][i]) * 86400.0
    # Для старых объявлений время показа, восстановленное из возраста, грубее
    alt = 3600.0 * (b["hcat"][j] - b["hcat"][i])
    close = np.abs(alt - seconds) < np.maximum(3.0, b["age"][j] * 0.012)
    seconds = np.where(close, np.maximum(0.0, alt), seconds)
    return i, j, seconds


def by_day(b, day):
    """b включает все показы ровно одного дня, включая группы без действий"""
    start = np.r_[0, np.flatnonzero(np.diff(b["group"])) + 1]
    sizes = np.diff(np.r_[start, len(b)])
    n = len(sizes)
    g = np.repeat(np.arange(n, dtype="i4"), sizes)
    q = b["query"][start]
    p = b["p"].astype("f8")
    lp = np.log1p(np.maximum(0.0, b["price"]))
    price_center = median(lp, g, sizes)
    first, second, dt = edges(b, g)
    src, dst = g[first], g[second]
    key = src.astype("i8") * n + dst
    _, pair, num = np.unique(key, return_inverse=True, return_counts=True)
    shared = num[pair]

    def center(v):
        return median(v, pair, num)[pair]

    # При сравнении разных выдач общий уровень pctr может существенно меняться
    # Вычитаем медиану изменения по общим объявлениям, оцениваем также MAD
    dp = p[second] - p[first]
    dr = np.log((0.003 + p[second]) / (0.003 + p[first]))
    base = center(dp)
    residual = dp - base
    rlog = dr - center(dr)
    mad = center(np.abs(residual))
    z = residual / (0.002 + mad)
    same = q[src] == q[dst]
    # При малом пересечении двух выдач медиана недостаточно надежна
    shrunk = dp - np.clip((shared - 1) / 3.0, 0, 1) * base
    second_edge = np.full(len(b), -1, dtype="i4")
    second_edge[first] = np.arange(len(first))
    next_id = second_edge[second]
    has_next = next_id >= 0
    after = np.where(has_next, shrunk[next_id], np.nan)
    # В данных распределение pctr резко меняется с дня 3. Сохраняем помимо
    # универсальных признаков отдельную версию для нового режима
    recent = day >= 3
    out = {}

    def scatter(name, idx, vals):
        field = np.full(len(b), np.nan, dtype="f4")
        field[idx] = vals
        out["ss_" + name] = field

    for name, x in [
        ("n_sec", dt),
        ("n_shared", shared),
        ("n_sameq", same),
        ("n_dp", dp),
        ("n_log", dr),
        ("n_median", base),
        ("n_mad", mad),
        ("n_res", residual),
        ("n_rlog", rlog),
        ("n_z", z),
        ("n_shrink", shrunk),
        ("late_dp", dp if recent else np.nan),
        ("late_res", residual if recent else np.nan),
        ("late_z", z if recent else np.nan),
        ("late_rlog", rlog if recent else np.nan),
        ("n2_res", after),
        ("late_lag", np.where(recent & (dt <= 150) & has_next, after, np.nan)),
    ]:
        scatter(name, first, x)
    for name, x in [
        ("p_sec", dt),
        ("p_shared", shared),
        ("p_sameq", same),
        ("p_dp", dp),
        ("p_res", residual),
        ("p_z", z),
    ]:
        scatter(name, second, x)
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, src, shrunk)
    out["ss_n_gap"] = np.where(np.isfinite(mx[g]), mx[g], np.nan).astype("f4")
    # При повторных страницах сопоставляем цену с более широким набором
    # результатов. Соседние запросы подбираются по часам истории или повторам
    cur = b[start]
    active = np.flatnonzero(np.isfinite(cur["hcat"]) & (cur["views"] > 0))
    ids = ("loc", "views", "vcat", "median")
    idx = active[np.lexsort((cur["hcat"][active], *(cur[k][active] for k in ids[::-1])))]
    clock = cur["hcat"][idx] * 3600
    cut = np.diff(clock) > 3600
    for k in ids:
        cut |= cur[k][idx[1:]] != cur[k][idx[:-1]]
    session = np.r_[0, np.cumsum(cut)] if len(idx) else np.array([], dtype="i4")
    run = np.r_[0, np.flatnonzero(cut | (np.diff(q[idx]) != 0)) + 1]
    end = np.r_[run[1:], len(idx)]
    page = np.full(n, np.nan)
    page[idx] = np.arange(len(idx)) - np.repeat(run, end - run)
    out["ss_page"] = page[g].astype("f4")
    alt_queries = []
    for direction, source, dest, tag in [(1, src, dst, "fwd"), (-1, dst, src, "back")]:
        other = np.full(n, -1, dtype="i4")
        if len(idx):
            shift = np.repeat(end if direction == 1 else run - 1, end - run)
            nxt = np.clip(shift, 0, len(idx) - 1)
            ok = (shift == nxt) & (session == session[nxt]) & (np.abs(clock - clock[nxt]) <= 3600)
            other[idx[ok]] = idx[nxt[ok]]
        # Дополняем контекст в случаях без часов истории
        eligible = (~same) & (dt <= 3600) & ((shared >= 2) | (b["views"][first] > 0))
        use = np.flatnonzero(eligible & (other[source] < 0))
        order = use[np.lexsort((dt[use], source[use]))]
        if len(order):
            pick = order[np.r_[True, np.diff(source[order]) != 0]]
            other[source[pick]] = dest[pick]
        alt_queries.append(np.where(other >= 0, q[other], -1))
        different = np.where(other >= 0, price_center[other], np.nan)
        out["ss_" + tag + "_price"] = (lp - different[g]).astype("f4")
    return out, b["group"][start], alt_queries


TOKEN = re.compile("[а-яa-z]+|[0-9]+")


def tokens(text):
    v = TOKEN.findall(text.lower().replace("ё", "е"))
    normalized = " " + " ".join(v) + " "
    return (
        {normalized[k : k + 3] for k in range(len(normalized) - 2)},
        {w[:5] if not w.isdigit() else w for w in v},
    )


def query_features(group, neighbors, out):
    """Как заголовок соответствует уточнениям запроса в соседних выдачах"""
    with open("queries.json", encoding="utf8") as fp:
        strings = json.load(fp)
    fields = [
        "ss_fwd_cos",
        "ss_back_cos",
        "ss_fwd_added",
        "ss_back_added",
        "ss_fwd_delta",
        "ss_back_delta",
    ]
    mat = np.full((len(group), len(fields)), np.nan, "f4")
    start = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    with open("strings.jsonl", encoding="utf8") as fp:
        for i, line in enumerate(fp):
            pos = start[i]
            alt = neighbors[:, group[pos]]
            if alt.max() < 0:
                continue
            query, titles = json.loads(line)
            base, stems = tokens(query)
            qs = [(d, *tokens(strings[j])) for d, j in enumerate(alt) if j >= 0]
            for j, title in enumerate(titles, pos):
                gram, words = tokens(title)
                base_cos = len(gram & base) / max(1, len(base) * len(gram)) ** 0.5
                for d, q, stem in qs:
                    c = len(gram & q) / max(1, len(q) * len(gram)) ** 0.5
                    extra = stem - stems
                    mat[j, d] = c
                    mat[j, d + 2] = len(extra & words) / max(1, len(extra))
                    mat[j, d + 4] = c - base_cos
        assert i + 1 == len(start)
    out.update(zip(fields, mat.T))


def main():
    t = time.time()
    a = load()
    day = a["day"].copy()
    keep = a["use"] == 1
    group = a["group"][keep]
    neighbors = np.full((2, int(a["group"][-1]) + 1), -1, "i4")
    out = {}
    for d in np.unique(day):
        selection = day == d
        data, groups, alt = by_day(a[selection], d)
        neighbors[:, groups] = alt
        idx = np.flatnonzero(day[keep] == d)
        use = keep[selection]
        for key, x in data.items():
            if key not in out:
                out[key] = np.empty(len(group), "f4")
            out[key][idx] = x[use]
        print(
            "day",
            d,
            "rows",
            len(idx),
            "next",
            np.isfinite(out["ss_n_dp"][idx]).sum(),
            "elapsed",
            round(time.time() - t, 1),
            flush=True,
        )
        del data
    del a
    query_features(group, neighbors, out)
    assert len(out) <= 35
    for key, x in out.items():
        assert len(x) == len(group) and x.dtype == np.float32
        assert np.isfinite(x).any() and not np.isinf(x).any(), key
    np.savez("session.npz", **out)
    print("saved", len(group), "rows", len(out), "features", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
