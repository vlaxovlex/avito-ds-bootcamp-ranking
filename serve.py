"""Rank a single search with trained models. No cross-search context is read"""

import json
import math
from pathlib import Path

import numpy as np

import lexical
import recal
import words
from common import Groups
from compare import blend
from serve_encoder import Encoder
from lexprior import LexPrior
from refine import mixed
from serve_local import fixed, intent

# Numeric columns. The query, title and day regime are handled separately
COLUMNS = [
    ("p", "pctr", "f4", None),
    ("price", "price", "f8", None),
    ("age", "item_age_days", "f8", None),
    ("category", "category", "i4", -1),
    ("known", "user_known", "i1", 0),
    ("hist", "user_history_present", "i1", 0),
    ("views", "user_views_7d", "i4", 0),
    ("vitem", "user_item_views_7d", "i4", 0),
    ("vcat", "user_logcat_views_7d", "i4", 0),
    ("hitem", "user_item_hours_since_view", "f8", np.nan),
    ("share", "user_logcat_view_share_7d", "f4", np.nan),
    ("hcat", "user_logcat_hours_since_view", "f8", np.nan),
    ("median", "user_logcat_median_view_price_7d", "f8", np.nan),
    ("ratio", "price_vs_user_logcat_median_7d", "f4", np.nan),
]
DTYPE = np.dtype([("group", "i4")] + [(name, dtype) for name, _, dtype, _ in COLUMNS])


def values(row):
    rec = []
    for _, key, dtype, default in COLUMNS:
        val = row.get(key)
        if val is None or val == "" or (isinstance(val, (float, np.floating)) and math.isnan(val)):
            if default is None:
                raise ValueError(f"Missing {key}")
            val = default
        else:
            val = float(val)
            if not math.isfinite(val):
                raise ValueError(f"Invalid {key}")
            if dtype.startswith("i"):
                if not val.is_integer():
                    raise ValueError(f"Invalid integer {key}")
                val = int(val)
        rec.append(val)
    if not 0 <= rec[0] <= 1 or not 0 <= rec[1] <= 1e15 or not 0 <= rec[2] <= 1e6:
        raise ValueError("pctr, price or item_age_days out of range")
    if rec[4] not in (0, 1) or rec[5] not in (0, 1) or min(rec[6:9]) < 0 or rec[-2] < 0:
        raise ValueError("Invalid user history")
    return tuple(rec)


def check_group(rows):
    if not 1 <= len(rows) <= 256:
        raise ValueError("Supply a search with 1 to 256 candidates")
    if any(len(r.get("title") or "") > 4096 or len(r.get("query") or "") > 4096 for r in rows):
        raise ValueError("Query or title too long")
    ids = [r.get("item_id") for r in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(rows):
        raise ValueError("Non-empty unique string item_id required")
    if any("target" in r for r in rows):
        raise ValueError("Unexpected label in inference")
    if (
        len({r.get("search_id") for r in rows}) != 1
        or len({r.get("query") or "" for r in rows}) != 1
    ):
        raise ValueError("Expected a single search and a single query")
    return sorted(range(len(rows)), key=ids.__getitem__)


NO_CONTEXT = frozenset(("session", "context", "sequence", "jumps"))


def feature_packs(rows, encoder, history_gap_days=0):
    """Return original row indices in item_id order, the group and current-search packs"""
    if not isinstance(history_gap_days, (int, np.integer)) or not 0 <= history_gap_days <= 6:
        raise ValueError("history_gap_days must be an integer from 0 to 6")
    order = check_group(rows)
    regimes = {float(r["day"]) >= 3 if r.get("day") not in (None, "") else True for r in rows}
    if len(regimes) != 1:
        raise ValueError("Mixed pctr regimes in one search")
    a = np.array([(0, *values(rows[i])) for i in order], dtype=DTYPE)
    q = rows[0].get("query") or ""
    titles = [rows[i].get("title") or "" for i in order]
    g = Groups(a["group"])
    p = a["p"].copy()
    lex = lexical.compute(
        [q], titles, a["group"], p, np.log1p(a["price"]).astype("f4"), a["age"].astype("f4")
    )
    em = encoder.features(q, titles, p)
    it = intent(a, g, lex, em)
    wd = words.one_search(q, titles, p)
    packs = {
        "fixed": fixed(a, g, int(history_gap_days), regimes.pop()),
        "lex": lex,
        "emb": em,
        "intent": it,
        "words": {"wd_" + k: v for k, v in zip(words.FIELDS, wd.T)},
        "recal": recal.local(p, g, it["it_rel"], np.log1p(a["price"].astype("i8")), a["ratio"]),
    }
    for pack, prefix, keys, full in [
        (
            "lex",
            "lx_",
            "char tfidf word cov scov sjac typ hi close ntok len unique",
            "char typ ntok",
        ),
        ("emb", "em_", "cos typ max", "cos typ"),
    ]:
        rel = {}
        for key in keys.split():
            name = prefix + key
            g.relative(packs[pack][name], name, rel, key in full.split())
        packs[pack + "_rel"] = rel
    return order, g, packs


def feature_matrix(packs, keys):
    """Retain the training feature order and leave all unavailable columns missing"""
    n = len(packs["fixed"]["p"])
    x = np.full((n, len(keys)), np.nan, dtype="f4")
    for j, (pack, key) in enumerate(keys):
        if pack not in NO_CONTEXT:
            x[:, j] = packs[pack][key]
    if np.isinf(x).any():
        raise ValueError("Infinite feature")
    return x


def load_predictor(folder, name, keys, threads=1):
    files = [folder / (name + suffix) for suffix in (".txt", ".ubj", ".npz")]
    found = [f for f in files if f.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one trained model for {name} in {folder}")
    model_path = found[0]
    names = [key for _, key in keys]
    if model_path.suffix == ".npz":
        import torch
        from neural import net, tensor, infer

        with np.load(model_path) as data:
            mu = data["mu"]
            sd = data["sd"]
            nn_model = net(len(mu))
            nn_model.load_state_dict({k: torch.from_numpy(data[k]) for k in nn_model.state_dict()})
        return lambda x: infer(nn_model, tensor(x.copy(), mu, sd))
    if model_path.suffix == ".txt":
        import lightgbm as lgb

        model = lgb.Booster(model_file=str(model_path))
        if model.feature_name() != names:
            raise ValueError(f"Feature order mismatch for {name}")
        return lambda x: model.predict(x, raw_score=True, num_threads=threads)
    if model_path.suffix == ".ubj":
        import xgboost as xgb

        model = xgb.Booster()
        model.load_model(str(model_path))
        model.set_param({"device": "cpu", "nthread": threads})
        if model.num_features() != len(names):
            raise ValueError(f"Feature count mismatch for {name}")
        return lambda x: model.inplace_predict(x, predict_type="margin").astype(float)
    raise ValueError(f"Unsupported model {model_path}")


class Ranker:
    """Load once, then call score or rank for each separate search"""

    def __init__(self, path=None):
        root = Path(path) if path is not None else Path(__file__).resolve().parent
        if root.name == "models" and not (root / "models").is_dir():
            root = root.parent
        folder = root / "models"
        config = root / "ensemble.json"
        if not config.is_file():
            config = folder / "ensemble.json"
        settings = json.loads(config.read_text(encoding="utf-8-sig"))
        self.weights = np.asarray(settings["weights"], dtype=float)
        self.method = settings["blend"]
        if self.method not in ("raw", "z", "rank", "prob"):
            raise ValueError("Unknown blending method")
        self.members = []
        for name in settings["models"]:
            keys = json.loads((folder / (name + ".json")).read_text(encoding="utf-8-sig"))
            self.members.append((keys, load_predictor(folder, name, keys)))
        if self.weights.shape != (len(self.members),) or self.weights.sum() == 0:
            raise ValueError("Invalid ensemble weights")
        self.popular = frozenset(v.hex() for v in np.load(folder / "popularity.npy").tolist())
        self.lexprior = LexPrior(folder / "lexprior.npz")
        self.encoder = Encoder(root / "encoder")

    def score(self, rows, *, history_gap_days=0):
        """Return one score per input item in caller order. The default uses fresh history"""
        order, group, packs = feature_packs(rows, self.encoder, history_gap_days)
        preds = [predict(feature_matrix(packs, keys)) for keys, predict in self.members]
        scores = blend(group, preds, self.method, self.weights)
        scores += 0.35 * np.array([rows[i]["item_id"] in self.popular for i in order])
        scores += self.lexprior.score([rows[i] for i in order]) + mixed(group, packs["fixed"]["p"])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite score")
        result = np.empty(len(rows))
        result[order] = scores
        return result.tolist()

    def rank(self, rows, *, history_gap_days=0):
        """Return item_id and score, sorted by descending score and then item_id"""
        scores = self.score(rows, history_gap_days=history_gap_days)
        order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i]["item_id"]))
        return [dict(item_id=rows[i]["item_id"], score=scores[i]) for i in order]


if __name__ == "__main__":
    import sys

    model = Ranker()
    for line in sys.stdin.buffer:
        request = json.loads(line)
        result = model.rank(request["items"], history_gap_days=request.get("history_gap_days", 0))
        print(json.dumps(result, allow_nan=False), flush=True)
