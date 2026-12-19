"""Fit the binary boosters and score the same objects under five context settings"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import Groups

t = time.time()


def log(*msg):
    print(round(time.time() - t, 1), *msg, flush=True)


def matrix(packs, idx, keys=None):
    if keys is None:
        keys = [(pack, k) for pack in packs for k in np.load(pack + ".npz").files]
    X = np.empty((len(idx), len(keys)), dtype="f4", order="F")
    curr = None
    for j, (pack, k) in enumerate(keys):
        if pack != curr:
            data = np.load(pack + ".npz")
            curr = pack
        X[:, j] = data[k][idx]
    assert not np.isinf(X).any()
    return X, keys


def main(day, method, weight, nround, seed, tag, packs):
    from lightgbm import Dataset, train

    meta = np.load("meta.npz")
    days = meta["day"]
    y = meta["y"]
    g = meta["group"]
    trainidx = np.flatnonzero(days < day)
    validx = np.flatnonzero((days == day) if day < 5 else (days >= 8))
    groups = Groups(g[trainidx])
    ev = Groups(g[validx])
    yv = y[validx]
    yt = y[trainidx]
    mask = days[trainidx] >= 3
    w = np.where(mask, weight, 1.0).astype("f4")
    idcg = groups.dcg(yt, yt)[groups.g]
    if method not in ("softbin", "xgb", "xgbgpu"):
        raise ValueError(method)
    target = (yt > 0).astype("f4")
    # Each positive weight is proportional to the row's gain in this search
    # IDCG is calculated from training labels only. No weights are live features
    w *= np.where(yt > 0, yt * 1.6 / idcg, 1.0)
    params = dict(
        objective="binary",
        learning_rate=0.045,
        num_leaves=55,
        min_data_in_leaf=175,
        feature_fraction=0.51,
        bagging_fraction=0.88,
        bagging_freq=1,
        lambda_l2=14,
        max_bin=100,
        verbose=-1,
        num_threads=9,
        seed=seed,
        force_col_wise=True,
        metric="None",
    )
    X, keys = matrix(packs, trainidx)
    if tag.startswith("delay"):
        from history import censor

        lag = np.random.default_rng(seed + 100).choice(
            5, len(groups.st), p=[0.203, 0.211, 0.193, 0.207, 0.186]
        )[groups.g]
        censor(X, keys, groups, lag)
    names = [k for pack, k in keys]
    log("training", method, day, X.shape)
    out = Path("preds")
    out.mkdir(exist_ok=True)
    file = out / f"{tag}_{day}"
    if method.startswith("xgb"):
        import xgboost as xgb

        dm = xgb.QuantileDMatrix(X, label=target, weight=w, max_bin=128, nthread=8)
        del X
        gc.collect()
        opt = dict(
            objective="binary:logistic",
            eta=0.05,
            max_depth=7,
            min_child_weight=10,
            subsample=0.80,
            colsample_bytree=0.5,
            reg_lambda=20,
            tree_method="hist",
            max_bin=128,
            nthread=8,
            seed=seed,
            device="cuda" if method.endswith("gpu") else "cpu",
        )
        model = xgb.train(opt, dm, nround)
        del dm
        model.set_param({"device": "cpu"})

        def predict(x, num):
            return model.inplace_predict(x, iteration_range=(0, num), predict_type="margin").astype(
                float
            )
    else:
        ds = Dataset(
            X,
            label=target,
            weight=w,
            feature_name=names,
            params={"num_threads": 9, "max_bin": 100, "min_data_in_leaf": 175, "verbose": -1},
        )
        ds.construct()
        del X
        gc.collect()
        log("constructed")

        def progress(env):
            if (env.iteration + 1) % 100 == 0:
                log("trees", env.iteration + 1)

        model = train(params, ds, nround, callbacks=[progress])
        imp = model.feature_importance("gain")
        log([(names[i], round(imp[i] / imp.sum() * 100, 2).item()) for i in np.argsort(-imp)[:25]])
        del ds

        def predict(x, num):
            return model.predict(x, num_iteration=num, raw_score=True, num_threads=9)

    gc.collect()
    folder = Path("models") if day == 5 else Path("validation_models")
    folder.mkdir(exist_ok=True)
    ext = ".ubj" if method.startswith("xgb") else ".txt"
    model.save_model(str(folder / (tag + ext)))
    (folder / (tag + ".json")).write_text(json.dumps(keys))
    pred = []
    past = []
    noctx = []
    for part in np.array_split(validx, int(np.ceil(len(validx) / 500000))):
        x, _ = matrix(packs, part, keys)
        pred.append(predict(x, nround))
        if "session" in packs:
            # Only earlier impressions, then a second prediction with no cross-search information
            if not x.flags.writeable:
                x = x.copy(order="F")
            history = x[:, names.index("ss_p_sec")] > 0
            for j, (pack, k) in enumerate(keys):
                if pack in ("session", "context", "sequence", "jumps"):
                    if k.startswith(("ss_p_", "cx_prev_")):
                        x[~history, j] = np.nan
                    else:
                        x[:, j] = np.nan
            if day < 5:
                past.append(predict(x, nround))
            if not x.flags.writeable:
                x = x.copy(order="F")
            for j, (pack, k) in enumerate(keys):
                if pack in ("session", "context", "sequence", "jumps"):
                    x[:, j] = np.nan
            noctx.append(predict(x, nround))
        if day == 4 and "session" in packs:
            for fold in [2, 3]:
                if not x.flags.writeable:
                    x = x.copy(order="F")
                with np.load(f"thin{fold}.npz") as alt:
                    for j, (pack, k) in enumerate(keys):
                        if pack == "session":
                            x[:, j] = alt[k]
                if "context" in packs:
                    with np.load(f"ctx{fold}.npz") as alt:
                        for j, (pack, k) in enumerate(keys):
                            if pack == "context":
                                x[:, j] = alt[k]
                if "sequence" in packs:
                    with np.load(f"seq{fold}.npz") as alt:
                        for j, (pack, k) in enumerate(keys):
                            if pack == "sequence":
                                x[:, j] = alt[k]
                if "jumps" in packs:
                    with np.load(f"jump{fold}.npz") as alt:
                        for j, (pack, k) in enumerate(keys):
                            if pack == "jumps":
                                x[:, j] = alt[k]
                z = predict(x, nround)
                np.save(str(file) + "_thin" + str(fold), z)
                log("THIN", fold, tag, ev.ndcg(yv, z).mean())
        del x
    for label, arr in [("noctx", noctx), ("past", past)]:
        if arr:
            v = np.concatenate(arr)
            assert np.isfinite(v).all()
            np.save(str(file) + "_" + label, v)
            if day < 5:
                log(label, ev.ndcg(yv, v).mean())
    z = np.concatenate(pred)
    assert np.isfinite(z).all()
    np.save(file, z)
    if day < 5:
        log("RESULT", tag, day, nround, ev.ndcg(yv, z).mean())
    else:
        log("TEST", tag, len(z))


if __name__ == "__main__":
    day, method, weight, nround, seed, tag, *packs = sys.argv[1:]
    main(int(day), method, float(weight), int(nround), int(seed), tag, packs)
