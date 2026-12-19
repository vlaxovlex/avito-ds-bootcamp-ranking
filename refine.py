"""v5 corrections. train/validation sets are separated by day. Context never crosses days"""

from pathlib import Path
import sys
import json
import numpy as np
from common import Groups, load
from reaction import examples
from transfer import transfer


def mixed(g, p):
    lo = g.mean((p < 0.12) & (p > 0.025)) > 0.05
    hi = g.mean((p > 0.21) & (p < 0.34)) > 0.05
    return -0.50 * (p > 0.18) * lo * hi


def setting(mode):
    if mode == "thin3":
        return 3, 42
    if mode == "thin2":
        return 2, 43
    if mode.startswith("r"):
        return (2 if mode == "r703" else 3), int(mode[1:])
    return 1, 0


def materialize(b, mode):
    g = Groups(b["group"])
    n, seed = setting(mode)
    fold = (np.random.default_rng(seed).permutation(len(g.st)) % n)[g.g]
    data = []
    row = []
    for k in range(n):
        ix = np.flatnonzero(fold == k)
        i, X, width = examples(b[ix])
        row.append(ix[i])
        data.append(X)
    return np.concatenate(row), np.vstack(data), width


def train(day, folder):
    import lightgbm as lgb

    a = np.memmap(
        "rows.dat", dtype=np.dtype([tuple(v) for v in json.load(open("schema.json"))]), mode="r"
    )
    tabs = []
    labels = []
    for k in range(min(day, 5)):
        b = a[a["day"] == k]
        mode = "thin3" if k < 3 else "thin2"
        i, X, width = materialize(b[[f for f in b.dtype.names if f != "y"]], mode)
        labels.append(b["y"][i] > 0)
        tabs.append(X)
    X = np.vstack(tabs)
    y = np.concatenate(labels)
    folder.mkdir(exist_ok=True, parents=True)
    for name, x in [("prior", X[:, :width]), ("observed", X)]:
        ds = lgb.Dataset(x, label=y, weight=1 + 2 * X[:, 0])
        model = lgb.train(
            dict(
                objective="binary",
                verbose=-1,
                learning_rate=0.06,
                num_leaves=18,
                min_data_in_leaf=75,
                lambda_l2=5,
                num_threads=5,
                feature_fraction=0.8,
                seed=777,
            ),
            ds,
            170,
        )
        model.save_model(str(folder / ("reaction_" + name + ".txt")))


def likelihood(b, mode, models):
    i, X, width = materialize(b, mode)
    before, after = models
    v = after.predict(X, raw_score=True, num_threads=5) - before.predict(
        X[:, :width], raw_score=True, num_threads=5
    )
    change = np.zeros(len(b))
    change[i] = v
    return change[b["use"] > 0]


def inactive(mode, day):
    k, seed = setting(mode)
    with np.load(
        f"jump{k}.npz" if mode.startswith("thin") else (f"rep{seed}.npz" if k > 1 else "jumps.npz")
    ) as packed:
        penalty = -0.5 * ((packed["jp_sec"] > 90) & (packed["jp_err"] < 0.008))
    if k == 1:
        d = np.load("meta.npz")["day"]
        penalty = penalty[d >= 8 if day == 8 else d == day]
    return penalty


def generate(day, variants, folder, fit=False):
    import lightgbm as lgb

    if fit:
        train(day, folder)
    models = [
        lgb.Booster(model_file=str(folder / ("reaction_" + s + ".txt")))
        for s in ("prior", "observed")
    ]
    a = load()
    b = a[a["day"] >= 8 if day == 8 else a["day"] == day]
    del a
    use = b["use"] > 0
    e = b[use]
    g = Groups(e["group"])
    local = mixed(g, e["p"]) + np.load(f"lp{day}.npy")
    np.save(f"local5_{day}", local)
    for mode in variants:
        n, seed = setting(mode)
        aff = np.zeros(len(e))
        ll = np.zeros(len(e))
        for d in np.unique(b["day"]):
            block = b[b["day"] == d]
            targets = e["day"] == d
            ll[targets] = likelihood(block, mode, models)
            aff[targets] = transfer(block, n, seed)
        np.savez(f"new_{mode}.npz", negative=inactive(mode, day), affinity=aff, reaction=0.4 * ll)
        print(day, mode, np.count_nonzero(ll), np.count_nonzero(aff), flush=True)


def delta(mode, day):
    local = np.load(f"local5_{day}.npy")
    if mode in ("noctx", "online", "past"):
        return local
    with np.load(f"new_{mode}.npz") as f:
        return local + f["negative"] + f["affinity"] + f["reaction"]


def variants(day):
    if day == 8:
        return ["test"]
    if day == 3:
        return ["r613", "r614", "r615"]
    return [
        "thin3",
        "r701",
        "r702",
        "r704",
        "thin2",
        "r703",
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
        "full",
    ]


if __name__ == "__main__":
    day = int(sys.argv[1])
    folder = Path("models" if day == 8 else f"validation_models/d{day}")
    generate(day, variants(day), folder, day != 8 or "--train" in sys.argv)
