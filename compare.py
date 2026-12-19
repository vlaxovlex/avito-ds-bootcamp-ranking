import numpy as np


def blend(g, p, method="raw", weights=None):
    def norm(x):
        if method == "raw":
            return x
        delta = x - g.mean(x)
        if method == "z":
            return delta / np.sqrt(1.0e-7 + g.mean(delta**2))
        if method == "rank":
            return g.stats(x) + delta * 1e-6
        if method == "prob":
            mass = np.exp(x - g.max(x))
            return mass / g.sum(mass)
        raise ValueError(f"Unsupported aggregation {method}")

    return np.average([norm(x) for x in p], axis=0, weights=weights)


def get(names, d, ext=""):
    return [np.load(f"preds/{name}_{d}{ext}.npy") for name in names]
