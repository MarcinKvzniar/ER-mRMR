import numpy as np

from .uci import load_uci

SEMI = {f"{name}+{r}d": (name, r) for name in ("ionosphere", "steel", "spambase") for r in (0.5, 1)}


def add_copies(X, ratio, noise=0.1, seed=0):
    "Append noisy copies of round(ratio * d) randomly chosen columns. Originals come first"
    rng = np.random.default_rng(seed)
    C = X[:, rng.choice(X.shape[1], round(ratio * X.shape[1]), replace=False)]

    return np.hstack([X, C + noise * C.std(0) * rng.normal(size=C.shape)])


def load_semi(name, seed=0):
    "UCI dataset with added redundancy, e.g. load_semi('steel+0.5d')"
    base, ratio = SEMI[name]
    X, y = load_uci(base)

    return add_copies(X, ratio, seed=seed), y
