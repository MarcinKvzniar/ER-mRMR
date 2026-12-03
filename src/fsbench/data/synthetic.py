import numpy as np


def linear(Z):
    return Z.sum(-1)


def nonlinear(Z):
    return np.tanh(Z).prod(-1)


def make_synthetic(
    n=200, n_inf=6, n_comb=12, order=2, n_noise=20, n_nuis=0, combine=linear, shift=1.0, seed=0
):
    "Informative features come first: X[:, :n_inf]"
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n) % 2)
    inf = rng.normal(size=(n, n_inf)) + shift * y[:, None]
    idx = rng.random((n_comb, n_inf)).argsort(1)[:, :order]
    comb = combine(inf[:, idx]) + 0.1 * rng.normal(size=(n, n_comb))
    noise = rng.normal(size=(n, n_noise))
    nuis = rng.normal(size=(n, 1)) + 0.3 * rng.normal(size=(n, n_nuis))

    return np.hstack([inf, comb, noise, nuis]), y


SETTINGS = {
    "base": {},
    **{f"comb={c}": {"n_comb": c} for c in (0, 6, 24)},
    **{f"order={o}": {"order": o} for o in (1, 3)},
    **{f"noise={m}": {"n_noise": m} for m in (0, 50, 100)},
    **{f"n={n}": {"n": n} for n in (100, 500, 1000)},
    "nuisance": {"n_nuis": 10},
    "nonlinear": {"combine": nonlinear},
}
