import numpy as np

from .feature_selection.base import erank


def coverage(X, S, n_inf=6):
    "Mean R^2 of the informative features X[:, :n_inf] regressed on the selected features"
    A = np.c_[np.ones(len(X)), X[:, S]]
    Y = X[:, :n_inf]
    resid = Y - A @ np.linalg.lstsq(A, Y)[0]

    return (1 - resid.var(0) / Y.var(0)).mean()


def stability(subsets, d):
    "Nogueira et al. (2018) stability of subsets of d features: 1 if identical, 0 if random"
    Z = np.array([np.isin(np.arange(d), S) for S in subsets])
    p, k = Z.mean(0), Z.sum(1).mean()

    return 1 - len(Z) / (len(Z) - 1) * (p * (1 - p)).mean() / (k / d * (1 - k / d))


def redundancy(X, S):
    "erank(S)/|S| and mean |correlation| of the selected features"
    R = np.corrcoef(X[:, S], rowvar=False)

    return erank(R) / len(S), np.abs(R[np.triu_indices(len(S), 1)]).mean()
