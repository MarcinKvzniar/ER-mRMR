import numpy as np

from .feature_selection.base import erank


def coverage(X, S, n_inf=6):
    "Mean R^2 of the informative features X[:, :n_inf] regressed on the selected features"
    A = np.c_[np.ones(len(X)), X[:, S]]
    Y = X[:, :n_inf]
    resid = Y - A @ np.linalg.lstsq(A, Y)[0]

    return (1 - resid.var(0) / Y.var(0)).mean()


def redundancy(X, S):
    "erank(S)/|S| and mean |correlation| of the selected features"
    R = np.corrcoef(X[:, S], rowvar=False)

    return erank(R) / len(S), np.abs(R[np.triu_indices(len(S), 1)]).mean()
