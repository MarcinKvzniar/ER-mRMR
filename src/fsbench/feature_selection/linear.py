import numpy as np
from sklearn.feature_selection import RFE, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import scale

from .base import greedy


def fcq(X, y, k):
    "FCQ (Ding & Peng 2005, Zhao et al. 2019): F-statistic over the mean absolute correlation"
    R = np.abs(np.corrcoef(X, rowvar=False))

    return greedy(f_classif(X, y)[0], k, lambda s: R[s], lambda r, T: r / T.mean(0))


def omp(X, y, k):
    "Simultaneous OMP (Tropp et al. 2006) on the centred one-hot class matrix"
    X = scale(X)
    Y = (y[:, None] == np.unique(y)).astype(float)
    Y -= Y.mean(0)
    S, E = [], Y
    while len(S) < min(k, X.shape[1]):
        c = np.linalg.norm(X.T @ E, axis=1)
        c[S] = -np.inf
        S.append(int(np.argmax(c)))
        E = Y - X[:, S] @ np.linalg.lstsq(X[:, S], Y)[0]

    return np.array(S)


def rfe(X, y, k, step=1):
    """RFE (Guyon et al. 2002) with logistic regression.
    Eliminates down to one feature to get a full ranking."""
    rank = (
        RFE(LogisticRegression(max_iter=1000), n_features_to_select=1, step=step).fit(X, y).ranking_
    )

    return np.argsort(rank, kind="stable")[:k]
