import numpy as np
from sklearn.metrics import mutual_info_score

from .base import greedy, relevance

NB = 5


def binned(X):
    "Equal-frequency binning of every column into NB bins"
    return X.argsort(0).argsort(0) * NB // len(X)


def pair_mi(a, b, y):
    "I(x_a; x_b)"
    return mutual_info_score(a, b)


def joint_mi(a, b, y):
    "I(x_a, x_b; y)"
    return mutual_info_score(a * NB + b, y)


def mi_greedy(X, y, k, term, score, random_state=0):
    "Greedy selection with MI relevance and an MI term with each selected feature"
    Xb = binned(X)

    return greedy(
        relevance(X, y, random_state), k, lambda s: [term(f, Xb[:, s], y) for f in Xb.T], score
    )


def mi_rank(X, y, k, random_state=0):
    "Ranking by MI with the class"
    return np.argsort(-relevance(X, y, random_state))[:k]


def mifs(X, y, k, beta=0.5, random_state=0):
    "MIFS (Battiti 1994): relevance minus beta times the summed pairwise MI"
    return mi_greedy(X, y, k, pair_mi, lambda r, T: r - beta * T.sum(0), random_state)


def mrmr(X, y, k, random_state=0):
    "mRMR (Peng et al. 2005, MID): relevance minus the mean pairwise MI"
    return mi_greedy(X, y, k, pair_mi, lambda r, T: r - T.mean(0), random_state)


def jmi(X, y, k, random_state=0):
    "JMI (Yang & Moody 1999, as in Brown et al. 2012): summed joint MI with the class"
    return mi_greedy(X, y, k, joint_mi, lambda r, T: T.sum(0), random_state)


def jmim(X, y, k, random_state=0):
    "JMIM (Bennasar et al. 2015): smallest joint MI with the class"
    return mi_greedy(X, y, k, joint_mi, lambda r, T: T.min(0), random_state)
