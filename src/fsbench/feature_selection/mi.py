import numpy as np
from scipy.special import entr
from scipy.stats import rankdata

from .base import greedy, relevance

NB = 5


def binned(X):
    "Equal-frequency binning of every column into NB bins, equal values share a bin"
    return ((rankdata(X, axis=0) - 1) * NB // len(X)).astype(int)


def H(*V):
    "Joint entropy of integer arrays, one value per column of the broadcast (n x d) code"
    Z = 0

    for v in V:
        Z = Z * (v.max() + 1) + v.reshape(len(v), -1)

    m, d = Z.max() + 1, Z.shape[1]
    counts = np.bincount((Z + m * np.arange(d)).ravel(), minlength=m * d).reshape(d, m)

    return entr(counts / len(Z)).sum(1)


def cmi(a, b, z):
    "I(a; b | z) for every column of a"
    return H(a, z) + H(b, z) - H(a, b, z) - H(z)


def pair_mi(a, b, y):
    "I(a; b) for every column of a"
    return H(a) + H(b) - H(a, b)


def joint_mi(a, b, y):
    "I(a, b; y) for every column of a"
    return H(a, b) + H(y) - H(a, b, y)


def mi_greedy(X, y, k, term, score, random_state=0):
    "Greedy selection with MI relevance and an MI term with each selected feature"
    Xb = binned(X)

    return greedy(relevance(X, y, random_state), k, lambda s: term(Xb, Xb[:, s], y), score)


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


def relax_mrmr(X, y, k, random_state=0):
    "RelaxMRMR (Vinh et al. 2016, Eq. 29): mRMR plus class-conditional and three-way MI terms"
    Xb, r = binned(X), relevance(X, y, random_state)
    C = list(range(len(r)))
    S, red, inter = [C.pop(int(np.argmax(r)))], 0, 0

    while len(S) < min(k, len(r)):
        s = Xb[:, S[-1]]
        red += pair_mi(Xb, s, y) - cmi(Xb, s, y)
        inter += sum(cmi(Xb, s, Xb[:, i]) + cmi(Xb, Xb[:, i], s) for i in S[:-1])
        m = len(S)
        score = r - red / m - inter / max(m * (m - 1), 1)
        S.append(C.pop(int(np.argmax(score[C]))))

    return np.array(S)
