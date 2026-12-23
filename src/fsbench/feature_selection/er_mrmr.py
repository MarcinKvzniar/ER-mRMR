import numpy as np

from .base import erank, relevance
from .mi import H, binned, pair_mi


def product(r, g, lam):
    "Eq. (3): r^(1-lam) * max(g, 0)^lam"
    return r ** (1 - lam) * np.clip(g, 0, None) ** lam


def additive(r, g, lam):
    "(1-lam) * r + lam * g, both min-max rescaled over the candidates"
    return (1 - lam) * minmax(r) + lam * minmax(g)


def minmax(v):
    return (v - v.min()) / max(v.max() - v.min(), 1e-12)


def erank_gain(X, R, S, C):
    "Eq. (2): effective rank added by each candidate"
    return np.array([erank(R[np.ix_(S + [j], S + [j])]) for j in C]) - erank(R[np.ix_(S, S)])


def unexplained(X, R, S, C):
    "1 - R^2 of each candidate regressed on the selected features"
    B = R[np.ix_(C, S)]

    return 1 - (B @ np.linalg.pinv(R[np.ix_(S, S)], rcond=1e-10, hermitian=True) * B).sum(1)


def uncorrelated(X, R, S, C):
    "1 - mean |correlation| with the selected features"
    return 1 - np.abs(R[np.ix_(C, S)]).mean(1)


def low_mi(X, R, S, C):
    "1 - mean pairwise MI with the selected features, each as a share of the smaller entropy"
    Xb = binned(X)
    h = np.maximum(H(Xb), 1e-12)

    return 1 - np.mean([pair_mi(Xb[:, C], Xb[:, s], None) / np.minimum(h[C], h[s]) for s in S], 0)


def er_mrmr(X, y, k, lam=0.5, rule=product, gain=erank_gain, random_state=0):
    """ER-mRMR: rule(MI / max MI, gain, lam), ties broken by MI.
    lam="auto" is clip(1 - erank(X)/d, 0.1, 0.9)."""
    r = relevance(X, y, random_state)
    r = r / max(r.max(), 1e-12)
    R = np.corrcoef(X, rowvar=False)

    if lam == "auto":
        lam = np.clip(1 - erank(R) / len(R), 0.1, 0.9)

    C = list(range(X.shape[1]))
    S = [C.pop(int(np.argmax(r)))]

    while len(S) < min(k, X.shape[1]):
        score = rule(r[C], gain(X, R, S, C), lam)
        S.append(C.pop(int(np.lexsort((r[C], score))[-1])))

    return np.array(S)
