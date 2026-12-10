import numpy as np

from .base import erank, relevance


def product(r, g, lam):
    "Eq. (3): r^(1-lam) * max(g, 0)^lam"
    return r ** (1 - lam) * np.clip(g, 0, None) ** lam


def additive(r, g, lam):
    "(1-lam) * r + lam * g, both min-max rescaled over the candidates"
    return (1 - lam) * minmax(r) + lam * minmax(g)


def minmax(v):
    return (v - v.min()) / max(v.max() - v.min(), 1e-12)


def er_mrmr(X, y, k, lam=0.5, rule=product, random_state=0):
    """ER-mRMR: rule(MI / max MI, erank gain, lam), ties broken by MI.
    lam="auto" is clip(1 - erank(X)/d, 0.1, 0.9)."""
    r = relevance(X, y, random_state)
    r = r / max(r.max(), 1e-12)
    R = np.corrcoef(X, rowvar=False)

    if lam == "auto":
        lam = np.clip(1 - erank(R) / len(R), 0.1, 0.9)

    C = list(range(X.shape[1]))
    S = [C.pop(int(np.argmax(r)))]

    while len(S) < min(k, X.shape[1]):
        g = np.array([erank(R[np.ix_(S + [j], S + [j])]) for j in C]) - erank(R[np.ix_(S, S)])
        S.append(C.pop(int(np.lexsort((r[C], rule(r[C], g, lam)))[-1])))

    return np.array(S)
