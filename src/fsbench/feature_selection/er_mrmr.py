import numpy as np

from .base import erank, relevance


def er_mrmr(X, y, k, lam=0.5, random_state=0):
    """ER-mRMR: (MI / max MI)^(1-lam) * max(gain, 0)^lam, ties broken by MI.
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
        score = r[C] ** (1 - lam) * np.clip(g, 0, None) ** lam
        S.append(C.pop(int(np.lexsort((r[C], score))[-1])))

    return np.array(S)
