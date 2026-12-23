import numpy as np

from .base import spectrum


def entropy(G):
    "SVD entropy over log(rank) (Alter et al.) of a data matrix given by its Gram matrix G"
    p = spectrum(G)

    return -p @ np.log(p) / np.log(len(p)) if len(p) > 1 else 0.0


def sfs1(X, y, k):
    "sFS1 of Banerjee & Pal (2014). X must be z-scored"
    d = X.shape[1]
    Gs = [X[m].T @ X[m] for m in [np.ones(len(y), bool), *(y == c for c in np.unique(y))]]

    def E(G, S):
        return entropy(G[np.ix_(S, S)])

    def mce(G):
        return np.array([E(G, np.delete(np.arange(d), i)) for i in range(d)]) - E(G, np.arange(d))

    m = [mce(G) for G in Gs]
    p1 = 5.0 * (m[0] > 0)
    C = list(range(d))
    S = [C.pop(int(np.argmax(p1 + np.max([m[0] - mj for mj in m[1:]], axis=0))))]
    while len(S) < min(k, d):
        score = [p1[j] + E(Gs[0], S + [j]) + max(E(G, S + [j]) for G in Gs[1:]) for j in C]
        S.append(C.pop(int(np.argmax(score))))

    return np.array(S)
