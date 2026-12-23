import numpy as np
from sklearn.feature_selection import mutual_info_classif


def relevance(X, y, random_state=0):
    """MI of every feature with the class (nearest-neighbour estimator).
    Shared by all MI-based selectors."""
    return mutual_info_classif(X, y, random_state=random_state)


def spectrum(R):
    "Nonzero eigenvalues of a correlation (or Gram) matrix R, summing to 1"
    p = np.linalg.eigvalsh(R)
    p = p[p > 1e-10 * p.max()]

    return p / p.sum()


def erank(R):
    "Effective rank of a correlation (or Gram) matrix R"
    p = spectrum(R)

    return np.exp(-p @ np.log(p))


def greedy(r, k, row, score):
    """Forward selection from the most relevant feature.
    Score(r, T) combines relevance with the rows T = row(s) of the selected features."""
    C = list(range(len(r)))
    S, T = [C.pop(int(np.argmax(r)))], []
    while len(S) < min(k, len(r)):
        T.append(row(S[-1]))
        S.append(C.pop(int(np.argmax(score(r[C], np.array(T)[:, C])))))

    return np.array(S)
