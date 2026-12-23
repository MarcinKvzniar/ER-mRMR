import time

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFIERS = {
    "lr": LogisticRegression(max_iter=1000),
    "knn": KNeighborsClassifier(5),
    "rf": RandomForestClassifier(100, random_state=0),
}
KS = (5, 10, 15, 20)


def splits(y, seed=0):
    "5x2 stratified CV"
    return RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=seed).split(
        np.zeros(len(y)), y
    )


def evaluate(X, y, select, K=20, ks=KS, classifiers=CLASSIFIERS, seed=0, cv=splits):
    """One row per (split, k, classifier). ks=None evaluates the whole ranking.
    Preprocessing and selection are fitted on the training part only."""
    rows = []
    
    for split, (tr, te) in enumerate(cv(y, seed)):
        prep = make_pipeline(VarianceThreshold(), StandardScaler()).fit(X[tr])
        Xtr, Xte = prep.transform(X[tr]), prep.transform(X[te])
        t = time.perf_counter()
        S = select(Xtr, y[tr], K)
        t = time.perf_counter() - t
        ranking = prep[0].get_support(indices=True)[S]

        for k in [len(S)] if ks is None else [k for k in ks if k <= len(S)]:
            for name, clf in classifiers.items():
                pred = clone(clf).fit(Xtr[:, S[:k]], y[tr]).predict(Xte[:, S[:k]])
                rows.append(
                    {
                        "split": split,
                        "k": k,
                        "clf": name,
                        "time": t,
                        "ranking": ranking,
                        "bacc": balanced_accuracy_score(y[te], pred),
                        "f1": f1_score(y[te], pred, average="macro"),
                    }
                )

    return rows
