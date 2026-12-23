import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data import REAL, load
from .evaluate import CLASSIFIERS, evaluate, splits
from .feature_selection import ABLATIONS, LAMBDAS, SELECTORS
from .run import RESULTS, cached, run


def inner_cv(y, seed):
    "3x1 stratified CV for inner tuning, used on the training part of an outer split"
    return StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)


def inner_scores(dataset, split, lam):
    "Mean inner-CV bacc per classifier of one lambda on the training part of an outer split"

    def compute():
        X, y = load(dataset)
        tr = list(splits(y))[split][0]
        rows = evaluate(X[tr], y[tr], (SELECTORS | ABLATIONS)[LAMBDAS[lam]], cv=inner_cv)

        return {c: np.mean([r["bacc"] for r in rows if r["clf"] == c]) for c in CLASSIFIERS}

    return cached(RESULTS / "_tuning" / dataset / f"{split}_{lam}.pkl", compute)


def best_lambda(dataset, split, clf):
    "Lambda with the best inner score, ties go to the one closest to 0.5"
    return max(LAMBDAS, key=lambda v: (inner_scores(dataset, split, v)[clf], -abs(v - 0.5)))


def tuned_score(dataset, clf):
    "Outer score of ER-mRMR with lambda tuned on every outer training part"
    return np.mean(
        [
            np.mean(
                [
                    r["bacc"]
                    for r in run(dataset, LAMBDAS[lam])
                    if (r["split"], r["clf"]) == (i, clf)
                ]
            )
            for i in range(10)
            for lam in [best_lambda(dataset, i, clf)]
        ]
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        jobs = []
        for dataset in REAL:  # 16 datasets
            for split in range(10):  # x 10 outer splits (5x2 CV)
                for lam in LAMBDAS:  # x 11 lambdas 
                    jobs.append(pool.submit(inner_scores, dataset, split, lam))

        # 16 * 10 * 11 = 1760
        for job in jobs:
            job.result()
