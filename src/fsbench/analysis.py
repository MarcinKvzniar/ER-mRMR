import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

from .data import SETTINGS
from .evaluate import CLASSIFIERS
from .feature_selection import SELECTORS
from .run import SEEDS, run

COMPARED = list(SELECTORS)


def score(dataset, selector, metric="bacc", clf=None, k=None):
    "Mean of a metric over seeds, splits and k (or one k), for one classifier or all"
    rows = [r for s in (SEEDS if dataset in SETTINGS else [0]) for r in run(dataset, selector, s)]

    return np.mean([r[metric] for r in rows if clf in (None, r["clf"]) and k in (None, r["k"])])


def table(datasets, selectors=COMPARED, **kw):
    "Scores, datasets x selectors"
    return np.array([[score(d, s, **kw) for s in selectors] for d in datasets])


def friedman(T, alpha=0.05):
    "Friedman p-value, mean ranks (1 = best) and Nemenyi critical difference of a score table"
    N, m = T.shape
    q = studentized_range.ppf(1 - alpha, m, np.inf) / np.sqrt(2)

    return (
        friedmanchisquare(*T.T).pvalue,
        rankdata(-T, axis=1).mean(0),
        q * np.sqrt(m * (m + 1) / (6 * N)),
    )


def compare(datasets, a="er_mrmr", b="mrmr", **kw):
    "Wilcoxon p-value, wins, losses and median difference of selector a over b"
    d = np.round(np.subtract(*table(datasets, [a, b], **kw).T), 12)

    return wilcoxon(d).pvalue, (d > 0).sum(), (d < 0).sum(), np.median(d)


def by_classifier(f, *args, **kw):
    "Run a function for every classifier and return a dict of results"
    return {clf: f(*args, clf=clf, **kw) for clf in CLASSIFIERS}
