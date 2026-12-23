import numpy as np
import shap
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from .data import SETTINGS, load
from .evaluate import CLASSIFIERS, splits
from .run import run


def shap_share(dataset, selector, seed=0, k=10, n_max=300):
    "Top-k features of split 0 and their shares of mean |SHAP| in the random forest"
    X, y = load(dataset, seed)
    S = run(dataset, selector, seed)[0]["ranking"][:k]
    tr, te = next(splits(y))
    te = np.random.default_rng(0).permutation(te)[:n_max]
    prep = StandardScaler().fit(X[tr][:, S])
    rf = clone(CLASSIFIERS["rf"]).fit(prep.transform(X[tr][:, S]), y[tr])
    v = np.abs(shap.TreeExplainer(rf).shap_values(prep.transform(X[te][:, S]))).mean((0, 2))

    return S, v / v.sum()


def group_shares(dataset, selector, seed=0):
    "SHAP share of the informative, combination, noise and nuisance features of a synthetic setting"
    c = {"n_comb": 12, "n_noise": 20} | SETTINGS[dataset]
    S, v = shap_share(dataset, selector, seed)
    group = np.searchsorted(np.cumsum([6, c["n_comb"], c["n_noise"]]), S, side="right")

    return np.bincount(group, v, minlength=4)
