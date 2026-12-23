from functools import partial

from .er_mrmr import additive, er_mrmr, low_mi, uncorrelated, unexplained
from .kernel import hsic_lasso
from .linear import fcq, omp, rfe
from .mi import jmi, jmim, mi_rank, mifs, mrmr, relax_mrmr
from .reference import all_features, random
from .spectral import sfs1

SELECTORS = {
    f.__name__: f
    for f in (er_mrmr, mi_rank, mifs, mrmr, jmi, jmim, relax_mrmr, fcq, omp, rfe, sfs1, hsic_lasso)
}
SELECTORS |= {
    "er_mrmr_auto": partial(er_mrmr, lam="auto"),
    "random": random,
    "all_features": all_features,
}
LAMBDAS = {round(i / 10, 1): f"er_mrmr@{i / 10}" for i in range(11)}
LAMBDAS |= {0.0: "mi_rank", 0.5: "er_mrmr"}
ABLATIONS = {
    "er_mrmr_additive": partial(er_mrmr, rule=additive),
    **{
        f"er_mrmr_{g.__name__}": partial(er_mrmr, gain=g)
        for g in (low_mi, uncorrelated, unexplained)
    },
    **{s: partial(er_mrmr, lam=lam) for lam, s in LAMBDAS.items() if s not in SELECTORS},
}
