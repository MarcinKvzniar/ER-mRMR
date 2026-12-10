from functools import partial

from .er_mrmr import additive, er_mrmr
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
    "er_mrmr_additive": partial(er_mrmr, rule=additive),
    "random": random,
    "all_features": all_features,
}
