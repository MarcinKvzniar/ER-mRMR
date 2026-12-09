from functools import partial

from .er_mrmr import er_mrmr
from .linear import fcq, omp, rfe
from .mi import jmi, jmim, mi_rank, mifs, mrmr
from .reference import all_features, random
from .spectral import sfs1

SELECTORS = {
    f.__name__: f
    for f in (er_mrmr, mi_rank, mifs, mrmr, jmi, jmim, fcq, omp, rfe, sfs1, random, all_features)
}
SELECTORS["er_mrmr_auto"] = partial(er_mrmr, lam="auto")
