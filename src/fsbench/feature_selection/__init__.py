from .er_mrmr import er_mrmr
from .linear import fcq, omp, rfe
from .mi import jmi, jmim, mi_rank, mifs, mrmr
from .spectral import sfs1

SELECTORS = {f.__name__: f for f in (er_mrmr, mi_rank, mifs, mrmr, jmi, jmim, fcq, omp, rfe, sfs1)}
