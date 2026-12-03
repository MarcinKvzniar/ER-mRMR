from .semi import SEMI, load_semi
from .synthetic import SETTINGS, make_synthetic
from .uci import OPENML, load_uci

SYNTHETIC = list(SETTINGS)
REAL = [*OPENML, *SEMI]


def load(name, seed=0):
    "Any dataset by name. Seed only changes synthetic data"
    if name in SETTINGS:
        return make_synthetic(**SETTINGS[name], seed=seed)
    if name in SEMI:
        return load_semi(name)

    return load_uci(name)
