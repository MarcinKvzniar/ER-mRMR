from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder

DATA = Path(__file__).parents[3] / "data"

OPENML = {
    "madelon": 1485,
    "musk": 40665,
    "wdbc": 1510,
    "sonar": 40,
    "optdigits": 28,
    "semeion": 1501,
    "spectf": 1600,
    "ionosphere": 59,
    "steel": 40982,
    "spambase": 44,
}

DROP = {"musk": ["molecule_name", "conformation_name"]}


def load_uci(name):
    "UCI dataset from its OpenML mirror, cached in data/: X (float) and integer labels"
    d = fetch_openml(data_id=OPENML[name], as_frame=False, parser="liac-arff", data_home=DATA)
    keep = ~np.isin(d.feature_names, DROP.get(name, []))

    return d.data[:, keep].astype(float), LabelEncoder().fit_transform(d.target)
