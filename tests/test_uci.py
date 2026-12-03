import numpy as np
import pytest

from fsbench.data.uci import load_uci

SHAPES = {
    "madelon": (2600, 500, 2),
    "musk": (476, 166, 2),
    "wdbc": (569, 30, 2),
    "sonar": (208, 60, 2),
    "optdigits": (5620, 64, 10),
    "semeion": (1593, 256, 10),
    "spectf": (267, 44, 2),
    "ionosphere": (351, 34, 2),
    "steel": (1941, 27, 7),
    "spambase": (4601, 57, 2),
}


@pytest.mark.parametrize("name", SHAPES)
def test_shapes_match_uci(name):
    "Test that the OpenML mirror matches the UCI description"
    X, y = load_uci(name)
    assert (*X.shape, len(np.unique(y))) == SHAPES[name]
    assert not np.isnan(X).any()
