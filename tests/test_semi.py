import numpy as np
import pytest

from fsbench.data.semi import SEMI, add_copies, load_semi
from fsbench.data.uci import load_uci


def test_add_copies_keeps_originals_and_correlates():
    "Test that copies are appended after the originals and stay close to them"
    X = np.random.default_rng(0).normal(size=(500, 10))
    Z = add_copies(X, 1)
    assert Z.shape == (500, 20)
    np.testing.assert_array_equal(Z[:, :10], X)
    R = np.corrcoef(Z, rowvar=False)[10:, :10]
    assert np.all(R.max(1) > 0.99)


@pytest.mark.parametrize("name", SEMI)
def test_semi_shapes(name):
    "Test that 0.5d or d copies are added to the base dataset"
    base, ratio = SEMI[name]
    X0, y0 = load_uci(base)
    X, y = load_semi(name)
    assert X.shape == (len(X0), X0.shape[1] + round(ratio * X0.shape[1]))
    np.testing.assert_array_equal(y, y0)
