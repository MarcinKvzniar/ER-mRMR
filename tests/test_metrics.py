import numpy as np
import pytest

from fsbench.data.synthetic import make_synthetic
from fsbench.metrics import coverage, redundancy


def test_coverage_is_one_for_informative_and_low_for_noise():
    "Test whether the coverage is one for informative features and low for noise"
    X, _ = make_synthetic(n=1000)
    assert coverage(X, range(6)) == pytest.approx(1)
    assert coverage(X, range(18, 24)) < 0.1


def test_redundancy_of_independent_features():
    "Test whether the redundancy of independent features is low"
    X = np.random.default_rng(0).normal(size=(5000, 4))
    ratio, corr = redundancy(X, range(4))
    assert ratio == pytest.approx(1, abs=0.01)
    assert corr < 0.05
