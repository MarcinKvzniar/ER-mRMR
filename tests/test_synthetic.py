import numpy as np
import pytest

from fsbench.data.synthetic import SETTINGS, make_synthetic


def test_fourteen_settings():
    "Test whether all settings are present"
    assert len(SETTINGS) == 14


@pytest.mark.parametrize("name", SETTINGS)
def test_shapes(name):
    "Test whether the shapes of the synthetic datasets are correct"
    kw = {"n": 200, "n_comb": 12, "n_noise": 20, "n_nuis": 0} | SETTINGS[name]
    X, y = make_synthetic(**SETTINGS[name])
    assert X.shape == (kw["n"], 6 + kw["n_comb"] + kw["n_noise"] + kw["n_nuis"])
    assert np.bincount(y).tolist() == [kw["n"] // 2] * 2


def test_reproducible():
    "Test whether the synthetic datasets are reproducible"
    np.testing.assert_array_equal(make_synthetic(seed=1)[0], make_synthetic(seed=1)[0])


def test_combinations_are_explained_by_informative():
    "Test whether the combinations are explained by the informative features"
    X, _ = make_synthetic(n=1000)
    A = np.c_[np.ones(1000), X[:, :6]]
    comb = X[:, 6:18]
    resid = comb - A @ np.linalg.lstsq(A, comb)[0]
    assert (1 - resid.var(0) / comb.var(0)).min() > 0.99


def test_nuisance_is_correlated_but_irrelevant():
    "Test whether the nuisance features are correlated but irrelevant"
    X, y = make_synthetic(n=1000, n_noise=0, n_nuis=10)
    nuis = X[:, -10:]
    R = np.corrcoef(nuis, rowvar=False)
    assert R[np.triu_indices(10, 1)].min() > 0.8
    assert np.abs([np.corrcoef(f, y)[0, 1] for f in nuis.T]).max() < 0.1
