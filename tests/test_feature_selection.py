import numpy as np
import pytest
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score

from fsbench.feature_selection import ABLATIONS, LAMBDAS, SELECTORS, er_mrmr, mi_rank, random
from fsbench.feature_selection.base import erank
from fsbench.feature_selection.er_mrmr import low_mi, uncorrelated, unexplained
from fsbench.feature_selection.mi import binned, cmi, joint_mi, pair_mi
from fsbench.feature_selection.spectral import entropy

A = 1 / np.sqrt(2)
R_COMB = np.array([[1, 0, A], [0, 1, A], [A, A, 1]])


def test_erank_extremes():
    "Test effective rank of extreme correlation matrices"
    assert erank(np.eye(4)) == pytest.approx(4)
    assert erank(np.ones((4, 4))) == pytest.approx(1)


def test_combination_is_pairwise_moderate():
    "Test effective rank of a combination of two pairwise moderate correlated variables"
    assert R_COMB[0, 2] == pytest.approx(0.71, abs=0.01)
    assert -0.5 * np.log(1 - A**2) == pytest.approx(0.35, abs=0.01)


def test_combination_is_fully_explained():
    "Test effective rank of a combination of two pairwise moderate correlated variables"
    rng = np.random.default_rng(0)
    x12 = rng.normal(size=(500, 2))
    x3 = x12.sum(axis=1) / np.sqrt(2)
    resid = x3 - x12 @ np.linalg.lstsq(x12, x3)[0]
    assert resid.var() / x3.var() == pytest.approx(0, abs=1e-12)


def test_combination_gain_is_negative():
    "Test effective rank of a combination of two pairwise moderate correlated variables"
    assert erank(R_COMB) - erank(R_COMB[:2, :2]) == pytest.approx(-0.11, abs=0.005)


def test_gain_at_most_one():
    "Test effective rank gain is at most one"
    rng = np.random.default_rng(0)
    for _ in range(3000):
        d = rng.integers(2, 8)
        Z = rng.normal(size=(rng.integers(d, 30), d)) @ rng.normal(size=(d, d))
        R = np.corrcoef(Z, rowvar=False)
        assert erank(R) - erank(R[:-1, :-1]) <= 1


def test_lambda_zero_is_mi_ranking():
    "Test that lambda=0 returns the same ranking as mutual information"
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = rng.normal(size=(200, 8)) + y[:, None] * np.linspace(0, 2, 8)
    np.testing.assert_array_equal(er_mrmr(X, y, 5, lam=0), mi_rank(X, y, 5))


def test_auto_lambda_is_lowest_for_independent_features():
    "Test that lam='auto' on uncorrelated data equals the lower clip lam=0.1"
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    X = rng.normal(size=(2000, 8)) + y[:, None] * np.linspace(0, 1, 8)
    np.testing.assert_array_equal(er_mrmr(X, y, 5, lam="auto"), er_mrmr(X, y, 5, lam=0.1))


def test_random_is_reproducible_and_differs_between_splits():
    "Test that random gives the same ranking for the same labels and another for other labels"
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(100, 30)), rng.integers(0, 2, 100)
    np.testing.assert_array_equal(random(X, y, 10), random(X, y, 10))
    assert not np.array_equal(random(X, y, 10), random(X, y[::-1], 10))


def test_ties_are_broken_by_mi():
    "Test that when every candidate has gain <= 0 the one with the highest MI is taken"
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    a, b = rng.normal(size=(2, 300)) + np.array([[2], [0.5]]) * y
    a, b = a - a.mean(), b - b.mean()
    b -= (a @ b) / (a @ a) * a
    X = np.c_[a, b, a - b, a + b, a + 2 * b, 2 * a - b]
    r = mutual_info_classif(X, y, random_state=0)
    assert er_mrmr(X, y, 3, lam=1)[2] == 2 + np.argmax(r[2:]) == 3


@pytest.mark.parametrize(
    "select", [*SELECTORS.values(), *ABLATIONS.values()], ids=[*SELECTORS, *ABLATIONS]
)
def test_k_larger_than_d_returns_all_features(select):
    "Test that k larger than d returns all features"
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(100, 5)), rng.integers(0, 2, 100)
    assert sorted(select(X, y, 8)) == list(range(5))


@pytest.mark.parametrize(
    "name",
    ["er_mrmr", "er_mrmr_auto", "mifs", "mrmr", "jmi", "jmim", "relax_mrmr", "omp", "hsic_lasso"],
)
def test_duplicate_is_not_second(name):
    "Test that a copy of the first feature loses to a weaker but new relevant feature"
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    a, b = rng.normal(size=(2, 300)) + np.array([[2], [1]]) * y
    X = np.c_[a, a + 0.01 * rng.normal(size=300), b, rng.normal(size=(300, 3))]
    assert SELECTORS[name](X, y, 2)[1] == 2


def test_binned_mi_matches_sklearn():
    "Test the vectorised plug-in MI terms against mutual_info_score on binned data"
    rng = np.random.default_rng(0)
    Xb, y = binned(rng.normal(size=(300, 4))), rng.integers(0, 3, 300)
    a, b, z = Xb[:, 0], Xb[:, 1], Xb[:, 2]
    assert pair_mi(Xb, b, y)[0] == pytest.approx(mutual_info_score(a, b))
    assert joint_mi(Xb, b, y)[0] == pytest.approx(mutual_info_score(a * 5 + b, y))
    assert cmi(Xb, b, z)[0] == pytest.approx(
        mutual_info_score(a, b * 5 + z) - mutual_info_score(a, z)
    )


def test_equal_values_share_a_bin():
    "Test that ties are never split, so a binary column stays binary and row order is irrelevant"
    x = np.random.default_rng(0).permutation(np.arange(100) < 10).astype(float)[:, None]
    assert mutual_info_score(x[:, 0], binned(x)[:, 0]) == pytest.approx(
        mutual_info_score(x[:, 0], x[:, 0])
    )
    np.testing.assert_array_equal(binned(x[::-1]), binned(x)[::-1])


def test_svd_entropy_is_normalised_by_rank():
    "Test that orthogonal directions give entropy 1 even with more columns than samples"
    Q = np.linalg.qr(np.random.default_rng(0).normal(size=(10, 4)))[0].T
    assert entropy(Q.T @ Q) == pytest.approx(1)


def test_low_mi_of_a_duplicate_is_zero():
    "Test that an exact copy has no novelty, whether continuous or rare binary"
    x = np.random.default_rng(0).normal(size=1000)
    X = np.c_[x, x, x > 2, x > 2].astype(float)
    np.testing.assert_allclose(low_mi(X, None, [0], [1]), 0, atol=1e-12)
    np.testing.assert_allclose(low_mi(X, None, [2], [3]), 0, atol=1e-12)


def test_set_level_gains_see_the_combination_and_pairwise_ones_do_not():
    "Test the ablation gains on x3 = (x1 + x2) / sqrt(2) with x1 and x2 selected"
    x12 = np.random.default_rng(0).normal(size=(5000, 2))
    X = np.c_[x12, x12.sum(1) * A]
    assert unexplained(X, R_COMB, [0, 1], [2])[0] == pytest.approx(0)
    assert uncorrelated(X, R_COMB, [0, 1], [2])[0] == pytest.approx(1 - A)
    assert low_mi(X, R_COMB, [0, 1], [2])[0] > 0.7


def test_lambda_grid_names_resolve():
    "Test that the lambda sweep has 11 values, all runnable"
    assert len(LAMBDAS) == 11 and set(LAMBDAS.values()) <= set(SELECTORS | ABLATIONS)
