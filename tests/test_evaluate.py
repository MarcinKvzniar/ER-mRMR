import numpy as np
from sklearn.linear_model import LogisticRegression

from fsbench.data import REAL, SYNTHETIC, load
from fsbench.evaluate import evaluate


def first_k(X, y, k):
    "Test: Select the first k features"
    return np.arange(min(k, X.shape[1]))


def test_registry_covers_all_datasets():
    "Test that 14 synthetic and 16 real/semi-synthetic names resolve"
    assert len(SYNTHETIC) == 14 and len(REAL) == 16
    assert load("base")[0].shape == (200, 38)
    assert load("steel+0.5d")[0].shape == (1941, 41)


def test_rows_and_original_indices():
    "Test one row per split, k and classifier, with rankings in original column indices"
    X, y = load("base")
    X = np.c_[np.ones(len(X)), X]
    rows = evaluate(X, y, first_k, K=10, ks=(5, 10, 15), classifiers={"lr": LogisticRegression()})
    assert len(rows) == 10 * 2
    assert all(0 <= r["bacc"] <= 1 for r in rows)
    np.testing.assert_array_equal(rows[0]["ranking"], np.arange(1, 11))
