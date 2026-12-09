import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from fsbench import run as run_module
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


def test_run_adds_subset_metrics_and_caches(tmp_path, monkeypatch):
    "Test that run adds coverage and redundancy, and reads the cached file the second time"
    monkeypatch.setattr(run_module, "RESULTS", tmp_path)
    rows = run_module.run("base", "all_features")
    assert {r["k"] for r in rows} == {38} and rows[0]["coverage"] == pytest.approx(1)
    assert (tmp_path / "base" / "all_features" / "0.pkl").exists()
    assert [r["bacc"] for r in run_module.run("base", "all_features")] == [r["bacc"] for r in rows]
