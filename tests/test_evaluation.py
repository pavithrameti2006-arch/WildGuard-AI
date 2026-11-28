import numpy as np
import pandas as pd
from src import evaluation as ev


def test_find_elbow_on_classic_curve():
    ks = list(range(2, 11))
    wcss = [1000, 500, 250, 230, 220, 212, 205, 200, 196]
    assert ev.find_elbow(ks, wcss) == 4


def test_find_elbow_too_few_points():
    assert ev.find_elbow([2, 3], [10, 5]) is None


def test_best_k_by_silhouette_ignores_nan():
    s = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.4, np.nan, 0.6]})
    assert ev.best_k_by_silhouette(s) == 4


def test_standardize_matches_sample_std():
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    Z = ev.standardize_numpy(X)
    assert np.allclose(Z[:, 0], [-1, 0, 1]) and np.allclose(Z[:, 1], 0)


def test_sklearn_crosscheck_separated_blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, (30, 2)); b = rng.normal(5, 0.1, (30, 2))
    df = pd.DataFrame(np.vstack([a, b]), columns=["x", "y"]); df["cluster"] = [0] * 30 + [1] * 30
    r = ev.sklearn_crosscheck(df, ["x", "y"])
    assert r["available"] and r["silhouette_euclidean"] > 0.9


def test_crosscheck_single_cluster_unavailable():
    df = pd.DataFrame({"x": [1, 2], "cluster": [0, 0]})
    assert not ev.sklearn_crosscheck(df, ["x"])["available"]
