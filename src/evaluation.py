"""Model-selection helpers: elbow detection, best-k by silhouette, scikit-learn cross-check."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def find_elbow(ks: Sequence[int], wcss: Sequence[float]) -> Optional[int]:
    """Elbow = point furthest from the straight line joining the first and last points
    of the (normalised) WCSS curve. Returns None if fewer than 3 points."""
    ks, wcss = np.asarray(ks, float), np.asarray(wcss, float)
    if len(ks) < 3 or np.ptp(wcss) == 0:
        return None
    x = (ks - ks.min()) / np.ptp(ks)
    y = (wcss - wcss.min()) / np.ptp(wcss)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    line = p2 - p1
    dist = np.abs(line[0] * (y - p1[1]) - line[1] * (x - p1[0])) / np.linalg.norm(line)
    return int(ks[int(np.argmax(dist))])


def best_k_by_silhouette(sweep: pd.DataFrame) -> Optional[int]:
    s = sweep.dropna(subset=["silhouette"])
    return None if s.empty else int(s.loc[s["silhouette"].idxmax(), "k"])


def interpret_silhouette(score: Optional[float]) -> str:
    if score is None or np.isnan(score):
        return "not available"
    if score > 0.70: return "strong structure"
    if score > 0.50: return "reasonable structure"
    if score > 0.25: return "weak structure"
    return "little or no structure"


def standardize_numpy(X: np.ndarray) -> np.ndarray:
    """Z-scores with the sample standard deviation (ddof=1), as Spark's StandardScaler."""
    mu, sd = X.mean(axis=0), X.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def sklearn_crosscheck(assignments: pd.DataFrame, features: List[str],
                       label_col: str = "cluster") -> Dict:
    """Independent check of Spark's clustering using scikit-learn metrics.

    Note: MLlib's silhouette uses squared Euclidean distance, scikit-learn's uses
    Euclidean distance, so the two silhouette values are close but not identical.
    """
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    labels = assignments[label_col].to_numpy()
    if len(np.unique(labels)) < 2:
        return {"available": False, "reason": "need at least 2 clusters"}
    X = standardize_numpy(assignments[features].to_numpy(dtype=float))
    return {"available": True,
            "silhouette_euclidean": float(silhouette_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels))}
