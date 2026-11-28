"""K-Means clustering of grid cells with Spark MLlib."""
from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

import pandas as pd
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from config import settings
from src import evaluation
from src.feature_engineering import PROFILE_COLUMNS, prepare_features
from src.spark_processor import get_spark


def train_kmeans(df: DataFrame, k: int, seed: int = settings.RANDOM_SEED, max_iter: int = 50,
                 init_mode: str = "k-means||", tol: float = 1e-4):
    km = KMeans(k=int(k), seed=int(seed), maxIter=int(max_iter), initMode=init_mode, tol=tol,
                featuresCol="features", predictionCol="cluster")
    model = km.fit(df)
    return model, model.transform(df)


def silhouette(pred: DataFrame) -> Optional[float]:
    """Silhouette (squared Euclidean) via ClusteringEvaluator; None if undefined."""
    try:
        return float(ClusteringEvaluator(featuresCol="features", predictionCol="cluster",
                                         metricName="silhouette",
                                         distanceMeasure="squaredEuclidean").evaluate(pred))
    except Exception:
        return None


def sweep_k(df: DataFrame, k_min: int, k_max: int, seed: int = settings.RANDOM_SEED,
            max_iter: int = 50, init_mode: str = "k-means||") -> pd.DataFrame:
    """Train one model per k; record WCSS (training cost) and silhouette."""
    rows = []
    for k in range(int(k_min), int(k_max) + 1):
        model, pred = train_kmeans(df, k, seed, max_iter, init_mode)
        rows.append({"k": k, "wcss": float(model.summary.trainingCost), "silhouette": silhouette(pred)})
    return pd.DataFrame(rows)


def cluster_summary(pred: DataFrame, columns: List[str]) -> pd.DataFrame:
    cols = [c for c in columns if c in pred.columns]
    aggs = [F.count(F.lit(1)).alias("n_cells")] + [F.avg(c).alias(f"mean_{c}") for c in cols]
    if "observation_count" in pred.columns:
        aggs.append(F.sum("observation_count").alias("total_observations"))
    return pred.groupBy("cluster").agg(*aggs).orderBy("cluster").toPandas()


def run_clustering(grid: pd.DataFrame, k: int, feature_cols: List[str],
                   seed: int = settings.RANDOM_SEED, max_iter: int = 50,
                   init_mode: str = "k-means||", sweep: bool = True, k_min: int = 2,
                   k_max: int = 10, spark=None, save: bool = True) -> Dict:
    """Prepare features, (optionally) sweep k, train the final model, evaluate, and save."""
    t0 = time.time()
    spark = spark or get_spark()
    n = len(grid)
    if n < 3:
        raise ValueError("Need at least 3 grid cells to cluster.")
    k = int(k)
    if k >= n:
        raise ValueError(f"k={k} must be smaller than the number of cells ({n}).")

    sdf = spark.createDataFrame(grid).cache()
    prep = prepare_features(sdf, feature_cols)
    data = prep["df"].cache()
    used = prep["features"]

    sweep_df = pd.DataFrame(columns=["k", "wcss", "silhouette"])
    if sweep:
        sweep_df = sweep_k(data, max(2, k_min), min(int(k_max), n - 1), seed, max_iter, init_mode)

    model, pred = train_kmeans(data, k, seed, max_iter, init_mode)
    pred = pred.cache()
    sil = silhouette(pred)
    assignments = pred.drop("features_raw", "features").toPandas()
    summary = cluster_summary(pred, PROFILE_COLUMNS)
    centroids = pd.DataFrame(model.clusterCenters(), columns=used)
    centroids.insert(0, "cluster", range(len(centroids)))

    check = evaluation.sklearn_crosscheck(assignments, used)
    meta = {
        "k": k, "features": used, "features_dropped": prep["dropped"],
        "missing_values_filled_with_mean": prep["imputed"], "seed": int(seed),
        "max_iter": int(max_iter), "init_mode": init_mode, "n_cells": int(n),
        "iterations_run": int(model.summary.numIter), "wcss": float(model.summary.trainingCost),
        "silhouette_mllib": sil, "silhouette_interpretation": evaluation.interpret_silhouette(sil),
        "cluster_sizes": {int(r["cluster"]): int(r["n_cells"]) for _, r in summary.iterrows()},
        "elbow_k": evaluation.find_elbow(sweep_df["k"], sweep_df["wcss"]) if len(sweep_df) else None,
        "best_silhouette_k": evaluation.best_k_by_silhouette(sweep_df) if len(sweep_df) else None,
        "sklearn_crosscheck": check, "spark_version": spark.version,
        "elapsed_seconds": round(time.time() - t0, 2),
        "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "warnings": [],
    }
    if save:
        F_ = settings.FILES
        assignments.to_csv(F_["km_assign"], index=False)
        summary.to_csv(F_["km_summary"], index=False)
        centroids.to_csv(F_["km_centroids"], index=False)
        if len(sweep_df):
            sweep_df.to_csv(F_["km_sweep"], index=False)
        try:
            model.write().overwrite().save(F_["kmeans_model"].resolve().as_posix())
            prep["scaler_model"].write().overwrite().save(F_["scaler_model"].resolve().as_posix())
        except Exception as exc:
            meta["warnings"].append("Spark model files not saved (on Windows this needs winutils.exe): "
                                    + str(exc).splitlines()[0][:150])
        F_["km_meta"].write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    data.unpersist()
    sdf.unpersist()
    pred.unpersist()
    return {"assignments": assignments, "summary": summary, "centroids": centroids,
            "sweep": sweep_df, "meta": meta}
