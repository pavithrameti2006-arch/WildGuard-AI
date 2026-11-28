"""Feature preparation for K-Means: derived columns, imputation, VectorAssembler, StandardScaler."""
from __future__ import annotations

from typing import Dict, List

from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.preprocessing import ENV_COLUMNS

BASE_FEATURES = ["log_observations", "species_richness", "shannon_index", "years_with_records"]
PROFILE_COLUMNS = ["observation_count", "species_richness", "shannon_index", "years_with_records"] + ENV_COLUMNS


def available_features(columns) -> List[str]:
    """Features that can be built from a grid table with the given columns."""
    feats = [c for c in BASE_FEATURES if c == "log_observations" and "observation_count" in columns
             or c in columns]
    return feats + [c for c in ENV_COLUMNS if c in columns]


def prepare_features(sdf: DataFrame, feature_cols: List[str]) -> Dict:
    """Return the scaled DataFrame plus bookkeeping.

    * log_observations = log(1 + observation_count) is derived on demand.
    * NaN is converted to null, then missing values are filled with the column mean.
      (Columns that are entirely missing are dropped from the feature set.)
    * VectorAssembler -> StandardScaler(withMean=True, withStd=True).
    """
    df = sdf
    if "log_observations" in feature_cols and "log_observations" not in df.columns:
        df = df.withColumn("log_observations", F.log1p(F.col("observation_count").cast("double")))
    for c in feature_cols:
        col = F.col(c).cast("double")
        df = df.withColumn(c, F.when(F.isnan(col), None).otherwise(col))

    stats = df.agg(*[F.avg(c).alias(f"m_{c}") for c in feature_cols],
                   *[F.sum(F.col(c).isNull().cast("int")).alias(f"n_{c}") for c in feature_cols]).first()
    used = [c for c in feature_cols if stats[f"m_{c}"] is not None]
    dropped = [c for c in feature_cols if c not in used]
    imputed = {c: int(stats[f"n_{c}"] or 0) for c in used if (stats[f"n_{c}"] or 0) > 0}
    if used:
        df = df.fillna({c: float(stats[f"m_{c}"]) for c in used})
    if not used:
        raise ValueError("No usable feature columns.")

    assembler = VectorAssembler(inputCols=used, outputCol="features_raw", handleInvalid="error")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
    assembled = assembler.transform(df)
    scaler_model = scaler.fit(assembled)
    return {"df": scaler_model.transform(assembled), "features": used, "dropped": dropped,
            "imputed": imputed, "scaler_model": scaler_model}
