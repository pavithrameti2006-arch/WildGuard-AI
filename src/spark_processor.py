"""PySpark pipeline: read -> standardise -> clean -> grid aggregation -> save (CSV + Parquet)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import settings
from src import preprocessing as pp
from src.data_loader import prepare_for_spark


def get_spark(app_name: str = "WildGuardAI", master: Optional[str] = None) -> SparkSession:
    """Create (or reuse) a local Spark session."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName(app_name)
        .master(master or settings.SPARK_MASTER)
        .config("spark.sql.shuffle.partitions", str(settings.SPARK_SHUFFLE_PARTITIONS))
        .config("spark.driver.memory", "2g")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# --------------------------------------------------------------------------- reading
def read_raw(spark: SparkSession, path) -> DataFrame:
    """Read a delimited text file as strings (nothing is cast or altered yet)."""
    path = Path(path).resolve()
    sep = pp.detect_separator(path)
    reader = (spark.read.option("header", True).option("sep", sep)
              .option("inferSchema", False).option("mode", "PERMISSIVE"))
    if sep == "\t":
        reader = reader.option("quote", "")
    return reader.csv(path.as_posix())


def standardize(df: DataFrame) -> DataFrame:
    """Rename recognised columns to canonical names, drop the rest, cast types."""
    mapping = pp.build_rename_map(df.columns)
    out = df.select([F.col(f"`{orig}`").alias(new) for orig, new in mapping.items()])
    for c in pp.NUMERIC_DOUBLE:
        if c in out.columns:
            out = out.withColumn(c, F.col(c).cast("double"))
    for c in pp.NUMERIC_INT:
        if c in out.columns:
            out = out.withColumn(c, F.col(c).cast("double").cast("int"))
    return out


def valid_coordinate_expr(lat: str = "lat", lon: str = "lon"):
    return (F.col(lat).between(-90, 90) & F.col(lon).between(-180, 180)
            & ~((F.col(lat) == 0) & (F.col(lon) == 0)))


# --------------------------------------------------------------------------- cleaning
def clean_records(df: DataFrame, min_year: Optional[int] = None,
                  max_uncertainty_m: Optional[float] = None):
    """Clean standardised records. Returns (clean_df, step_counts, null_counts)."""
    steps: List[Dict] = []

    def record(name: str, d: DataFrame):
        steps.append({"step": name, "rows": int(d.count())})

    df = df.cache()
    record("Raw records loaded", df)
    null_row = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first()
    null_counts = {c: int(null_row[c] or 0) for c in df.columns}

    df = df.withColumn("species", F.when(F.trim(F.col("species")) == "", None).otherwise(F.trim(F.col("species"))))
    df = df.dropna(subset=["species", "lat", "lon"])
    record("Removed missing species / coordinates", df)

    df = df.filter(valid_coordinate_expr())
    record("Removed invalid coordinates (out of range, NaN, 0/0)", df)

    if min_year is not None and "year" in df.columns:
        df = df.filter(F.col("year") >= int(min_year))
        record(f"Kept records from year {int(min_year)} onwards", df)
    if max_uncertainty_m is not None and "uncertainty_m" in df.columns:
        df = df.filter(F.col("uncertainty_m").isNull() | (F.col("uncertainty_m") <= float(max_uncertainty_m)))
        record(f"Removed coordinate uncertainty > {max_uncertainty_m:g} m", df)

    key = [c for c in ("species", "lat", "lon", "year", "month", "day") if c in df.columns]
    df = df.dropDuplicates(key)
    record("Removed duplicate records", df)
    return df, steps, null_counts


# --------------------------------------------------------------------------- aggregation
def _with_cell(df: DataFrame, cell_size: float) -> DataFrame:
    size = float(cell_size)
    return (df.withColumn("ilat", F.floor(F.col("lat") / size).cast("long"))
              .withColumn("ilon", F.floor(F.col("lon") / size).cast("long"))
              .withColumn("cell_id", F.concat_ws("_", F.col("ilat").cast("string"), F.col("ilon").cast("string"))))


def aggregate_grid(clean: DataFrame, cell_size: float, env: Optional[DataFrame] = None,
                   min_obs_per_cell: int = 1) -> DataFrame:
    """Aggregate occurrence records into square grid cells."""
    size = float(cell_size)
    d = _with_cell(clean, size)
    has_year = "year" in d.columns
    max_year = d.agg(F.max("year")).first()[0] if has_year else None

    aggs = [F.count(F.lit(1)).alias("observation_count"),
            F.countDistinct("species").alias("species_richness")]
    if has_year:
        aggs += [F.countDistinct("year").alias("years_with_records"),
                 F.min("year").alias("first_year"), F.max("year").alias("last_year")]
        recent = (F.sum(F.when(F.col("year") >= (max_year - 9), 1).otherwise(0))
                  if max_year is not None else F.lit(0))
        aggs.append(recent.alias("recent_records_10y"))
    grid = d.groupBy("cell_id", "ilat", "ilon").agg(*aggs)

    # Shannon diversity of the observed species composition (reflects sampling effort too)
    sp = d.groupBy("cell_id", "species").agg(F.count(F.lit(1)).alias("n"))
    w = Window.partitionBy("cell_id")
    sp = sp.withColumn("p", F.col("n") / F.sum("n").over(w))
    shannon = sp.groupBy("cell_id").agg((-F.sum(F.col("p") * F.log(F.col("p")))).alias("shannon_index"))
    grid = grid.join(shannon, "cell_id", "left")

    grid = (grid.withColumn("cell_lat", F.round((F.col("ilat") + 0.5) * size, 6))
                .withColumn("cell_lon", F.round((F.col("ilon") + 0.5) * size, 6))
                .withColumn("cell_size_deg", F.lit(size)))

    if env is not None:
        env_cols = [c for c in pp.ENV_COLUMNS if c in env.columns]
        if env_cols and "lat" in env.columns and "lon" in env.columns:
            e = env.dropna(subset=["lat", "lon"]).filter(valid_coordinate_expr())
            e = _with_cell(e, size).groupBy("cell_id").agg(*[F.avg(c).alias(c) for c in env_cols])
            grid = grid.join(e, "cell_id", "left")

    grid = grid.filter(F.col("observation_count") >= int(min_obs_per_cell))
    return grid.drop("ilat", "ilon")


# --------------------------------------------------------------------------- saving
def _save_parquet(sdf: DataFrame, path: Path, warnings: List[str], pandas_fallback=None):
    try:
        sdf.write.mode("overwrite").parquet(path.resolve().as_posix())
    except Exception as exc:  # typically missing winutils.exe on Windows
        if pandas_fallback is not None:
            try:
                pandas_fallback.to_parquet(path.with_suffix(".parquet.file"), index=False)
                warnings.append(f"Spark could not write {path.name} ({type(exc).__name__}); "
                                f"saved a single-file Parquet with pandas instead.")
                return
            except Exception:
                pass
        warnings.append(f"Parquet write failed for {path.name}: {str(exc).splitlines()[0][:200]}. "
                        "On Windows this usually means winutils.exe / HADOOP_HOME is not set up.")


# --------------------------------------------------------------------------- orchestration
def run_pipeline(raw_path, cell_size: float = settings.DEFAULT_CELL_SIZE, env_path=None,
                 min_obs_per_cell: int = 1, min_year: Optional[int] = None,
                 max_uncertainty_m: Optional[float] = None,
                 spark: Optional[SparkSession] = None,
                 progress: Optional[Callable[[str], None]] = None) -> Dict:
    """Run the full Spark pipeline and write results to data/processed/."""
    t0 = time.time()
    tick = progress or (lambda m: None)
    spark = spark or get_spark()
    warnings: List[str] = []
    F_ = settings.FILES

    tick("Reading raw data with Spark")
    std = standardize(read_raw(spark, prepare_for_spark(raw_path)))
    missing = [c for c in ("species", "lat", "lon") if c not in std.columns]
    if missing:
        raise ValueError(f"Required columns not found (after alias matching): {missing}. "
                         f"Columns present: {std.columns}")

    tick("Cleaning: missing values, coordinates, duplicates")
    clean, steps, null_counts = clean_records(std, min_year, max_uncertainty_m)
    clean = clean.cache()
    n_clean = clean.count()
    if n_clean == 0:
        raise ValueError("No valid records remain after cleaning.")

    env = None
    if env_path:
        tick("Reading environmental dataset")
        env = standardize(read_raw(spark, prepare_for_spark(env_path)))
        if not any(c in env.columns for c in pp.ENV_COLUMNS) or "lat" not in env.columns:
            warnings.append("Environmental file ignored: needs lat/lon plus temperature, rainfall or forest_cover.")
            env = None

    tick("Aggregating into grid cells")
    grid = aggregate_grid(clean, cell_size, env, min_obs_per_cell).cache()
    grid_pd = grid.orderBy(F.col("observation_count").desc()).toPandas()

    tick("Computing trends and species counts")
    yearly = species_counts = None
    if "year" in clean.columns:
        yearly = (clean.filter(F.col("year").isNotNull()).groupBy("year")
                  .agg(F.count(F.lit(1)).alias("observations"),
                       F.countDistinct("species").alias("species"))
                  .orderBy("year").toPandas())
    species_counts = (clean.groupBy("species").agg(F.count(F.lit(1)).alias("records"))
                      .orderBy(F.col("records").desc()).limit(500).toPandas())
    licenses = None
    if "license" in clean.columns:
        lic = clean.groupBy("license").count().toPandas()
        licenses = {str(r["license"]): int(r["count"]) for _, r in lic.iterrows()}
    n_species = int(clean.select("species").distinct().count())

    tick("Saving CSV and Parquet outputs")
    settings.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    grid_pd.to_csv(F_["grid_csv"], index=False)
    _save_parquet(grid, F_["grid_parquet"], warnings, pandas_fallback=grid_pd)
    _save_parquet(clean, F_["clean_parquet"], warnings)
    if n_clean <= settings.MAX_CSV_ROWS:
        clean.toPandas().to_csv(F_["clean_csv"], index=False)
    else:
        warnings.append(f"Cleaned-record CSV skipped ({n_clean:,} rows > {settings.MAX_CSV_ROWS:,}); "
                        "use the Parquet output.")
    if yearly is not None:
        yearly.to_csv(F_["yearly_csv"], index=False)
    species_counts.to_csv(F_["species_csv"], index=False)

    stats = {
        "source_file": Path(raw_path).name,
        "env_file": Path(env_path).name if env_path and env is not None else None,
        "cell_size_deg": float(cell_size), "min_obs_per_cell": int(min_obs_per_cell),
        "min_year": min_year, "max_uncertainty_m": max_uncertainty_m,
        "steps": steps, "null_counts_raw": null_counts,
        "records_raw": steps[0]["rows"], "records_clean": n_clean,
        "unique_species": n_species, "grid_cells": int(len(grid_pd)),
        "env_columns": [c for c in pp.ENV_COLUMNS if c in grid_pd.columns],
        "license_counts": licenses, "spark_version": spark.version,
        "elapsed_seconds": round(time.time() - t0, 2), "warnings": warnings,
        "finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    }
    F_["stats_json"].write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    clean.unpersist()
    grid.unpersist()
    return stats
