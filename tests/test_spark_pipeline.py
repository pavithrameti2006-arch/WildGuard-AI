"""Spark integration tests (skipped automatically when PySpark/Java are unavailable)."""
import pandas as pd
import pytest

pytest.importorskip("pyspark")
from config import settings  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from src.spark_processor import get_spark
    s = get_spark("WildGuard-tests", "local[2]")
    yield s
    s.stop()


@pytest.fixture
def raw_csv(tmp_path):
    """Hand-written rows for testing the cleaning rules only."""
    rows = [
        ("Panthera tigris", 10.10, 70.10, 2020, 1), ("Panthera tigris", 10.10, 70.10, 2020, 1),   # duplicate
        ("Panthera tigris", 10.20, 70.20, 2021, 2), ("Elephas maximus", 10.30, 70.30, 2021, 3),
        ("Elephas maximus", 20.10, 80.10, 2019, 4), ("  ", 11.0, 71.0, 2020, 1),                  # blank species
        ("Bos gaurus", 95.0, 70.0, 2020, 1), ("Bos gaurus", 0.0, 0.0, 2020, 1),                   # invalid coords
        ("Bos gaurus", None, 70.0, 2020, 1),                                                      # missing coord
    ]
    p = tmp_path / "raw.csv"
    pd.DataFrame(rows, columns=["species", "decimalLatitude", "decimalLongitude", "year", "month"]).to_csv(p, index=False)
    return p


def test_cleaning_and_grid(spark, raw_csv, tmp_path, monkeypatch):
    from src.spark_processor import read_raw, standardize, clean_records, aggregate_grid
    df, steps, nulls = clean_records(standardize(read_raw(spark, raw_csv)))
    counts = {s["step"]: s["rows"] for s in steps}
    assert counts["Raw records loaded"] == 9
    assert df.count() == 4                                   # dup, blank, 95deg, 0/0, missing removed
    grid = aggregate_grid(df, 0.5).toPandas().set_index("cell_id")
    cell = grid.loc["20_140"]                                # lat 10.x -> 20, lon 70.x -> 140
    assert cell.observation_count == 3 and cell.species_richness == 2
    assert cell.years_with_records == 2 and cell.cell_lat == 10.25 and cell.cell_lon == 70.25
    assert 0 < cell.shannon_index < 0.7                      # p = (2/3, 1/3) -> 0.6365
    assert abs(cell.shannon_index - 0.636514) < 1e-4
    assert grid.loc["40_160"].observation_count == 1


def test_run_pipeline_writes_outputs(spark, raw_csv, tmp_path, monkeypatch):
    for k, v in list(settings.FILES.items()):
        if k.endswith(("_csv", "_json", "_parquet")) and "km_" not in k and k != "priority_csv":
            monkeypatch.setitem(settings.FILES, k, tmp_path / v.name)
    from src.spark_processor import run_pipeline
    stats = run_pipeline(raw_csv, 0.5, spark=spark)
    assert stats["records_raw"] == 9 and stats["records_clean"] == 4 and stats["grid_cells"] == 2
    assert (tmp_path / "grid_cells.csv").exists() and (tmp_path / "pipeline_stats.json").exists()


def test_kmeans_separates_three_blobs(spark):
    import numpy as np
    from src.clustering import run_clustering
    rng = np.random.default_rng(1)
    parts = []
    for i, (r, o) in enumerate([(5, 20), (40, 400), (80, 3000)]):
        parts.append(pd.DataFrame({"cell_id": [f"{i}_{j}" for j in range(25)],
                                   "observation_count": rng.normal(o, o * 0.05, 25).round().clip(1),
                                   "species_richness": rng.normal(r, 1, 25).round().clip(1),
                                   "shannon_index": rng.normal(r / 30, 0.05, 25),
                                   "years_with_records": rng.normal(r / 5, 0.3, 25).round().clip(1)}))
    grid = pd.concat(parts, ignore_index=True)
    res = run_clustering(grid, 3, ["log_observations", "species_richness", "shannon_index", "years_with_records"],
                         sweep=True, k_min=2, k_max=5, spark=spark, save=False)
    assert res["meta"]["silhouette_mllib"] > 0.6
    assert list(res["sweep"]["k"]) == [2, 3, 4, 5]
    assert res["sweep"]["wcss"].is_monotonic_decreasing
    sizes = sorted(res["meta"]["cluster_sizes"].values())
    assert sizes == [25, 25, 25]
