import pandas as pd
from src import conservation_insights as ci
from src.report_generator import build_pdf


def test_pdf_is_created(tmp_path, toy_grid):
    prio = ci.compute_priority(toy_grid.assign(cluster=[0, 0, 1, 1, 1, 1]))
    stats = {"source_file": "x.csv", "cell_size_deg": 0.5, "spark_version": "3.5", "records_clean": 10,
             "unique_species": 3, "grid_cells": 6, "license_counts": {"CC0_1_0": 10},
             "steps": [{"step": "Raw records loaded", "rows": 12}, {"step": "Removed duplicates", "rows": 10}]}
    meta = {"k": 2, "features": ["a"], "seed": 1, "max_iter": 10, "init_mode": "k-means||", "wcss": 3.0,
            "silhouette_mllib": 0.5, "silhouette_interpretation": "reasonable structure",
            "sklearn_crosscheck": {"available": False}}
    summ = pd.DataFrame({"cluster": [0, 1], "n_cells": [2, 4], "mean_species_richness": [1.5, 40.0]})
    sweep = pd.DataFrame({"k": [2, 3], "wcss": [5.0, 3.0], "silhouette": [0.5, None]})
    out = build_pdf(tmp_path / "r.pdf", stats, meta, summ, sweep, prio)
    assert out.read_bytes()[:4] == b"%PDF" and out.stat().st_size > 2000


def test_pdf_with_nothing_computed_still_builds(tmp_path):
    assert build_pdf(tmp_path / "e.pdf").exists()
