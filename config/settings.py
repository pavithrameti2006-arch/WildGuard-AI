"""Central configuration for WildGuard AI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_EXTERNAL = ROOT / "data" / "external"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_EXTERNAL, OUTPUTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# ---- Spark -------------------------------------------------------------
SPARK_MASTER = "local[*]"
SPARK_SHUFFLE_PARTITIONS = 8
RANDOM_SEED = 42

# ---- GBIF --------------------------------------------------------------
GBIF_API = "https://api.gbif.org/v1/occurrence/search"
GBIF_PAGE_SIZE = 300          # API maximum per request
GBIF_MAX_OFFSET = 100_000     # API limit on paging depth per query
# Only fetch records with licences that allow reuse (CC BY requires attribution)
GBIF_LICENSES = ["CC0_1_0", "CC_BY_4_0"]
DEFAULT_COUNTRY = "IN"
TAXON_GROUPS = {
    "Mammals (Mammalia)": 359,
    "Birds (Aves)": 212,
    "Reptiles (Reptilia)": 358,
    "Amphibians (Amphibia)": 131,
    "Insects (Insecta)": 216,
}

# ---- Processing defaults ------------------------------------------------
DEFAULT_CELL_SIZE = 0.5       # degrees (~55 km at the equator)
MAX_CSV_ROWS = 500_000        # cleaned-record CSV export cap

# ---- Output files --------------------------------------------------------
FILES = {
    "clean_parquet": DATA_PROCESSED / "clean_records.parquet",
    "clean_csv": DATA_PROCESSED / "clean_records.csv",
    "grid_parquet": DATA_PROCESSED / "grid_cells.parquet",
    "grid_csv": DATA_PROCESSED / "grid_cells.csv",
    "yearly_csv": DATA_PROCESSED / "yearly_trends.csv",
    "species_csv": DATA_PROCESSED / "species_counts.csv",
    "stats_json": DATA_PROCESSED / "pipeline_stats.json",
    "km_assign": OUTPUTS / "kmeans_assignments.csv",
    "km_summary": OUTPUTS / "kmeans_cluster_summary.csv",
    "km_sweep": OUTPUTS / "kmeans_k_sweep.csv",
    "km_centroids": OUTPUTS / "kmeans_centroids_scaled.csv",
    "km_meta": OUTPUTS / "kmeans_meta.json",
    "priority_csv": OUTPUTS / "monitoring_priorities.csv",
    "report_pdf": OUTPUTS / "wildguard_report.pdf",
    "kmeans_model": MODELS / "kmeans_model",
    "scaler_model": MODELS / "scaler_model",
}

# ---- Monitoring-priority indicator weights (transparent, user-adjustable) ----
PRIORITY_WEIGHTS = {
    "sampling_gap": 0.30,         # few records compared with other cells
    "recency_gap": 0.20,          # no recent records
    "temporal_gap": 0.15,         # records in few distinct years
    "incompleteness": 0.15,       # species/records ratio high -> list likely incomplete
    "richness_importance": 0.20,  # high recorded richness -> worth protecting data quality
}
RECENCY_HORIZON_YEARS = 10
