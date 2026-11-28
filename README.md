# WildGuard AI - Wildlife Intelligence & Conservation Analytics

Big Data + ML project: **PySpark** cleans and aggregates wildlife occurrence records into grid cells,
**Spark MLlib K-Means** groups the cells, and a **Streamlit** dashboard (Plotly + Folium) explores the results and
highlights areas where more ecological monitoring may be needed.

## Quick start (Windows PowerShell)

```powershell
cd C:\Projects\WildGuard-AI
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py check                      # verifies Java + Spark
python -m pytest -q                      # unit + Spark integration tests
python run.py app                        # opens the dashboard
```
Requirements: Python 3.11, Java JDK 17, and (Windows only, for Parquet/model *writes*) `C:\hadoop\bin\winutils.exe`
with `HADOOP_HOME=C:\hadoop`. Without winutils the pipeline still works: CSV outputs are written, and Parquet falls back
to a pandas-written file with a warning shown in the app.

## Demo flow
1. **Dataset Explorer** → *Download from GBIF* (open-licence records) or upload CSV/Excel.
2. **Big Data Processing** → choose cell size → *Run Spark pipeline*.
3. **Wildlife Distribution** → Folium/Plotly maps of richness and effort.
4. **K-Means Studio** → run the k sweep (Elbow + Silhouette), pick k, train, compare clusters.
5. **Habitat Analytics**, **Conservation Intelligence** (adjust indicator weights live), **Reports** (PDF + CSV).

Command line equivalents: `python run.py fetch|pipeline|cluster|priorities|report`.

## Structure
```
src/   data_loader  data_validation  preprocessing  spark_processor  feature_engineering
       clustering  evaluation  conservation_insights  visualizations  report_generator
app/   dashboard.py (navigation) + pages/ (8 sections)      config/settings.py
data/raw (originals, never modified)  data/processed (CSV + Parquet)  data/external (environment files)
tests/ pytest suite (Spark tests skip automatically if PySpark is unavailable)
```

## Method
* **Cleaning (Spark):** trim species, drop missing species/coordinates, validate lat/lon ranges and (0,0), optional year and
  coordinate-uncertainty filters, drop duplicates on species+lat+lon+date. Row counts after every step are recorded.
* **Grid cells:** `floor(lat / size)`, `floor(lon / size)`. Per cell: record count, species richness, Shannon index (from record
  proportions), years with records, first/last year, records in the latest 10 years, optional mean temperature / rainfall / forest cover.
* **K-Means:** features → missing values filled with the column mean → `VectorAssembler` → `StandardScaler(withMean, withStd)` →
  `KMeans`. Elbow (WCSS via `summary.trainingCost`) and Silhouette (`ClusteringEvaluator`, squared Euclidean). A scikit-learn
  cross-check (Euclidean silhouette, Davies-Bouldin, Calinski-Harabasz) is reported separately.
* **Monitoring priority:** five 0-1 indicators (sampling gap, recency gap, temporal gap, likely-incomplete species list, recorded
  richness) combined with user-adjustable weights; each cell gets a written explanation. Tiers are relative (top 20 % High).

## Data sources and licensing
* **GBIF** (https://www.gbif.org) via its public occurrence API; only `CC0_1_0` and `CC_BY_4_0` records are requested. CC BY requires
  attribution - cite GBIF and the publishers (`datasetKey`). Each download stores a `.meta.json` with the query, date and licence counts.
* **Environmental data** is optional and user-supplied (e.g. WorldClim for temperature/rainfall, Global Forest Change for forest cover);
  check each dataset's licence. Required columns: `lat`, `lon` and any of `temperature`, `rainfall`, `forest_cover`.
* No sample or synthetic data is shipped or shown in the app. Tests use tiny hand-written tables that exist only inside `tests/`.

## Scientific limitations
* Occurrence records are presence-only, opportunistic observations - **not population counts**.
* Richness and Shannon values grow with recording effort; compare them with record counts before drawing conclusions.
* K-Means clusters are descriptive groupings of summary features, **not population predictions**.
* Monitoring priority is a *data-gap indicator*, not a measure of threat or extinction risk.
* Square lat/lon cells shrink in area away from the equator; coordinates may carry uncertainty.
* Records without a year are excluded from temporal indicators.

## Optional extensions
HDFS storage, species-level models, equal-area (H3) grids, deployment to Streamlit Community Cloud.
