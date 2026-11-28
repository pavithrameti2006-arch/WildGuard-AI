import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from app.common import header, load_csv, load_json, load_master
from config import settings
from src import visualizations as viz
from src.report_generator import build_pdf

header("Reports", "Download processed datasets, clustering results, charts and a PDF report")
F = settings.FILES

st.subheader("PDF report")
if st.button("Generate PDF report", type="primary"):
    prio = load_csv("priority_csv")
    build_pdf(F["report_pdf"], load_json("stats_json"), load_json("km_meta"), load_csv("km_summary"),
              load_csv("km_sweep"), prio)
    st.success("Report generated.")
if F["report_pdf"].exists():
    st.download_button("⬇ Download PDF report", F["report_pdf"].read_bytes(), "wildguard_report.pdf", "application/pdf")

st.subheader("Data downloads")
labels = {"grid_csv": "Grid cells (CSV)", "clean_csv": "Cleaned records (CSV)", "yearly_csv": "Yearly trends (CSV)",
          "species_csv": "Species record counts (CSV)", "km_assign": "Cluster assignments (CSV)",
          "km_summary": "Cluster summary (CSV)", "km_sweep": "k sweep: WCSS & silhouette (CSV)",
          "km_centroids": "Centroids (CSV)", "priority_csv": "Monitoring priorities (CSV)",
          "stats_json": "Processing statistics (JSON)", "km_meta": "Clustering metadata (JSON)"}
cols = st.columns(3)
i = 0
for key, label in labels.items():
    if F[key].exists():
        cols[i % 3].download_button(f"⬇ {label}", F[key].read_bytes(), F[key].name, key=key)
        i += 1
pq = F["grid_parquet"]
fallback_pq = pq.with_suffix(".parquet.file")

if pq.is_file():
    st.download_button(
        "⬇ Grid cells (Parquet)",
        pq.read_bytes(),
        pq.name
    )
elif pq.is_dir():
    st.caption(f"Parquet (Spark directory) saved at `{pq}`")
elif fallback_pq.is_file():
    st.download_button(
        "⬇ Grid cells (Parquet)",
        fallback_pq.read_bytes(),
        "grid_cells.parquet"
    )
if i == 0:
    st.info("Nothing to download yet - run the processing pipeline first.")

st.subheader("Charts (interactive HTML)")
df, sweep = load_master(), load_csv("km_sweep")
meta = load_json("km_meta")
charts = {}
if df is not None:
    charts["richness_distribution"] = viz.richness_hist_fig(df)
    charts["distribution_map"] = viz.distribution_map_fig(df, "species_richness")
if sweep is not None and meta:
    charts["elbow"] = viz.elbow_fig(sweep, meta.get("elbow_k"))
    charts["silhouette"] = viz.silhouette_fig(sweep, meta.get("best_silhouette_k"))
for name, fig in charts.items():
    st.download_button(f"⬇ {name}.html", fig.to_html(include_plotlyjs="cdn"), f"{name}.html", "text/html", key=f"c_{name}")
