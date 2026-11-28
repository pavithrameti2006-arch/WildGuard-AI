import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app.common import header, spark_session, load_json
from config import settings
from src import data_loader
from src.spark_processor import run_pipeline

header("Big Data Processing", "Apache Spark: clean → validate → deduplicate → aggregate into grid cells → save CSV + Parquet")

raw = data_loader.list_files(settings.DATA_RAW)
if not raw:
    st.info("No raw datasets found. Add one in **Dataset Explorer** first.")
    st.stop()

c1, c2 = st.columns(2)
src = c1.selectbox("Occurrence dataset", raw, format_func=lambda p: p.name)
ext = c2.selectbox("Environmental dataset (optional)", [None] + data_loader.list_files(settings.DATA_EXTERNAL),
                   format_func=lambda p: "None" if p is None else p.name)
a, b, c, d = st.columns(4)
cell = a.slider("Grid cell size (degrees)", 0.1, 2.0, settings.DEFAULT_CELL_SIZE, 0.1)
min_obs = b.number_input("Min records per cell", 1, 100, 1)
use_year = c.checkbox("Filter by minimum year")
min_year = c.number_input("Minimum year", 1900, 2026, 2000) if use_year else None
use_unc = d.checkbox("Limit coordinate uncertainty")
max_unc = d.number_input("Max uncertainty (m)", 10, 100000, 10000) if use_unc else None

if st.button("▶ Run Spark pipeline", type="primary"):
    box = st.status("Running Spark pipeline…", expanded=True)
    try:
        spark = spark_session()
        stats = run_pipeline(src, cell, ext, int(min_obs), min_year, max_unc, spark,
                             progress=lambda m: box.write(m))
        box.update(label=f"Pipeline finished in {stats['elapsed_seconds']} s", state="complete")
        st.cache_data.clear()
    except Exception as exc:
        box.update(label="Pipeline failed", state="error")
        st.error(f"{type(exc).__name__}: {exc}")
        st.stop()

stats = load_json("stats_json")
if stats:
    st.subheader("Latest processing result")
    m = st.columns(4)
    m[0].metric("Raw records", f"{stats['records_raw']:,}")
    m[1].metric("Clean records", f"{stats['records_clean']:,}",
                f"-{stats['records_raw'] - stats['records_clean']:,} removed", delta_color="off")
    m[2].metric("Species", f"{stats['unique_species']:,}")
    m[3].metric("Grid cells", f"{stats['grid_cells']:,}")
    steps = pd.DataFrame(stats["steps"])
    fig = go.Figure(go.Funnel(y=steps["step"], x=steps["rows"], marker=dict(color="#2D6A4F")))
    fig.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=10, t=30, b=10),
                      title="Records remaining after each cleaning step")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Missing values in raw data (count per column)"):
        st.dataframe(pd.Series(stats["null_counts_raw"], name="missing").to_frame())
    for w in stats.get("warnings", []):
        st.warning(w)
    grid = pd.read_csv(settings.FILES["grid_csv"])
    st.write("**Grid-cell table** (species richness, observation counts, temporal coverage…)")
    st.dataframe(grid.head(200), use_container_width=True)
    st.caption("Saved: " + ", ".join(f"`{p.name}`" for k, p in settings.FILES.items()
                                       if k in ("grid_csv", "grid_parquet", "clean_csv", "clean_parquet") and p.exists()))
    st.caption("While Spark runs, its monitoring UI is at http://localhost:4040")
