import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from app.common import header, load_csv, load_master, need, disclaimer
from src import visualizations as viz

header("Habitat Analytics", "Species richness, recording effort, environment by cluster, and observation trends")
df = load_master()
if df is None:
    need("Run **Big Data Processing** first.")

a, b = st.columns(2)
a.plotly_chart(viz.richness_hist_fig(df), use_container_width=True)
b.plotly_chart(viz.richness_vs_effort_fig(df), use_container_width=True)
st.caption("Richness rises with the number of records: cells far above the trend may be genuinely diverse, "
           "cells with few records may simply be under-sampled.")

st.subheader("Richest cells (recorded species)")
cols = [c for c in ("cell_id", "cell_lat", "cell_lon", "species_richness", "observation_count", "shannon_index",
                    "years_with_records", "cluster") if c in df.columns]
st.dataframe(df.sort_values("species_richness", ascending=False)[cols].head(25), use_container_width=True)

yearly = load_csv("yearly_csv")
if yearly is not None:
    st.plotly_chart(viz.yearly_trend_fig(yearly), use_container_width=True)
species = load_csv("species_csv")
if species is not None:
    st.plotly_chart(viz.top_species_fig(species), use_container_width=True)

env_cols = [c for c in ("temperature", "rainfall", "forest_cover") if c in df.columns and df[c].notna().any()]
st.subheader("Environmental characteristics")
if not env_cols:
    st.info("No environmental data joined. Upload a CSV with lat/lon and temperature / rainfall / forest_cover in "
            "**Dataset Explorer**, choose it in **Big Data Processing**, and re-run.")
elif "cluster" not in df.columns:
    st.info("Run **K-Means Studio** to compare environments across clusters.")
else:
    pick = st.selectbox("Variable", env_cols)
    st.plotly_chart(viz.env_box_fig(df, pick), use_container_width=True)
st.plotly_chart(viz.correlation_fig(df), use_container_width=True)
disclaimer()
