import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from streamlit_folium import st_folium
from app.common import header, load_master, need, disclaimer
from src import visualizations as viz

header("Wildlife Distribution", "Where wildlife has been recorded - species richness and recording effort by grid cell")
df = load_master()
if df is None:
    need("Run **Big Data Processing** first.")

options = [c for c in ("species_richness", "observation_count", "shannon_index", "years_with_records",
                       "cluster", "priority_tier", "priority_score", "temperature", "rainfall", "forest_cover")
           if c in df.columns and df[c].notna().any()]
a, b, c = st.columns([2, 2, 2])
metric = a.selectbox("Colour cells by", options)
min_rich = b.slider("Minimum species per cell", 1, int(df["species_richness"].max()), 1)
heat = c.checkbox("Add richness heatmap layer")
view = df[df["species_richness"] >= min_rich]
st.caption(f"Showing {len(view):,} of {len(df):,} cells (records, not individual animals).")

t1, t2 = st.tabs(["Folium map", "Plotly map"])
with t1:
    st_folium(viz.folium_map(view, metric, heat), height=600, use_container_width=True, returned_objects=[])
with t2:
    st.plotly_chart(viz.distribution_map_fig(view, metric), use_container_width=True)
disclaimer()
