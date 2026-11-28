import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from streamlit_folium import st_folium
from app.common import header, load_csv, need, disclaimer
from config import settings
from src import visualizations as viz
from src.conservation_insights import COMPONENT_LABELS, cluster_priority_summary, compute_priority

header("Conservation Intelligence", "Transparent monitoring-priority indicators - where data are thin, old or incomplete")
disclaimer()
grid = load_csv("grid_csv")
if grid is None:
    need("Run **Big Data Processing** first.")
km = load_csv("km_assign")
if km is not None:
    grid = grid.merge(km[["cell_id", "cluster"]], on="cell_id", how="left")

st.subheader("Indicator weights")
st.caption("Priority score = weighted average of five 0-1 indicators. Adjust the weights; they are re-normalised to sum to 1.")
cols = st.columns(5)
weights = {}
for col, (key, label) in zip(cols, COMPONENT_LABELS.items()):
    weights[key] = col.slider(label, 0.0, 1.0, float(settings.PRIORITY_WEIGHTS[key]), 0.05)
horizon = st.slider("Recency horizon (years without a record = maximum recency gap)", 3, 30, settings.RECENCY_HORIZON_YEARS)
if sum(weights.values()) == 0:
    st.error("At least one weight must be above zero.")
    st.stop()

prio = compute_priority(grid, weights, horizon)
prio.to_csv(settings.FILES["priority_csv"], index=False)
st.cache_data.clear()

with st.expander("How each indicator is calculated"):
    st.markdown(
        "- **Sampling gap** = 1 − percentile rank of the cell's record count.\n"
        "- **Recency gap** = years since the cell's latest record ÷ horizon (capped at 1).\n"
        "- **Temporal coverage gap** = 1 − (years with records ÷ years spanned by the dataset).\n"
        "- **Likely-incomplete species list** = species ÷ records (capped at 1); near 1 means almost every record added a new species.\n"
        "- **Recorded richness** = percentile rank of species richness (diverse cells matter more).\n\n"
        "Tiers are relative: top 20% of scores = High, next 30% = Medium, rest = Low.")

m = st.columns(3)
for col, tier in zip(m, ("High", "Medium", "Low")):
    col.metric(f"{tier} priority cells", int((prio["priority_tier"] == tier).sum()))

t1, t2 = st.tabs(["Map", "Ranked cells with explanations"])
with t1:
    st_folium(viz.folium_map(prio, "priority_tier"), height=560, use_container_width=True, returned_objects=[])
with t2:
    st.plotly_chart(viz.priority_fig(prio), use_container_width=True)
    show = [c for c in ("cell_id", "cell_lat", "cell_lon", "priority_score", "priority_tier", "observation_count",
                        "species_richness", "cluster", "explanation") if c in prio.columns]
    st.dataframe(prio[show].head(100), use_container_width=True)
if "cluster" in prio.columns and prio["cluster"].notna().any():
    st.subheader("Priority by K-Means cluster")
    st.dataframe(cluster_priority_summary(prio.dropna(subset=["cluster"])), use_container_width=True)
