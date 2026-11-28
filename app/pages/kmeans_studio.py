import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st
from app.common import header, load_csv, load_json, need, spark_session
from config import settings
from src import evaluation, visualizations as viz
from src.clustering import run_clustering
from src.conservation_insights import cluster_labels
from src.feature_engineering import available_features

header("K-Means Studio", "Spark MLlib K-Means with VectorAssembler + StandardScaler, Elbow method and Silhouette score")
grid = load_csv("grid_csv")
if grid is None:
    need("Run **Big Data Processing** first.")

feats_all = available_features(list(grid.columns))
with st.expander("Clustering parameters", expanded=True):
    feats = st.multiselect("Features", feats_all, default=[f for f in feats_all])
    a, b, c, d = st.columns(4)
    k = a.slider("Final k", 2, 12, 4)
    seed = b.number_input("Random seed", 0, 99999, settings.RANDOM_SEED)
    max_iter = c.slider("Max iterations", 10, 200, 50, 10)
    init = d.selectbox("Initialisation", ["k-means||", "random"])
    k_min, k_max = st.slider("k range for Elbow / Silhouette sweep", 2, 15, (2, 10))
    do_sweep = st.checkbox("Run k sweep (trains one model per k)", value=True)

if st.button("▶ Run K-Means", type="primary"):
    if len(feats) < 2:
        st.error("Choose at least two features.")
        st.stop()
    with st.spinner("Training Spark MLlib models…"):
        try:
            run_clustering(grid, k, feats, seed, max_iter, init, do_sweep, k_min, k_max, spark_session())
            st.cache_data.clear()
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()

meta, summary = load_json("km_meta"), load_csv("km_summary")
if not meta:
    need("Set parameters and press **Run K-Means**.")

st.subheader("Results")
m = st.columns(4)
m[0].metric("k", meta["k"])
sil = meta.get("silhouette_mllib")
m[1].metric("Silhouette (MLlib)", f"{sil:.3f}" if sil is not None else "–", meta.get("silhouette_interpretation"), delta_color="off")
m[2].metric("WCSS", f"{meta['wcss']:,.1f}")
m[3].metric("Iterations", meta["iterations_run"])
if meta.get("features_dropped"):
    st.warning(f"Dropped (entirely missing): {meta['features_dropped']}")
if meta.get("missing_values_filled_with_mean"):
    st.caption(f"Missing values filled with the column mean: {meta['missing_values_filled_with_mean']}")
for w in meta.get("warnings", []):
    st.warning(w)

sweep = load_csv("km_sweep")
if sweep is not None and len(sweep):
    st.markdown(f"**Suggested k** - elbow: `{meta.get('elbow_k')}` · best silhouette: `{meta.get('best_silhouette_k')}`. "
                "These are guides; choose k that also makes ecological sense.")
    e1, e2 = st.columns(2)
    e1.plotly_chart(viz.elbow_fig(sweep, meta.get("elbow_k")), use_container_width=True)
    e2.plotly_chart(viz.silhouette_fig(sweep, meta.get("best_silhouette_k")), use_container_width=True)

chk = meta.get("sklearn_crosscheck", {})
if chk.get("available"):
    st.caption(f"scikit-learn cross-check on the same assignments: silhouette (Euclidean) {chk['silhouette_euclidean']:.3f} · "
               f"Davies-Bouldin {chk['davies_bouldin']:.3f} · Calinski-Harabasz {chk['calinski_harabasz']:.1f}")

st.subheader("Cluster comparison")
labels = cluster_labels(summary)
st.dataframe(summary.assign(description=summary["cluster"].map(labels)), use_container_width=True)
p1, p2 = st.columns([3, 2])
p1.plotly_chart(viz.cluster_profile_fig(summary), use_container_width=True)
p2.plotly_chart(viz.cluster_size_fig(summary), use_container_width=True)
cen = load_csv("km_centroids")
if cen is not None:
    with st.expander("Centroids (standardised feature space)"):
        st.dataframe(cen)
assign = load_csv("km_assign")
st.plotly_chart(viz.distribution_map_fig(assign, "cluster"), use_container_width=True)
st.caption("Clusters group cells with similar record-based features. They are descriptive groupings, not population predictions.")
