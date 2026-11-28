import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from app.common import header, load_json, status, disclaimer

header("WildGuard AI", "Wildlife intelligence & conservation analytics with Apache Spark, MLlib K-Means and interactive maps")

stats, meta, s = load_json("stats_json"), load_json("km_meta"), status()

c = st.columns(4)
c[0].metric("Clean records", f"{stats['records_clean']:,}" if stats else "–")
c[1].metric("Species recorded", f"{stats['unique_species']:,}" if stats else "–")
c[2].metric("Grid cells", f"{stats['grid_cells']:,}" if stats else "–")
c[3].metric("K-Means clusters", meta["k"] if meta else "–")

left, right = st.columns([3, 2])
with left:
    st.subheader("Project overview")
    st.write(
        "WildGuard AI turns raw wildlife **occurrence records** (for example from GBIF) into grid-cell "
        "biodiversity features with **PySpark**, groups cells with **Spark MLlib K-Means** "
        "(VectorAssembler → StandardScaler → K-Means, evaluated with the Elbow method and Silhouette score), "
        "and highlights areas where additional **ecological monitoring** may be needed using transparent, "
        "rule-based indicators."
    )
    st.markdown("**Workflow:** Dataset Explorer → Big Data Processing → Wildlife Distribution → "
                "K-Means Studio → Habitat Analytics → Conservation Intelligence → Reports")
    if stats:
        st.caption(f"Last processing run: {stats['finished_utc']} UTC · source `{stats['source_file']}` · "
                   f"cell size {stats['cell_size_deg']}° · Spark {stats['spark_version']} · "
                   f"{stats['elapsed_seconds']} s")
with right:
    st.subheader("Processing status")
    for ok, label in [(s["raw"], "Raw dataset available"), (s["processed"], "Spark processing completed"),
                      (s["kmeans"], "K-Means clustering completed"), (s["priorities"], "Monitoring priorities computed"),
                      (s["report"], "PDF report generated")]:
        st.markdown(f"{'✅' if ok else '⬜'} {label}")
    if not s["raw"]:
        st.info("Start in **Dataset Explorer**: download open-licence records from GBIF or upload your own CSV/Excel file.")

disclaimer()
