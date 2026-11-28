"""WildGuard AI - Streamlit entry point.  Run:  streamlit run app/dashboard.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

st.set_page_config(page_title="WildGuard AI", page_icon="🌿", layout="wide")

from app.common import apply_theme  # noqa: E402

pages = [
    st.Page("pages/home.py", title="Home", icon="🏠", default=True),
    st.Page("pages/dataset_explorer.py", title="Dataset Explorer", icon="🗂️"),
    st.Page("pages/big_data_processing.py", title="Big Data Processing", icon="⚡"),
    st.Page("pages/wildlife_distribution.py", title="Wildlife Distribution", icon="🗺️"),
    st.Page("pages/kmeans_studio.py", title="K-Means Studio", icon="🧪"),
    st.Page("pages/habitat_analytics.py", title="Habitat Analytics", icon="🌳"),
    st.Page("pages/conservation_intelligence.py", title="Conservation Intelligence", icon="🛡️"),
    st.Page("pages/reports.py", title="Reports", icon="📄"),
]
apply_theme()
st.navigation(pages).run()
