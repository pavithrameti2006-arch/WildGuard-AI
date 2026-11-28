"""Shared Streamlit helpers: theme, cached loaders, status checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from config import settings

F = settings.FILES

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.wg-hero {background: linear-gradient(120deg,#1B4332 0%,#2D6A4F 55%,#52B788 100%); color: #fff;
  padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1.2rem;}
.wg-hero h1 {color:#fff; margin:0; font-size: 2rem;} .wg-hero p {margin:.3rem 0 0; opacity:.92;}
.wg-note {background:#FFF8E6; border-left:4px solid #E9A23B; padding:.7rem 1rem; border-radius:6px; font-size:.9rem;}
[data-testid="stMetric"] {background:#fff; border:1px solid #CFE3D6; border-radius:12px; padding:.7rem 1rem;}
section[data-testid="stSidebar"] {background:#E3F1E8;}
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown("### 🌿 WildGuard AI")
    st.sidebar.caption("Wildlife intelligence & conservation analytics\n\nApache Spark · MLlib K-Means · Streamlit")


def header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="wg-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def disclaimer():
    from src.conservation_insights import DISCLAIMER
    st.markdown(f'<div class="wg-note"><b>Scientific note.</b> {DISCLAIMER}</div>', unsafe_allow_html=True)


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_csv(key: str):
    p = F[key]
    return _csv(str(p), _mtime(p)) if p.exists() else None


def load_json(key: str):
    p = F[key]
    return _json(str(p), _mtime(p)) if p.exists() else None


def load_master():
    """Grid cells joined with K-Means clusters and monitoring priorities when available."""
    grid = load_csv("grid_csv")
    if grid is None:
        return None
    km = load_csv("km_assign")
    if km is not None and "cluster" in km:
        grid = grid.merge(km[["cell_id", "cluster"]], on="cell_id", how="left")
    pr = load_csv("priority_csv")
    if pr is not None:
        cols = [c for c in ("cell_id", "priority_score", "priority_tier", "explanation") if c in pr.columns]
        grid = grid.merge(pr[cols], on="cell_id", how="left")
    return grid


@st.cache_resource(show_spinner="Starting Spark session…")
def spark_session():
    from src.spark_processor import get_spark
    return get_spark()


def need(message: str):
    st.info(message)
    st.stop()


def status():
    return {
        "raw": bool(list(settings.DATA_RAW.glob("*.csv")) + list(settings.DATA_RAW.glob("*.xlsx"))
                    + list(settings.DATA_RAW.glob("*.tsv")) + list(settings.DATA_RAW.glob("*.txt"))),
        "processed": F["grid_csv"].exists(),
        "kmeans": F["km_assign"].exists(),
        "priorities": F["priority_csv"].exists(),
        "report": F["report_pdf"].exists(),
    }
