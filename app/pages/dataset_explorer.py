import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st
from app.common import header
from config import settings
from src import data_loader, data_validation

header("Dataset Explorer", "Collect, upload, preview and validate occurrence data. Original files are never modified.")
tab_gbif, tab_up, tab_browse = st.tabs(["Download from GBIF", "Upload files", "Inspect & validate"])

with tab_gbif:
    st.write("Downloads **georeferenced records with open licences** (CC0 / CC BY) through the public GBIF API. "
             "The raw file is stored in `data/raw/` with a `.meta.json` file describing the query.")
    c1, c2, c3 = st.columns(3)
    country = c1.text_input("Country code (ISO-2)", settings.DEFAULT_COUNTRY).strip().upper()
    group = c2.selectbox("Taxonomic group", list(settings.TAXON_GROUPS))
    max_rec = c3.number_input("Max records", 1000, 300_000, 20_000, step=1000)
    y1, y2 = st.slider("Year range", 1950, 2026, (2000, 2025))
    if st.button("Download from GBIF", type="primary"):
        bar = st.progress(0.0, text="Contacting GBIF…")
        try:
            path = data_loader.fetch_gbif(country, settings.TAXON_GROUPS[group], y1, y2, int(max_rec),
                                          progress=lambda a, b: bar.progress(min(a / b, 1.0), text=f"{a:,} / {b:,} records"))
            bar.empty()
            st.success(f"Saved {path.name}")
        except Exception as exc:
            bar.empty()
            st.error(f"GBIF download failed: {exc}")

with tab_up:
    st.write("**Occurrence data** needs species and latitude/longitude columns (names such as `decimalLatitude`, "
             "`lat`, `species` or `scientificName` are recognised).")
    up = st.file_uploader("Occurrence file (CSV, TSV, Excel)", type=["csv", "tsv", "txt", "xlsx", "xls"], key="occ")
    if up and st.button("Save to data/raw"):
        st.success(f"Saved {data_loader.save_upload(up.getvalue(), up.name).name}")
    st.divider()
    st.write("**Optional environmental data** (columns: `lat`, `lon` and any of `temperature`, `rainfall`, `forest_cover`). "
             "Values are averaged per grid cell. Use only data you are licensed to reuse (e.g. WorldClim, Hansen/GFC).")
    env = st.file_uploader("Environmental file", type=["csv", "xlsx", "xls"], key="env")
    if env and st.button("Save to data/external"):
        st.success(f"Saved {data_loader.save_upload(env.getvalue(), env.name, settings.DATA_EXTERNAL).name}")

with tab_browse:
    files = data_loader.list_files(settings.DATA_RAW) + data_loader.list_files(settings.DATA_EXTERNAL)
    if not files:
        st.info("No datasets yet. Download from GBIF or upload a file first.")
    else:
        sel = st.selectbox("Dataset", files, format_func=lambda p: f"{p.parent.name}/{p.name}")
        df = data_loader.read_tabular(sel, nrows=200_000)
        rep = data_validation.validate(df)
        c = st.columns(4)
        c[0].metric("Rows read (max 200k)", f"{rep['rows']:,}")
        c[1].metric("Columns", len(rep["columns"]))
        if rep["is_valid"]:
            c[2].metric("Usable rows (est.)", f"{rep['usable_rows_estimate']:,}")
            c[3].metric("Unique species", f"{rep['unique_species']:,}")
            st.success("Required columns found: species, latitude, longitude")
            p = st.columns(4)
            p[0].metric("Missing species", rep["missing_species"])
            p[1].metric("Missing coordinates", rep["missing_coordinates"])
            p[2].metric("Invalid / 0,0 coordinates", rep["out_of_range_coordinates"] + rep["zero_zero_coordinates"])
            p[3].metric("Duplicate rows", rep["duplicate_rows"])
            if "year_min" in rep:
                st.caption(f"Years covered: {rep['year_min']}–{rep['year_max']}")
            if rep.get("licenses"):
                st.caption("Licences: " + ", ".join(f"{k} ({v:,})" for k, v in rep["licenses"].items()))
            with st.expander("Recognised column mapping"):
                st.json(rep["column_mapping"])
            with st.expander("Missing values per recognised column (%)"):
                st.dataframe(pd.Series(rep["null_percent"], name="% missing"))
        else:
            st.warning(f"Not usable as occurrence data. Missing: {rep['missing_required']} "
                       "(an environmental file is fine if it has lat/lon + env columns).")
        st.dataframe(df.head(500), use_container_width=True)
