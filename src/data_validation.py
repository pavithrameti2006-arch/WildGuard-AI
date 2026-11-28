"""Pandas-based validation of an uploaded or downloaded occurrence table."""
from __future__ import annotations

from typing import Dict

import pandas as pd

from src.preprocessing import build_rename_map

REQUIRED = ["species", "lat", "lon"]


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy containing only recognised columns, under canonical names."""
    mapping = build_rename_map(df.columns)
    return df[list(mapping)].rename(columns=mapping).copy()


def validate(df: pd.DataFrame) -> Dict:
    """Inspect a raw table and report data-quality problems (nothing is modified)."""
    report: Dict = {"rows": int(len(df)), "columns": list(map(str, df.columns))}
    mapping = build_rename_map(df.columns)
    report["column_mapping"] = mapping
    report["missing_required"] = [c for c in REQUIRED if c not in mapping.values()]
    report["is_valid"] = bool(len(df) > 0 and not report["missing_required"])
    if not report["is_valid"]:
        return report

    d = normalise_columns(df)
    lat = pd.to_numeric(d["lat"], errors="coerce")
    lon = pd.to_numeric(d["lon"], errors="coerce")
    species = d["species"].astype("string").str.strip()

    missing_species = species.isna() | (species == "")
    missing_coord = lat.isna() | lon.isna()
    out_of_range = (~missing_coord) & ((lat < -90) | (lat > 90) | (lon < -180) | (lon > 180))
    zero_zero = (~missing_coord) & (lat == 0) & (lon == 0)
    dup_cols = [c for c in ["species", "lat", "lon", "year", "month", "day"] if c in d.columns]

    report.update(
        missing_species=int(missing_species.sum()),
        missing_coordinates=int(missing_coord.sum()),
        out_of_range_coordinates=int(out_of_range.sum()),
        zero_zero_coordinates=int(zero_zero.sum()),
        duplicate_rows=int(d.duplicated(subset=dup_cols).sum()),
        duplicate_key=dup_cols,
        unique_species=int(species[~missing_species].nunique()),
        null_percent={c: round(float(d[c].isna().mean() * 100), 2) for c in d.columns},
    )
    if "year" in d.columns:
        yr = pd.to_numeric(d["year"], errors="coerce").dropna()
        if len(yr):
            report["year_min"], report["year_max"] = int(yr.min()), int(yr.max())
    if "license" in d.columns:
        report["licenses"] = d["license"].fillna("unknown").value_counts().to_dict()
    report["env_columns_found"] = [c for c in ("temperature", "rainfall", "forest_cover") if c in d.columns]
    usable = ~(missing_species | missing_coord | out_of_range | zero_zero)
    report["usable_rows_estimate"] = int(usable.sum())
    return report
