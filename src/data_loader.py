"""Data collection: GBIF download, CSV/Excel upload, tabular reading. Raw files are never modified."""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from config import settings
from src.preprocessing import detect_separator

GBIF_FIELDS = [
    ("key", "gbifID"), ("species", "species"), ("scientificName", "scientificName"),
    ("decimalLatitude", "decimalLatitude"), ("decimalLongitude", "decimalLongitude"),
    ("year", "year"), ("month", "month"), ("day", "day"), ("eventDate", "eventDate"),
    ("countryCode", "countryCode"), ("stateProvince", "stateProvince"),
    ("basisOfRecord", "basisOfRecord"),
    ("coordinateUncertaintyInMeters", "coordinateUncertaintyInMeters"),
    ("class", "class"), ("order", "order"), ("family", "family"),
    ("iucnRedListCategory", "iucnRedListCategory"),
    ("license", "license"), ("datasetKey", "datasetKey"),
]


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)


def save_upload(data: bytes, filename: str, folder: Path = settings.DATA_RAW) -> Path:
    """Store an uploaded file byte-for-byte. Never overwrites an existing file."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / _safe_name(filename)
    if target.exists():
        target = folder / f"{target.stem}_{datetime.now():%Y%m%d_%H%M%S}{target.suffix}"
    target.write_bytes(data)
    return target


def read_tabular(path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Read CSV / TSV / Excel into pandas (for previews and validation)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, nrows=nrows)
    sep = detect_separator(path)
    kwargs = dict(sep=sep, nrows=nrows, low_memory=False, encoding="utf-8-sig",
                  on_bad_lines="skip")
    if sep == "\t":
        kwargs["quoting"] = 3  # GBIF TSV files contain unescaped quotes
    return pd.read_csv(path, **kwargs)


def prepare_for_spark(path) -> Path:
    """Spark reads delimited text. Excel files are converted to a CSV copy; the
    original workbook is left untouched."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        out_dir = settings.DATA_PROCESSED / "converted"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{path.stem}.csv"
        pd.read_excel(path).to_csv(out, index=False)
        return out
    return path


def list_files(folder: Path, patterns=("*.csv", "*.tsv", "*.txt", "*.xlsx", "*.xls")):
    files = []
    for pat in patterns:
        files.extend(folder.glob(pat))
    return sorted(set(files), key=lambda p: p.stat().st_mtime, reverse=True)


def fetch_gbif(
    country: str = settings.DEFAULT_COUNTRY,
    taxon_key: int = 359,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    max_records: int = 20_000,
    licenses=settings.GBIF_LICENSES,
    progress: Optional[Callable[[int, int], None]] = None,
    session=None,
) -> Path:
    """Download georeferenced occurrence records from the GBIF API.

    Only records with the requested open licences are requested. Queries are sliced
    by year so each slice stays below GBIF's paging-depth limit. The result is
    saved untouched in data/raw/ together with a JSON file describing the query.
    """
    import requests

    http = session or requests
    years = list(range(year_from, year_to + 1)) if year_from and year_to else [None]
    rows, requests_made = [], 0
    for yr in years:
        offset = 0
        while len(rows) < max_records:
            params = [("country", country), ("taxonKey", taxon_key), ("hasCoordinate", "true"),
                      ("hasGeospatialIssue", "false"), ("limit", settings.GBIF_PAGE_SIZE),
                      ("offset", offset)]
            params += [("license", lic) for lic in licenses]
            if yr is not None:
                params.append(("year", yr))
            resp = http.get(settings.GBIF_API, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            requests_made += 1
            results = payload.get("results", [])
            for rec in results:
                rows.append({out: rec.get(src) for src, out in GBIF_FIELDS})
            offset += len(results)
            if progress:
                progress(min(len(rows), max_records), max_records)
            if payload.get("endOfRecords") or not results or offset >= settings.GBIF_MAX_OFFSET:
                break
        if len(rows) >= max_records:
            break
    if not rows:
        raise ValueError("GBIF returned no records for this query.")

    df = pd.DataFrame(rows[:max_records])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = settings.DATA_RAW / f"gbif_{country}_{taxon_key}_{stamp}.csv"
    df.to_csv(out, index=False)
    meta = {
        "source": "GBIF occurrence search API", "api": settings.GBIF_API,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": {"country": country, "taxonKey": taxon_key, "year_from": year_from,
                  "year_to": year_to, "licenses": list(licenses),
                  "hasCoordinate": True, "hasGeospatialIssue": False},
        "records": int(len(df)), "api_requests": requests_made,
        "license_counts": df["license"].fillna("unknown").value_counts().to_dict(),
        "citation_note": ("Records are provided by GBIF data publishers under the licences "
                          "listed above. CC BY records require attribution; cite GBIF and the "
                          "dataset publishers (datasetKey column) in any publication."),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
