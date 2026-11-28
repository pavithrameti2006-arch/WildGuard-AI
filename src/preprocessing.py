"""Pure-Python helpers shared by pandas and Spark code (column mapping, grid maths)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable

# canonical name -> accepted source names, in priority order (lower-case)
COLUMN_ALIASES: Dict[str, list] = {
    "species": ["species", "scientificname", "scientific_name", "species_name", "taxon"],
    "lat": ["decimallatitude", "latitude", "lat"],
    "lon": ["decimallongitude", "longitude", "lon", "lng", "long"],
    "year": ["year", "obs_year"],
    "month": ["month"],
    "day": ["day"],
    "country": ["countrycode", "country"],
    "state": ["stateprovince", "state"],
    "basis_of_record": ["basisofrecord"],
    "uncertainty_m": ["coordinateuncertaintyinmeters"],
    "license": ["license", "licence"],
    "dataset_key": ["datasetkey"],
    "iucn_category": ["iucnredlistcategory", "iucn"],
    "temperature": ["temperature", "temp", "mean_temp", "temperature_c"],
    "rainfall": ["rainfall", "precipitation", "rain_mm", "precip"],
    "forest_cover": ["forest_cover", "forestcover", "tree_cover", "forest_pct"],
}
ENV_COLUMNS = ["temperature", "rainfall", "forest_cover"]
NUMERIC_DOUBLE = ["lat", "lon", "uncertainty_m"] + ENV_COLUMNS
NUMERIC_INT = ["year", "month", "day"]


def build_rename_map(columns: Iterable[str]) -> Dict[str, str]:
    """Map original column names to canonical names.

    Each canonical name is assigned to the first matching alias only, so two source
    columns can never collapse into the same canonical column (GBIF has both
    ``species`` and ``scientificName``; ``species`` wins).
    """
    lowered = {c.strip().lower(): c for c in columns}
    mapping: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lowered and lowered[alias] not in mapping:
                mapping[lowered[alias]] = canonical
                break
    return mapping


def detect_separator(path) -> str:
    """Guess the delimiter of a text table from its header line."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()
    counts = {"\t": header.count("\t"), ",": header.count(","), ";": header.count(";")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def grid_index(value: float, cell_size: float) -> int:
    """Integer grid index; identical to Spark's floor(value / cell_size)."""
    return int(math.floor(value / cell_size))


def cell_center(index: int, cell_size: float) -> float:
    return round((index + 0.5) * cell_size, 6)


def make_cell_id(lat: float, lon: float, cell_size: float) -> str:
    return f"{grid_index(lat, cell_size)}_{grid_index(lon, cell_size)}"


def is_valid_coordinate(lat, lon) -> bool:
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    if math.isnan(lat) or math.isnan(lon):
        return False
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0)
