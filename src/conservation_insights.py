"""Transparent, rule-based monitoring-priority indicators for grid cells.

IMPORTANT: these indicators describe where *data* are thin or stale relative to the
rest of the dataset. They do NOT measure animal population size, population trends,
or extinction risk, and K-Means clusters are never treated as population predictions.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from config import settings

DISCLAIMER = (
    "Occurrence records are opportunistic observations, not population counts. Monitoring "
    "priority below is a relative, rule-based indicator of where biodiversity data look sparse, "
    "outdated or incomplete compared with other cells in this dataset. It is not a prediction "
    "of animal abundance, population change or extinction risk."
)

COMPONENT_LABELS = {
    "sampling_gap": "Sampling gap",
    "recency_gap": "Recency gap",
    "temporal_gap": "Temporal coverage gap",
    "incompleteness": "Likely-incomplete species list",
    "richness_importance": "Recorded richness",
}

TIERS = {"High": 0.80, "Medium": 0.50}  # score quantile cut-offs (relative ranking)


def compute_priority(grid: pd.DataFrame, weights: Optional[Dict[str, float]] = None,
                     recency_horizon: int = settings.RECENCY_HORIZON_YEARS) -> pd.DataFrame:
    """Add component scores (each 0-1), a weighted priority score, a tier and an explanation."""
    w = dict(settings.PRIORITY_WEIGHTS if weights is None else weights)
    total_w = sum(w.values()) or 1.0
    w = {k: v / total_w for k, v in w.items()}

    df = grid.copy().reset_index(drop=True)
    obs = df["observation_count"].astype(float)
    rich = df["species_richness"].astype(float)

    df["c_sampling_gap"] = 1 - obs.rank(pct=True)
    df["c_incompleteness"] = (rich / obs.clip(lower=1)).clip(0, 1)
    df["c_richness_importance"] = rich.rank(pct=True)

    if "last_year" in df.columns and df["last_year"].notna().any():
        ref_year = float(df["last_year"].max())
        first_year = float(df["first_year"].min()) if "first_year" in df.columns else ref_year
        total_years = max(ref_year - first_year + 1, 1.0)
        since = ref_year - df["last_year"].astype(float)
        df["years_since_last_record"] = since
        df["c_recency_gap"] = (since / max(recency_horizon, 1)).clip(0, 1).fillna(1.0)
        yrs = df["years_with_records"].astype(float) if "years_with_records" in df.columns else pd.Series(np.nan, index=df.index)
        df["c_temporal_gap"] = (1 - yrs / total_years).clip(0, 1).fillna(1.0)
    else:
        total_years = None
        df["years_since_last_record"] = np.nan
        df["c_recency_gap"] = 0.0
        df["c_temporal_gap"] = 0.0
        w["recency_gap"] = w["temporal_gap"] = 0.0  # no year information -> cannot be used
        s = sum(w.values()) or 1.0
        w = {k: v / s for k, v in w.items()}

    comps = list(COMPONENT_LABELS)
    df["priority_score"] = sum(w[c] * df[f"c_{c}"] for c in comps)
    q_hi, q_mid = df["priority_score"].quantile([TIERS["High"], TIERS["Medium"]])
    df["priority_tier"] = np.where(df["priority_score"] >= q_hi, "High",
                                   np.where(df["priority_score"] >= q_mid, "Medium", "Low"))

    def explain(row) -> str:
        contrib = {c: w[c] * row[f"c_{c}"] for c in comps if w[c] > 0 and row[f"c_{c}"] >= 0.5}
        parts = []
        for c in sorted(contrib, key=contrib.get, reverse=True)[:3]:
            if c == "sampling_gap":
                parts.append(f"few records ({int(row['observation_count'])}; more than only "
                             f"{(1 - row['c_sampling_gap']) * 100:.0f}% of cells)")
            elif c == "recency_gap":
                parts.append(f"last record {row['years_since_last_record']:.0f} yr older than the newest in the dataset"
                             if pd.notna(row["years_since_last_record"]) else "no dated records")
            elif c == "temporal_gap":
                parts.append(f"records in only {int(row.get('years_with_records', 0))} of {int(total_years)} years"
                             if total_years else "sparse temporal coverage")
            elif c == "incompleteness":
                parts.append(f"{int(row['species_richness'])} species from {int(row['observation_count'])} records "
                             "(species list probably incomplete)")
            elif c == "richness_importance":
                parts.append(f"high recorded richness ({int(row['species_richness'])} species)")
        return "; ".join(parts) if parts else "no indicator above 0.5"

    df["explanation"] = df.apply(explain, axis=1)
    df.attrs["weights_used"] = w
    return df.sort_values("priority_score", ascending=False).reset_index(drop=True)


def cluster_labels(summary: pd.DataFrame) -> Dict[int, str]:
    """Plain-language, rule-based names comparing each cluster to the median of all clusters."""
    labels = {}
    med_r = summary["mean_species_richness"].median()
    med_o = summary["mean_observation_count"].median()
    for _, r in summary.iterrows():
        rich = "higher" if r["mean_species_richness"] >= med_r else "lower"
        eff = "more intensively" if r["mean_observation_count"] >= med_o else "sparsely"
        labels[int(r["cluster"])] = f"Cluster {int(r['cluster'])}: {rich} richness, {eff} recorded"
    return labels


def cluster_priority_summary(prio: pd.DataFrame) -> pd.DataFrame:
    if "cluster" not in prio.columns:
        raise ValueError("Run K-Means first: no cluster column.")
    g = prio.groupby("cluster")
    out = g.agg(n_cells=("cell_id", "count"), mean_priority=("priority_score", "mean"),
                high_priority_cells=("priority_tier", lambda s: int((s == "High").sum())),
                mean_richness=("species_richness", "mean"),
                mean_observations=("observation_count", "mean")).reset_index()
    return out.sort_values("mean_priority", ascending=False)
