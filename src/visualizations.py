"""Plotly charts and Folium maps. Every function plots only data passed in."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CLUSTER_COLORS = ["#2D6A4F", "#E9A23B", "#3A86B4", "#B5523B", "#7B5EA7", "#6B705C", "#C9B037", "#1B998B",
                  "#8D5A97", "#4D908E"]
GREEN_SCALE = ["#E3F1E8", "#95D5B2", "#40916C", "#1B4332"]
TIER_COLORS = {"High": "#B5523B", "Medium": "#E9A23B", "Low": "#74C69D"}


def _style(fig, height=420):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Segoe UI, Arial", size=13), title_font_size=16)
    return fig


def elbow_fig(sweep: pd.DataFrame, elbow_k: Optional[int] = None):
    fig = px.line(sweep, x="k", y="wcss", markers=True, title="Elbow method: within-cluster sum of squares",
                  labels={"wcss": "WCSS (training cost)", "k": "Number of clusters (k)"},
                  color_discrete_sequence=[CLUSTER_COLORS[0]])
    if elbow_k is not None:
        fig.add_vline(x=elbow_k, line_dash="dash", line_color=CLUSTER_COLORS[3],
                      annotation_text=f"suggested elbow k={elbow_k}")
    return _style(fig)


def silhouette_fig(sweep: pd.DataFrame, best_k: Optional[int] = None):
    s = sweep.dropna(subset=["silhouette"])
    fig = px.bar(s, x="k", y="silhouette", title="Silhouette score by k (higher is better)",
                 labels={"silhouette": "Silhouette (squared Euclidean)", "k": "k"},
                 color_discrete_sequence=[CLUSTER_COLORS[2]])
    if best_k is not None:
        fig.add_vline(x=best_k, line_dash="dash", line_color=CLUSTER_COLORS[0],
                      annotation_text=f"best k={best_k}")
    return _style(fig)


def _zoom(df):
    span = max(df["cell_lat"].max() - df["cell_lat"].min(), df["cell_lon"].max() - df["cell_lon"].min(), 0.01)
    return float(np.clip(np.log2(360 / span) - 1, 1, 12))


def distribution_map_fig(df: pd.DataFrame, color: str = "species_richness", size: str = "observation_count"):
    d = df.copy()
    hover = {c: True for c in ("cell_id", "species_richness", "observation_count", "priority_tier", "cluster")
             if c in d.columns}
    kw = dict(lat="cell_lat", lon="cell_lon", size=size, size_max=18, hover_name="cell_id" if "cell_id" in d else None,
              hover_data=hover, zoom=_zoom(d), height=560, title=f"Grid cells coloured by {color}")
    if color == "cluster":
        d["cluster"] = d["cluster"].astype(int).astype(str)
        kw["color_discrete_sequence"] = CLUSTER_COLORS
    elif color == "priority_tier":
        kw["color_discrete_map"] = TIER_COLORS
    else:
        kw["color_continuous_scale"] = GREEN_SCALE
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(d, color=color, map_style="open-street-map", **kw)
    else:
        fig = px.scatter_mapbox(d, color=color, mapbox_style="open-street-map", **kw)
    fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
    return fig


def richness_hist_fig(df):
    fig = px.histogram(df, x="species_richness", nbins=40, title="Distribution of species richness per cell",
                       labels={"species_richness": "Species recorded per cell"},
                       color_discrete_sequence=[CLUSTER_COLORS[0]])
    return _style(fig)


def richness_vs_effort_fig(df):
    d = df.copy()
    color = None
    if "cluster" in d.columns:
        d["cluster"] = d["cluster"].astype(int).astype(str)
        color = "cluster"
    fig = px.scatter(d, x="observation_count", y="species_richness", color=color, log_x=True,
                     color_discrete_sequence=CLUSTER_COLORS, opacity=0.7,
                     title="Species richness vs recording effort (log scale)",
                     labels={"observation_count": "Records per cell", "species_richness": "Species per cell"})
    return _style(fig)


def yearly_trend_fig(yearly: pd.DataFrame):
    fig = go.Figure()
    fig.add_bar(x=yearly["year"], y=yearly["observations"], name="Records", marker_color=CLUSTER_COLORS[0])
    fig.add_scatter(x=yearly["year"], y=yearly["species"], name="Distinct species", yaxis="y2",
                    line=dict(color=CLUSTER_COLORS[1], width=3))
    fig.update_layout(title="Records and distinct species per year (reflects observer effort, not abundance)",
                      yaxis=dict(title="Records"), yaxis2=dict(title="Species", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=1.1))
    return _style(fig)


def top_species_fig(species_counts: pd.DataFrame, n: int = 20):
    d = species_counts.head(n).iloc[::-1]
    fig = px.bar(d, x="records", y="species", orientation="h", title=f"Top {n} most-recorded species (records, not individuals)",
                 color_discrete_sequence=[CLUSTER_COLORS[0]])
    return _style(fig, 560)


def env_box_fig(df: pd.DataFrame, env_col: str):
    d = df.dropna(subset=[env_col]).copy()
    d["cluster"] = d["cluster"].astype(int).astype(str)
    fig = px.box(d, x="cluster", y=env_col, color="cluster", color_discrete_sequence=CLUSTER_COLORS,
                 title=f"{env_col.replace('_', ' ').title()} by cluster")
    return _style(fig)


def cluster_profile_fig(summary: pd.DataFrame):
    """Heatmap of z-scored cluster means - shows what makes each cluster different."""
    cols = [c for c in summary.columns if c.startswith("mean_")]
    m = summary.set_index("cluster")[cols]
    keep = m.columns[m.std(ddof=0) > 0]
    z = (m[keep] - m[keep].mean()) / m[keep].std(ddof=0) if len(m) > 1 else m[keep] * 0
    fig = px.imshow(z.T, aspect="auto", color_continuous_scale="RdYlGn", zmin=-2, zmax=2,
                    labels=dict(x="Cluster", y="Feature (mean)", color="z-score"),
                    x=[f"C{int(i)}" for i in z.index], y=[c.replace("mean_", "") for c in keep],
                    title="Cluster profiles (z-score of cluster means across clusters)")
    return _style(fig, 380)


def cluster_size_fig(summary: pd.DataFrame):
    d = summary.copy()
    d["cluster"] = "C" + d["cluster"].astype(int).astype(str)
    fig = px.bar(d, x="cluster", y="n_cells", color="cluster", color_discrete_sequence=CLUSTER_COLORS,
                 title="Grid cells per cluster")
    return _style(fig, 340)


def priority_fig(prio: pd.DataFrame, n: int = 20):
    d = prio.head(n).iloc[::-1]
    fig = px.bar(d, x="priority_score", y="cell_id", color="priority_tier", orientation="h",
                 color_discrete_map=TIER_COLORS, title=f"Top {n} cells by monitoring-priority score",
                 labels={"priority_score": "Priority score (0-1)", "cell_id": "Cell"})
    return _style(fig, 560)


def correlation_fig(df: pd.DataFrame):
    cols = [c for c in ("observation_count", "species_richness", "shannon_index", "years_with_records",
                        "temperature", "rainfall", "forest_cover") if c in df.columns]
    corr = df[cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=-1, zmax=1,
                    title="Correlation between cell-level variables")
    return _style(fig, 460)


# ------------------------------------------------------------------ Folium
def folium_map(df: pd.DataFrame, value_col: str = "species_richness", heatmap: bool = False,
               max_cells: int = 4000):
    """Interactive Folium map of grid cells (rectangles for modest sizes, circles otherwise)."""
    import folium
    from branca.colormap import LinearColormap
    from folium.plugins import HeatMap

    d = df.sort_values("observation_count", ascending=False).head(max_cells)
    m = folium.Map(location=[d["cell_lat"].mean(), d["cell_lon"].mean()], zoom_start=int(_zoom(d)) + 1,
                   tiles="CartoDB positron", control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    categorical = value_col in ("cluster", "priority_tier")
    if categorical:
        if value_col == "cluster":
            colour = lambda v: CLUSTER_COLORS[int(v) % len(CLUSTER_COLORS)]
        else:
            colour = lambda v: TIER_COLORS.get(v, "#999999")
    else:
        lo, hi = float(d[value_col].min()), float(d[value_col].max())
        cmap = LinearColormap(["#D8F3DC", "#52B788", "#1B4332"], vmin=lo, vmax=hi if hi > lo else lo + 1,
                              caption=value_col.replace("_", " "))
        cmap.add_to(m)
        colour = lambda v: cmap(float(v))

    layer = folium.FeatureGroup(name="Grid cells").add_to(m)
    for _, r in d.iterrows():
        v = r[value_col]
        if pd.isna(v):
            continue
        tip = [f"<b>Cell {r['cell_id']}</b>", f"Species recorded: {int(r['species_richness'])}",
               f"Records: {int(r['observation_count'])}"]
        for extra in ("cluster", "priority_tier", "priority_score"):
            if extra in r.index and pd.notna(r[extra]):
                tip.append(f"{extra.replace('_', ' ').title()}: {r[extra] if extra != 'priority_score' else round(r[extra], 3)}")
        popup = folium.Popup("<br>".join(tip), max_width=260)
        half = float(r.get("cell_size_deg", 0.5)) / 2
        if len(d) <= 2500:
            folium.Rectangle([[r["cell_lat"] - half, r["cell_lon"] - half], [r["cell_lat"] + half, r["cell_lon"] + half]],
                             color=None, weight=0, fill=True, fill_color=colour(v), fill_opacity=0.65,
                             popup=popup).add_to(layer)
        else:
            folium.CircleMarker([r["cell_lat"], r["cell_lon"]], radius=4, color=None, fill=True,
                                fill_color=colour(v), fill_opacity=0.75, popup=popup).add_to(layer)
    if heatmap:
        w = d["species_richness"].astype(float)
        w = (w / w.max()).tolist() if w.max() > 0 else [1] * len(d)
        HeatMap([[a, b, c] for a, b, c in zip(d["cell_lat"], d["cell_lon"], w)], name="Richness heatmap",
                radius=18, blur=22, show=True).add_to(m)
    folium.LayerControl().add_to(m)
    return m
