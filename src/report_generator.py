"""PDF report generation with ReportLab (uses only results that were actually computed)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.conservation_insights import DISCLAIMER

GREEN = colors.HexColor("#2D6A4F")
LIGHT = colors.HexColor("#E3F1E8")


def _table(rows, col_widths=None, font=8):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), font),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B7C9BD")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    return f"{v:,.{nd}f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)


def build_pdf(path, stats: Optional[Dict] = None, meta: Optional[Dict] = None,
              summary: Optional[pd.DataFrame] = None, sweep: Optional[pd.DataFrame] = None,
              priorities: Optional[pd.DataFrame] = None, top_n: int = 15) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=GREEN)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=GREEN, spaceBefore=12)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    cell = ParagraphStyle("c", parent=ss["BodyText"], fontSize=7.5, leading=9)
    P = lambda t, s=body: Paragraph(escape(str(t)), s)

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="WildGuard AI report")
    s = [Paragraph("WildGuard AI - Wildlife Analytics Report", h1),
         P(f"Generated {datetime.now():%Y-%m-%d %H:%M}. All figures come from the processing run "
           "described below; nothing in this report is simulated."), Spacer(1, 6)]

    s.append(Paragraph("1. Data source and processing", h2))
    if stats:
        s.append(P(f"Source file: {stats.get('source_file')}. Grid cell size: {stats.get('cell_size_deg')} degrees. "
                   f"Processed with Apache Spark {stats.get('spark_version')} (local mode)."))
        if stats.get("license_counts"):
            s.append(P("Record licences: " + ", ".join(f"{k}: {v:,}" for k, v in stats["license_counts"].items())
                       + ". Records from GBIF must be attributed to GBIF and the dataset publishers when CC BY applies."))
        rows = [["Cleaning step", "Rows remaining"]] + [[x["step"], f"{x['rows']:,}"] for x in stats["steps"]]
        s += [Spacer(1, 4), _table(rows, [11 * cm, 4 * cm], 9)]
        s.append(P(f"Result: {stats['records_clean']:,} clean records, {stats['unique_species']:,} species, "
                   f"{stats['grid_cells']:,} grid cells."))
    else:
        s.append(P("No processing statistics available. Run the Big Data Processing step first."))

    s.append(Paragraph("2. K-Means clustering (Spark MLlib)", h2))
    if meta:
        sil = meta.get("silhouette_mllib")
        s.append(P(f"k = {meta['k']}; features: {', '.join(meta['features'])}; seed {meta['seed']}; "
                   f"max iterations {meta['max_iter']}; init {meta['init_mode']}. Features were standardised "
                   f"(mean 0, sd 1). Silhouette (squared Euclidean): {_fmt(sil, 3)} "
                   f"({meta.get('silhouette_interpretation')}). WCSS: {_fmt(meta.get('wcss'), 2)}."))
        chk = meta.get("sklearn_crosscheck") or {}
        if chk.get("available"):
            s.append(P(f"scikit-learn cross-check: silhouette {chk['silhouette_euclidean']:.3f}, Davies-Bouldin "
                       f"{chk['davies_bouldin']:.3f}, Calinski-Harabasz {chk['calinski_harabasz']:.1f}."))
        if sweep is not None and len(sweep):
            rows = [["k", "WCSS", "Silhouette"]] + [[int(r.k), _fmt(float(r.wcss), 1), _fmt(r.silhouette if pd.notna(r.silhouette) else None, 3)]
                                                     for r in sweep.itertuples()]
            s += [Spacer(1, 4), _table(rows, [3 * cm, 4 * cm, 4 * cm], 9)]
        if summary is not None and len(summary):
            cols = [c for c in summary.columns if c in ("cluster", "n_cells", "mean_species_richness",
                                                          "mean_observation_count", "mean_shannon_index",
                                                          "mean_temperature", "mean_rainfall", "mean_forest_cover")]
            rows = [[c.replace("mean_", "mean ").replace("_", " ") for c in cols]] + \
                   [[_fmt(float(r[c]) if c != "cluster" and c != "n_cells" else int(r[c]), 2 if c not in ("cluster", "n_cells") else 0)
                     for c in cols] for _, r in summary.iterrows()]
            s += [Spacer(1, 6), _table(rows, None, 8)]
            if "mean_species_richness" in summary:
                d = Drawing(420, 160)
                bc = VerticalBarChart()
                bc.x, bc.y, bc.width, bc.height = 40, 25, 360, 110
                bc.data = [list(summary["mean_species_richness"].astype(float))]
                bc.categoryAxis.categoryNames = [f"C{int(c)}" for c in summary["cluster"]]
                bc.bars[0].fillColor = GREEN
                bc.valueAxis.valueMin = 0
                d.add(bc)
                s += [Spacer(1, 6), P("Mean species richness per cluster (species recorded per cell):"), d]
    else:
        s.append(P("K-Means has not been run yet."))

    s.append(Paragraph("3. Monitoring priorities", h2))
    s.append(P(DISCLAIMER))
    if priorities is not None and len(priorities):
        rows = [["Cell", "Lat", "Lon", "Records", "Species", "Score", "Tier", "Why"]]
        for _, r in priorities.head(top_n).iterrows():
            rows.append([r["cell_id"], _fmt(float(r["cell_lat"]), 2), _fmt(float(r["cell_lon"]), 2),
                         f"{int(r['observation_count']):,}", int(r["species_richness"]),
                         _fmt(float(r["priority_score"]), 3), r["priority_tier"],
                         Paragraph(escape(str(r["explanation"])), cell)])
        s += [Spacer(1, 4), _table(rows, [1.7*cm, 1.2*cm, 1.2*cm, 1.4*cm, 1.3*cm, 1.2*cm, 1.4*cm, 7.5*cm], 7.5)]
    else:
        s.append(P("Priorities have not been computed yet."))

    s.append(Paragraph("4. Scientific limitations", h2))
    for t in ("Occurrence records are presence-only observations shaped by where and when people look; "
              "they are not animal population counts.",
              "Species richness and Shannon index here are computed from records and increase with recording effort.",
              "K-Means groups cells with similar summary features. Clusters are descriptive, not predictions.",
              "Grid cells are square in latitude/longitude, so their ground area shrinks away from the equator.",
              "Records without a year are excluded from temporal indicators."):
        s.append(P("- " + t))
    doc.build(s)
    return path
