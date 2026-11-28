"""WildGuard AI command-line entry point.

  python run.py check                       verify Java / PySpark / packages
  python run.py fetch --country IN --taxon 359 --years 2000 2025 --max 20000
  python run.py pipeline --input data/raw/<file>.csv --cell-size 0.5 [--env data/external/<env>.csv]
  python run.py cluster --k 4
  python run.py priorities
  python run.py report
  python run.py app                         launch the Streamlit dashboard
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def cmd_check(_):
    import importlib, shutil
    print(f"Python {sys.version.split()[0]}")
    print("Java  :", shutil.which("java") or "NOT FOUND (install JDK 17 and set JAVA_HOME)")
    for mod in ("pyspark", "pandas", "numpy", "sklearn", "streamlit", "plotly", "folium", "reportlab", "pyarrow"):
        try:
            m = importlib.import_module(mod)
            print(f"{mod:10s}", getattr(m, "__version__", "ok"))
        except ImportError:
            print(f"{mod:10s} MISSING  -> pip install -r requirements.txt")
    try:
        from src.spark_processor import get_spark
        spark = get_spark("WildGuard-check")
        print("Spark OK, version", spark.version, "| sum(0..99) =", spark.range(100).agg({"id": "sum"}).first()[0])
        spark.stop()
    except Exception as exc:
        print("Spark FAILED:", exc)


def cmd_fetch(a):
    from src.data_loader import fetch_gbif
    y = a.years or [None, None]
    path = fetch_gbif(a.country, a.taxon, y[0], y[1], a.max,
                      progress=lambda n, t: print(f"\r{n:,}/{t:,} records", end=""))
    print("\nSaved", path)


def cmd_pipeline(a):
    from src.spark_processor import run_pipeline
    s = run_pipeline(a.input, a.cell_size, a.env, a.min_obs, a.min_year, progress=print)
    print(f"\nraw={s['records_raw']:,} clean={s['records_clean']:,} species={s['unique_species']:,} "
          f"cells={s['grid_cells']:,} ({s['elapsed_seconds']} s)")
    for w in s["warnings"]:
        print("WARNING:", w)


def cmd_cluster(a):
    import pandas as pd
    from config import settings
    from src.clustering import run_clustering
    from src.feature_engineering import available_features
    grid = pd.read_csv(settings.FILES["grid_csv"])
    feats = a.features or available_features(list(grid.columns))
    r = run_clustering(grid, a.k, feats, a.seed, a.max_iter, "k-means||", not a.no_sweep, 2, a.k_max)
    m = r["meta"]
    print(f"k={m['k']} silhouette={m['silhouette_mllib']} ({m['silhouette_interpretation']}) wcss={m['wcss']:.2f}")
    print(r["summary"].to_string(index=False))


def cmd_priorities(_):
    import pandas as pd
    from config import settings
    from src.conservation_insights import compute_priority
    grid = pd.read_csv(settings.FILES["grid_csv"])
    km = settings.FILES["km_assign"]
    if km.exists():
        grid = grid.merge(pd.read_csv(km)[["cell_id", "cluster"]], on="cell_id", how="left")
    p = compute_priority(grid)
    p.to_csv(settings.FILES["priority_csv"], index=False)
    print(p[["cell_id", "priority_score", "priority_tier", "explanation"]].head(10).to_string(index=False))


def cmd_report(_):
    import json
    import pandas as pd
    from config import settings
    from src.report_generator import build_pdf
    F = settings.FILES
    rd = lambda k: pd.read_csv(F[k]) if F[k].exists() else None
    js = lambda k: json.loads(F[k].read_text()) if F[k].exists() else None
    print("Saved", build_pdf(F["report_pdf"], js("stats_json"), js("km_meta"), rd("km_summary"),
                              rd("km_sweep"), rd("priority_csv")))


def cmd_app(_):
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py")], check=False)


def main():
    ap = argparse.ArgumentParser(description="WildGuard AI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(f=cmd_check)
    f = sub.add_parser("fetch"); f.set_defaults(f=cmd_fetch)
    f.add_argument("--country", default="IN"); f.add_argument("--taxon", type=int, default=359)
    f.add_argument("--years", type=int, nargs=2); f.add_argument("--max", type=int, default=20000)
    p = sub.add_parser("pipeline"); p.set_defaults(f=cmd_pipeline)
    p.add_argument("--input", required=True); p.add_argument("--env"); p.add_argument("--cell-size", type=float, default=0.5)
    p.add_argument("--min-obs", type=int, default=1); p.add_argument("--min-year", type=int)
    c = sub.add_parser("cluster"); c.set_defaults(f=cmd_cluster)
    c.add_argument("--k", type=int, default=4); c.add_argument("--seed", type=int, default=42)
    c.add_argument("--max-iter", type=int, default=50); c.add_argument("--k-max", type=int, default=10)
    c.add_argument("--no-sweep", action="store_true"); c.add_argument("--features", nargs="+")
    sub.add_parser("priorities").set_defaults(f=cmd_priorities)
    sub.add_parser("report").set_defaults(f=cmd_report)
    sub.add_parser("app").set_defaults(f=cmd_app)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
