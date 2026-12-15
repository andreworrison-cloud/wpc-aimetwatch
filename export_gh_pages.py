"""
export_gh_pages.py -- Packages WPC MetWatch + Days 1-5 AI ERO + Replay for GitHub Pages (docs/)
Flags:
  (default)     Full export (HTML, AI ERO, TLE, Verification, Live Layers D1-D5, Replay benchmarks if present locally)
  --live-only   Ultra-fast refresh of docs/data/live_layers_snapshot.json only (used by 15-min live workflow)
  --no-replay   Refreshes HTML + live/TLE/ERO data while preserving existing docs/data/benchmarks/ (used on GitHub Actions)
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
DOCS_DIR = ROOT / "docs"
DATA_DIR = DOCS_DIR / "data"
BENCH_OUT = DATA_DIR / "benchmarks"


def export_live_snapshot() -> None:
    import metwatch_web as mw
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    live = mw.fetch_live_national_layers()
    live["snapshot_exported_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p_live = DATA_DIR / "live_layers_snapshot.json"
    p_live.write_text(json.dumps(live), encoding="utf-8")
    n_ero = sum(len((v or {}).get("features", [])) for v in (live.get("ero_days") or {}).values())
    n_mpd = len((live.get("mpd_active") or {}).get("features", []))
    n_alt = len((live.get("hydro_alerts") or {}).get("features", []))
    print(f"  [OK] live_layers_snapshot.json ({p_live.stat().st_size / 1024:.1f} KB | ERO={n_ero} MPD={n_mpd} Alerts={n_alt})")


def export_all(max_bench_mb: float = 18.0, skip_replay: bool = False) -> None:
    import metwatch_web as mw

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_OUT.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 1. Extract HTML_PAGE with static mode enabled
    html = mw.HTML_PAGE
    inject_flag = "<script>window.__STATIC_MODE__ = true;</script>\n</head>"
    if "</head>" in html and "window.__STATIC_MODE__ = true" not in html:
        html = html.replace("</head>", inject_flag, 1)
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"  [OK] docs/index.html ({len(html) / 1024:.1f} KB)")

    # 2. Export Days 1-5 AI ERO payload
    ero_src = BENCH_DIR / "ai_ero_latest.json"
    if ero_src.exists():
        shutil.copy2(ero_src, DATA_DIR / "ai_ero_latest.json")
        print(f"  [OK] ai_ero_latest.json ({ero_src.stat().st_size / 1024:.1f} KB)")

    # 3. Export latest 12-Member TLE payload
    tle_payload = mw._load_tle_from_disk()
    if tle_payload:
        p_tle = DATA_DIR / "tle_latest.json"
        p_tle.write_text(json.dumps(tle_payload), encoding="utf-8")
        print(f"  [OK] tle_latest.json ({p_tle.stat().st_size / 1024:.1f} KB)")

    # 4. Export FF.W Verification Scorecard
    verif_src = BENCH_DIR / "tle_verification_summary.json"
    if verif_src.exists():
        shutil.copy2(verif_src, DATA_DIR / "tle_verification_summary.json")
        print(f"  [OK] tle_verification_summary.json ({verif_src.stat().st_size / 1024:.1f} KB)")

    # 5. Live NWS / WPC Days 1-5 ERO / Active MPD Snapshot
    try:
        export_live_snapshot()
    except Exception as exc:
        print(f"  [WARN] Could not snapshot live NWS/WPC layers: {exc}")

    # 6. Export Replay Benchmarks (preserves existing docs/data/benchmarks when run on CI)
    if not skip_replay:
        bfiles = mw.list_benchmark_files()
        if bfiles:
            exported_index = []
            for entry in bfiles:
                fname = entry.get("file") or entry.get("filename") or entry.get("name")
                if not fname:
                    continue
                src_p = BENCH_DIR / fname
                if not src_p.exists():
                    continue
                size_mb = src_p.stat().st_size / (1024.0 * 1024.0)
                if size_mb > max_bench_mb:
                    print(f"  [SKIP] {fname} ({size_mb:.1f} MB > {max_bench_mb:.0f} MB)")
                    continue
                try:
                    gj = mw.enrich_replay_geojson_with_stage2(mw.load_benchmark_geojson(fname))
                    out_p = BENCH_OUT / fname
                    out_p.write_text(json.dumps(gj), encoding="utf-8")
                    exported_index.append(entry)
                except Exception as exc:
                    print(f"  [WARN] Skipping {fname}: {exc}")
            if exported_index:
                (DATA_DIR / "benchmarks_index.json").write_text(json.dumps(exported_index, indent=2), encoding="utf-8")
                print(f"  [OK] Exported {len(exported_index)} replay benchmark GeoJSONs to docs/data/benchmarks/")
        else:
            print("  [INFO] No local source benchmark GeoJSONs found; preserving existing docs/data/benchmarks/.")

    total_mb = sum(p.stat().st_size for p in DOCS_DIR.rglob("*") if p.is_file()) / (1024.0 * 1024.0)
    print(f"\n[DONE] GitHub Pages bundle ready at {DOCS_DIR} ({total_mb:.2f} MB total).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-only", action="store_true")
    ap.add_argument("--no-replay", action="store_true")
    args = ap.parse_args()
    if args.live_only:
        export_live_snapshot()
    else:
        export_all(skip_replay=args.no_replay)
