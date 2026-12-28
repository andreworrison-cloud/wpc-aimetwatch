"""
export_gh_pages.py -- Packages WPC MetWatch + Days 1-5 AI ERO + Replay for GitHub Pages (docs/)
--live-only runs completely standalone using only `requests` + stdlib (safe for fast CI runners).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
DOCS_DIR = ROOT / "docs"
DATA_DIR = DOCS_DIR / "data"
BENCH_OUT = DATA_DIR / "benchmarks"

WPC_DASHBOARD_URL = "https://andreworrison-cloud.github.io/wpc-hydro-dashboard/wpc_data.geojson"
WPC_MAPSERVER_BASE = "https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer"
NWS_ALERTS_URL = (
    "https://api.weather.gov/alerts/active?status=actual&event="
    "Flash%20Flood%20Warning,Flood%20Warning,Flood%20Advisory,Flood%20Watch,Flash%20Flood%20Watch"
)
HEADERS = {
    "User-Agent": "WPC-AIMetWatch-Pilot/1.0 (github.com/andreworrison-cloud/wpc-aimetwatch)",
    "Accept": "application/geo+json, application/json",
}


def export_live_snapshot() -> None:
    import requests

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p_live = DATA_DIR / "live_layers_snapshot.json"
    prev: Dict[str, Any] = {}
    if p_live.exists():
        try:
            prev = json.loads(p_live.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    now_utc = datetime.now(timezone.utc)
    out: Dict[str, Any] = {
        "updated_utc": now_utc.strftime("%b %d, %H%MZ"),
        "snapshot_exported_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ero_day1": prev.get("ero_day1", {"type": "FeatureCollection", "features": []}),
        "ero_days": prev.get("ero_days", {str(d): {"type": "FeatureCollection", "features": []} for d in range(1, 6)}),
        "mpd_active": prev.get("mpd_active", {"type": "FeatureCollection", "features": []}),
        "hydro_alerts": prev.get("hydro_alerts", {"type": "FeatureCollection", "features": []}),
        "lightningcast": prev.get("lightningcast", {"ok": False, "valid_utc": "", "feature_count": 0, "geojson": {"type": "FeatureCollection", "features": []}}),
    }

    sess = requests.Session()
    sess.headers.update(HEADERS)

    # 1. Active WPC MPDs + Day 1 ERO from WPC Dashboard GeoJSON (if URL present)
    if WPC_DASHBOARD_URL.startswith("http"):
        try:
            r = sess.get(f"{WPC_DASHBOARD_URL}?t={int(time.time())}", timeout=15)
            if r.ok:
                feats = r.json().get("features", [])
                ero_feats = [f for f in feats if (f.get("properties") or {}).get("dataType") == "ERO"]
                mpd_feats = []
                for f in feats:
                    p = f.get("properties") or {}
                    if p.get("dataType") != "MPD":
                        continue
                    vend = p.get("valid_end_utc")
                    if vend:
                        try:
                            if datetime.fromisoformat(vend.replace("Z", "+00:00")) <= now_utc:
                                continue
                        except Exception:
                            pass
                    mpd_feats.append(f)
                out["mpd_active"] = {"type": "FeatureCollection", "features": mpd_feats}
                if ero_feats:
                    out["ero_day1"] = {"type": "FeatureCollection", "features": ero_feats}
        except Exception as exc:
            print(f"  [WARN] WPC dashboard fetch skipped: {exc}")

    # 2. Official WPC Days 1-5 ERO (MapServer layers 0..4)
    def _pull_ero_day(day_num: int):
        lyr = day_num - 1
        try:
            r = sess.get(
                f"{WPC_MAPSERVER_BASE}/{lyr}/query",
                params={
                    "where": "1=1",
                    "outFields": "outlook,valid_time,issue_time,start_time,end_time",
                    "outSR": "4326",
                    "f": "geojson",
                    "t": int(time.time()),
                },
                timeout=15,
            )
            if r.ok:
                gj = r.json()
                if isinstance(gj, dict) and isinstance(gj.get("features"), list):
                    return day_num, gj
        except Exception:
            pass
        return day_num, None

    ero_days: Dict[str, Any] = {str(d): {"type": "FeatureCollection", "features": []} for d in range(1, 6)}
    with ThreadPoolExecutor(max_workers=5) as ex:
        for dnum, gj in ex.map(_pull_ero_day, range(1, 6)):
            if gj is not None:
                ero_days[str(dnum)] = gj
    out["ero_days"] = ero_days
    if ero_days["1"].get("features"):
        out["ero_day1"] = ero_days["1"]

    # 3. Active NWS Hydro Alerts via api.weather.gov (CORS & runner friendly)
    try:
        r_nws = sess.get(NWS_ALERTS_URL, timeout=18)
        if r_nws.ok:
            raw_feats = r_nws.json().get("features", [])
            norm_feats = []
            for f in raw_feats:
                if not f or not f.get("geometry"):
                    continue
                p = f.get("properties") or {}
                ev = p.get("event") or p.get("prod_type")
                if not ev:
                    continue
                norm_feats.append({
                    "type": "Feature",
                    "geometry": f["geometry"],
                    "properties": {
                        "prod_type": ev,
                        "wfo": re.sub(r"^NWS\s+", "", str(p.get("senderName") or p.get("wfo") or "NWS"), flags=re.I),
                        "expiration": p.get("expires") or p.get("expiration") or "",
                        "url": p.get("@id") or p.get("url") or "",
                    },
                })
            out["hydro_alerts"] = {"type": "FeatureCollection", "features": norm_feats}
    except Exception as exc:
        print(f"  [WARN] NWS hydro alerts fetch skipped: {exc}")


    # 4. ABI Parallax-Aligned GOES-West / GOES-East LightningCast v2 Mosaic (15-min live refresh)
    try:
        import lightningcast_mosaic as _lcm
        r_lc = _lcm.fetch_lightningcast_v2(None)
        if r_lc.get("ok"):
            out["lightningcast"] = {
                "ok": True,
                "valid_utc": r_lc.get("valid_utc") or next(iter((r_lc.get("timestamps") or {}).values()), ""),
                "seam_lon": r_lc.get("seam_lon"),
                "feature_count": int(r_lc.get("feature_count", 0)),
                "geojson": r_lc.get("geojson") or {"type": "FeatureCollection", "features": []},
            }
    except Exception as exc:
        print(f"  [WARN] LightningCast live snapshot skipped: {exc}")

    p_live.write_text(json.dumps(out), encoding="utf-8")
    n_ero = sum(len((v or {}).get("features", [])) for v in (out.get("ero_days") or {}).values())
    n_mpd = len((out.get("mpd_active") or {}).get("features", []))
    n_alt = len((out.get("hydro_alerts") or {}).get("features", []))
    n_lc = len(((out.get("lightningcast") or {}).get("geojson") or {}).get("features", []))
    lc_ts = (out.get("lightningcast") or {}).get("valid_utc") or "NA"
    print(f"  [OK] live_layers_snapshot.json ({p_live.stat().st_size / 1024:.1f} KB | ERO={n_ero} MPD={n_mpd} Alerts={n_alt} LC={n_lc}@{lc_ts})")


def export_tle_only() -> None:
    """Publish only a newly generated public TLE snapshot, not ancillary feeds."""
    src = BENCH_DIR / "tle_recommender_latest.json"
    payload = json.loads(src.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    generated = datetime.fromisoformat(payload["generated_utc"].replace("Z", "+00:00"))
    base = datetime.fromisoformat(payload["base_hour_utc"].replace("Z", "+00:00"))
    if payload.get("backfill") or not 0 <= (now - generated).total_seconds() <= 1800:
        raise ValueError("Refusing historical or stale TLE as a new live publication")
    if not 0 <= (now - base).total_seconds() <= 7200:
        raise ValueError("TLE base hour not current")
    from datetime import timedelta
    if set(payload["windows"]) != {"ACT_NOW_0_6H", "PRE_STAGE_6_12H"}:
        raise ValueError("Missing TLE forecast window")
    if (payload.get("feeds") or {}).get("wn3_active"):
        raise ValueError("Restricted WeatherNext 3 is not permitted in the public TLE")
    for key, offset in (("ACT_NOW_0_6H", 0), ("PRE_STAGE_6_12H", 6)):
        win = payload["windows"][key]
        start = datetime.fromisoformat(win["valid_start_utc"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(win["valid_end_utc"].replace("Z", "+00:00"))
        if start != base + timedelta(hours=offset) or end != start + timedelta(hours=6):
            raise ValueError(f"Invalid TLE valid interval: {key}")
        if not 0 <= win["n_hrrr"] <= 6 or not 0 <= win["n_rrfs"] <= 6 or win.get("n_wn3", 0) or win["n_members"] != win["n_hrrr"] + win["n_rrfs"]:
            raise ValueError(f"Invalid public TLE member denominator: {key}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / "tle_latest.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(dest)
    print(f"  [OK] TLE-only export: {payload['base_hour_utc']} generated {payload['generated_utc']}", flush=True)


def export_all(max_bench_mb: float = 18.0, skip_replay: bool = False) -> None:
    import metwatch_web as mw

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_OUT.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    html = mw.HTML_PAGE
    # Inject BOTH static flags right after <head> so they execute before every script
    flag_tag = "<script>window.__STATIC_MODE__ = true; window.__IS_STATIC_MODE__ = true;</script>"
    html = re.sub(r"<script>\s*window\.__STATIC_MODE__\s*=\s*true;\s*</script>\s*", "", html)
    if flag_tag not in html:
        html = re.sub(r"(<head[^>]*>)", r"\1\n" + flag_tag, html, count=1, flags=re.I)
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"  [OK] docs/index.html ({len(html) / 1024:.1f} KB)")

    ero_src = BENCH_DIR / "ai_ero_latest.json"
    if ero_src.exists():
        shutil.copy2(ero_src, DATA_DIR / "ai_ero_latest.json")
        print(f"  [OK] ai_ero_latest.json ({ero_src.stat().st_size / 1024:.1f} KB)")

    tle_tracked = BENCH_DIR / "tle_recommender_latest.json"
    tle_payload = json.loads(tle_tracked.read_text(encoding="utf-8")) if tle_tracked.exists() else mw._load_tle_from_disk()
    if tle_payload:
        p_tle = DATA_DIR / "tle_latest.json"
        p_tle.write_text(json.dumps(tle_payload), encoding="utf-8")
        print(f"  [OK] tle_latest.json ({p_tle.stat().st_size / 1024:.1f} KB)")

    for aux_name in ("tle_verification_summary.json", "ml_drift_summary.json"):
        aux_src = BENCH_DIR / aux_name
        if aux_src.exists():
            shutil.copy2(aux_src, DATA_DIR / aux_name)
            print(f"  [OK] {aux_name} ({aux_src.stat().st_size / 1024:.1f} KB)")

    try:
        export_live_snapshot()
    except Exception as exc:
        print(f"  [WARN] Live snapshot warning: {exc}")

    if not skip_replay:
        bfiles = mw.list_benchmark_files()
        if bfiles:
            exported_index = []
            for entry in bfiles:
                fname = entry.get("file") or entry.get("filename") or entry.get("name")
                if not fname:
                    continue
                src_p = BENCH_DIR / fname
                if not src_p.exists() or (src_p.stat().st_size / (1024.0 * 1024.0)) > max_bench_mb:
                    continue
                try:
                    gj = mw.enrich_replay_geojson_with_stage2(mw.load_benchmark_geojson(fname))
                    (BENCH_OUT / fname).write_text(json.dumps(gj), encoding="utf-8")
                    exported_index.append(entry)
                except Exception as exc:
                    print(f"  [WARN] Skipping {fname}: {exc}")
            if exported_index:
                (DATA_DIR / "benchmarks_index.json").write_text(json.dumps(exported_index, indent=2), encoding="utf-8")
                print(f"  [OK] Exported {len(exported_index)} replay files.")

    total_mb = sum(p.stat().st_size for p in DOCS_DIR.rglob("*") if p.is_file()) / (1024.0 * 1024.0)
    print(f"\n[DONE] GitHub Pages bundle ready at {DOCS_DIR} ({total_mb:.2f} MB total).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tle-only", action="store_true")
    ap.add_argument("--live-only", action="store_true")
    ap.add_argument("--no-replay", action="store_true")
    args = ap.parse_args()
    if args.tle_only:
        export_tle_only()
    elif args.live_only:
        export_live_snapshot()
    else:
        export_all(skip_replay=args.no_replay)
