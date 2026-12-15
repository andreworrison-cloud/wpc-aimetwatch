"""
backfill_wpc_gaps.py
Recovers any WPC MPDs dropped by IEM across mpd_benchmark_full_YYYY.geojson files
by fetching official WPC text + LAT...LON polygons directly from wpc.ncep.noaa.gov,
scoring them with mpd_benchmark.py's exact FFW + PARDIG + WeatherNext 3 pipeline,
and merging them cleanly into the year's CSV, GeoJSON, and UFVS summary JSON.
"""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from shapely.geometry import Polygon, shape

import mpd_benchmark as mb

BENCH_DIR = Path("benchmark_results")
CACHE_DIR = BENCH_DIR / ".cache"
HEADERS = {"User-Agent": "(WPC-MetWatch-Benchmark, weather.gov)"}
MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def resolve_valid_dt(ref_dt: datetime, dd: int, hh: int, mm: int) -> datetime:
    cands = []
    for dm in (-1, 0, 1):
        y, m = ref_dt.year, ref_dt.month + dm
        if m < 1:
            y, m = y - 1, 12
        elif m > 12:
            y, m = y + 1, 1
        try:
            cands.append(datetime(y, m, dd, hh, mm, tzinfo=timezone.utc))
        except ValueError:
            continue
    return min(cands, key=lambda dt: abs((dt - ref_dt).total_seconds()))


def parse_wpc_mpd_from_web(year: int, num: int) -> Optional[Dict[str, Any]]:
    url = f"https://www.wpc.ncep.noaa.gov/metwatch/metwatch_mpd_multi.php?md={num:04d}&yr={year}"
    r = requests.get(url, headers=HEADERS, timeout=25)
    if not r.ok:
        return None
    pre = re.search(r"<pre[^>]*>(.*?)</pre>", r.text, flags=re.I | re.S)
    if not pre:
        return None
    body = html.unescape(re.sub(r"<[^>]+>", "", pre.group(1)))

    # Parse polygon from LAT...LON block
    m_ll = re.search(r"LAT\.\.\.LON\s+([\d\s]+)", body, flags=re.I)
    if not m_ll:
        return None
    coords = []
    for tok in m_ll.group(1).split():
        if len(tok) == 8 and tok.isdigit():
            lat = int(tok[:4]) / 100.0
            lon_raw = int(tok[4:]) / 100.0
            lon = -(100.0 + lon_raw) if (lat >= 50.5 or lon_raw < 62.0) else -lon_raw
            coords.append((lon, lat))
    if len(coords) < 3:
        return None
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    geom = Polygon(coords)
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None

    # Parse calendar date & Valid DDHHMMZ - DDHHMMZ
    m_dt = re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})\s+(\d{4})\b", body, re.I)
    m_val = re.search(r"Valid\s+(\d{2})(\d{2})(\d{2})Z\s*-\s*(\d{2})(\d{2})(\d{2})Z", body, re.I)
    if not m_dt or not m_val:
        return None
    ref_dt = datetime(int(m_dt.group(3)), MONTHS[m_dt.group(1).lower()], int(m_dt.group(2)), 12, 0, tzinfo=timezone.utc)
    issue_dt = resolve_valid_dt(ref_dt, int(m_val.group(1)), int(m_val.group(2)), int(m_val.group(3)))
    expire_dt = resolve_valid_dt(issue_dt, int(m_val.group(4)), int(m_val.group(5)), int(m_val.group(6)))
    if expire_dt <= issue_dt:
        expire_dt = issue_dt + timedelta(hours=6)

    m_conc = re.search(r"Concerning\.\.\.([^\r\n]+)", body, re.I)
    concerning = m_conc.group(1).strip() if m_conc else ""
    cu = concerning.upper()
    ff_tag = "LIKELY" if "LIKELY" in cu else ("POSSIBLE" if "POSSIBLE" in cu else ("UNLIKELY" if "UNLIKELY" in cu else "UNSPECIFIED"))

    return {
        "year": issue_dt.year,
        "month": issue_dt.strftime("%Y-%m"),
        "season": "WARM" if 5 <= issue_dt.month <= 9 else "COOL",
        "mpd_num": f"{num:04d}",
        "issue_dt": issue_dt,
        "expire_dt": expire_dt,
        "duration_hr": round((expire_dt - issue_dt).total_seconds() / 3600.0, 2),
        "ufvs_domain": mb.assign_ufvs_domain(geom),
        "ff_tag": ff_tag,
        "concerning": concerning,
        "prod_id": f"WPC_WEB_{year}_{num:04d}",
        "centroid_lat": round(geom.centroid.y, 3),
        "centroid_lon": round(geom.centroid.x, 3),
        "geom": geom,
    }


def main():
    files = sorted(BENCH_DIR.glob("mpd_benchmark_full_*.geojson"))
    if not files:
        print("No mpd_benchmark_full_YYYY.geojson files found yet.")
        return

    ds_pardig_hist = None
    wn3_active = mb.check_wn3_allowlist_active()
    wn3_stores: Dict[int, Any] = {}

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        feats = data.get("features", [])
        if not feats:
            continue
        meta = data.get("metadata", {})
        tag = meta.get("tag", fp.stem.replace("mpd_benchmark_", ""))
        m_yr = re.search(r"(\d{4})", fp.stem)
        yr = int(m_yr.group(1)) if m_yr else int(feats[0]["properties"]["year"])

        existing_nums = {
            int(str(f["properties"]["mpd_num"]))
            for f in feats
            if str(f["properties"].get("mpd_num", "")).isdigit()
        }
        if not existing_nums:
            continue
        max_num = max(existing_nums)
        gaps = sorted(set(range(1, max_num + 1)) - existing_nums)
        print(f"=== {tag} ({len(existing_nums)} MPDs, max={max_num}, gaps={len(gaps)}) ===")
        if not gaps:
            continue

        recovered: List[Dict[str, Any]] = []
        for g in gaps:
            rec = parse_wpc_mpd_from_web(yr, g)
            if rec is None:
                print(f"   #{g:04d}: not available / no valid polygon on WPC")
            else:
                print(f"   #{g:04d}: recovered from WPC ({rec['issue_dt'].strftime('%Y-%m-%d %H:%MZ')} | {rec['ufvs_domain']})")
                recovered.append(rec)

        if not recovered:
            continue

        # Load cached FFWs for the recovered dates' year & PARDIG archive lazily
        yr_start = datetime(yr, 1, 1, 0, 0, tzinfo=timezone.utc)
        yr_end = min(datetime(yr, 12, 31, 23, 59, tzinfo=timezone.utc), datetime.now(timezone.utc))
        ffws = mb.fetch_historical_ffws(yr_start, yr_end, CACHE_DIR)

        if yr <= 2025 and ds_pardig_hist is None:
            ds_pardig_hist = mb.open_pardig_archive_2016_2025()
        if wn3_active and yr in (2024, 2025) and yr not in wn3_stores:
            wn3_stores[yr] = mb.open_wn3_yearly_archive(yr)

        rows = [f["properties"] for f in feats]
        geom_by_key = {(int(f["properties"]["year"]), str(f["properties"]["mpd_num"]).zfill(4)): shape(f["geometry"]) for f in feats}

        for rec in recovered:
            ffw_stats = mb.score_ffws_for_mpd(ffws, rec)
            p_stats = mb.score_pardig_for_mpd(ds_pardig_hist, rec)
            row: Dict[str, Any] = {
                "year": rec["year"],
                "month": rec["month"],
                "season": rec["season"],
                "mpd_num": rec["mpd_num"],
                "issue_utc": rec["issue_dt"].strftime("%Y-%m-%dT%H:%MZ"),
                "expire_utc": rec["expire_dt"].strftime("%Y-%m-%dT%H:%MZ"),
                "duration_hr": rec["duration_hr"],
                "ufvs_domain": rec["ufvs_domain"],
                "ff_tag": rec["ff_tag"],
                "prod_id": rec["prod_id"],
                "centroid_lat": rec["centroid_lat"],
                "centroid_lon": rec["centroid_lon"],
                **ffw_stats,
                **p_stats,
            }
            for prefix, lag_h in [("wn3_sci", 0), ("wn3_ops", 8)]:
                w_res = None
                if wn3_active:
                    try:
                        w_res = mb.score_weathernext3_regime(wn3_stores, wn3_active, rec, min_lag_hours=lag_h)
                    except Exception:
                        w_res = None
                for k in ("init_utc", "lead_span", "3hr_max_mean_in", "3hr_max_p50_in", "3hr_max_p75_in", "3hr_max_p90_in", "tot_max_mean_in", "tot_max_p90_in"):
                    row[f"{prefix}_{k}"] = w_res.get(k) if w_res else None

            rows.append(row)
            geom_by_key[(int(row["year"]), str(row["mpd_num"]).zfill(4))] = rec["geom"]
            print(f"      -> Scored #{rec['mpd_num']}: {row['ffw_max_tier']} (FFW={row['ffw_issued_count']}) | PARDIG 3h={row.get('pardig_peak_3hr_in')}\"")

        rows.sort(key=lambda r: (str(r.get("issue_utc") or ""), str(r.get("mpd_num") or "")))
        mb.save_outputs(BENCH_DIR, tag, rows, geom_by_key, meta)
        print(f"   Updated {tag}: now {len(rows)} MPDs.\n")


if __name__ == "__main__":
    main()
