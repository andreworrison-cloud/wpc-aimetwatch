"""
build_wpc_web_year.py
Builds a complete full_YYYY benchmark archive directly from WPC's web archive
(for years predating IEM's Sep 2017 MPD ingest, such as 2016) and scores each MPD
directly with PARDIG-NRT (2016-2025 Zarr) and v5 addsvs=yes FFW lifecycles.

Usage:
  1. Safe while another job is running:
       python build_wpc_web_year.py --year 2016 --fetch-only
  2. Once Window 1 finishes, score & write benchmark_results/mpd_benchmark_full_2016.*:
       python build_wpc_web_year.py --year 2016
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from shapely.geometry import Polygon, mapping, shape

import mpd_benchmark as mb
import rescore_ffw_v5 as v5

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


def fetch_parse_wpc_mpd(year: int, num: int) -> Tuple[int, str, Optional[Dict[str, Any]]]:
    """Returns (num, status, parsed_dict_or_None). Status: OK | NOT_FOUND | NO_GEOM | PARSE_ERR."""
    url = f"https://www.wpc.ncep.noaa.gov/metwatch/metwatch_mpd_multi.php?md={num:04d}&yr={year}"
    text = None
    for attempt in range(1, 4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.ok:
                text = r.text
                break
        except Exception:
            if attempt == 3:
                return num, "HTTP_ERR", None
            time.sleep(1.5 * attempt)
    if not text:
        return num, "NOT_FOUND", None

    pre = re.search(r"<pre[^>]*>(.*?)</pre>", text, flags=re.I | re.S)
    if not pre:
        return num, "NOT_FOUND", None
    body = html.unescape(re.sub(r"<[^>]+>", "", pre.group(1)))
    if "Mesoscale Precipitation Discussion" not in body and "LAT...LON" not in body.upper():
        return num, "NOT_FOUND", None

    m_ll = re.search(r"LAT\.\.\.LON\s+([\d\s]+)", body, flags=re.I)
    if not m_ll:
        return num, "NO_GEOM", None
    coords = []
    for tok in m_ll.group(1).split():
        if len(tok) == 8 and tok.isdigit():
            lat = int(tok[:4]) / 100.0
            lon_raw = int(tok[4:]) / 100.0
            lon = -(100.0 + lon_raw) if (lat >= 50.5 or lon_raw < 62.0) else -lon_raw
            coords.append((lon, lat))
    if len(coords) < 3:
        return num, "NO_GEOM", None
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    geom = Polygon(coords)
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return num, "NO_GEOM", None

    m_dt = re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})\s+(\d{4})\b", body, re.I)
    m_val = re.search(r"Valid\s+(\d{2})(\d{2})(\d{2})Z\s*-\s*(\d{2})(\d{2})(\d{2})Z", body, re.I)
    if not m_dt or not m_val:
        return num, "PARSE_ERR", None

    ref_dt = datetime(int(m_dt.group(3)), MONTHS[m_dt.group(1).lower()], int(m_dt.group(2)), 12, 0, tzinfo=timezone.utc)
    issue_dt = resolve_valid_dt(ref_dt, int(m_val.group(1)), int(m_val.group(2)), int(m_val.group(3)))
    expire_dt = resolve_valid_dt(issue_dt, int(m_val.group(4)), int(m_val.group(5)), int(m_val.group(6)))
    if expire_dt <= issue_dt:
        expire_dt = issue_dt + timedelta(hours=6)

    m_conc = re.search(r"Concerning\.\.\.([^\r\n]+)", body, re.I)
    concerning = m_conc.group(1).strip() if m_conc else ""
    cu = concerning.upper()
    ff_tag = "LIKELY" if "LIKELY" in cu else ("POSSIBLE" if "POSSIBLE" in cu else ("UNLIKELY" if "UNLIKELY" in cu else "UNSPECIFIED"))

    rec = {
        "year": year,
        "month": issue_dt.strftime("%Y-%m"),
        "season": "WARM" if 5 <= issue_dt.month <= 9 else "COOL",
        "mpd_num": f"{num:04d}",
        "issue_utc": issue_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "expire_utc": expire_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "duration_hr": round((expire_dt - issue_dt).total_seconds() / 3600.0, 2),
        "ufvs_domain": mb.assign_ufvs_domain(geom),
        "ff_tag": ff_tag,
        "concerning": concerning,
        "prod_id": f"WPC_WEB_{year}_{num:04d}",
        "centroid_lat": round(geom.centroid.y, 3),
        "centroid_lon": round(geom.centroid.x, 3),
        "geometry": mapping(geom),
    }
    return num, "OK", rec


def fetch_full_year_from_wpc(year: int, workers: int = 6, force: bool = False) -> List[Dict[str, Any]]:
    cache_file = CACHE_DIR / f"wpc_web_{year}.json"
    if cache_file.exists() and not force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        print(f"Loaded {len(cached)} cached WPC web MPDs from {cache_file}")
        return cached

    print(f"=== Fetching {year} MPDs directly from WPC web archive (workers={workers}) ===")
    records: List[Dict[str, Any]] = []
    anomalies: List[Tuple[int, str]] = []
    batch_size = 50
    start_num = 1
    consecutive_empty_batches = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        while start_num <= 2500:
            nums = list(range(start_num, start_num + batch_size))
            results = list(ex.map(lambda n: fetch_parse_wpc_mpd(year, n), nums))
            batch_ok = 0
            for num, status, rec in results:
                if status == "OK" and rec is not None:
                    records.append(rec)
                    batch_ok += 1
                elif status != "NOT_FOUND":
                    anomalies.append((num, status))
            print(f"   Checked #{nums[0]:04d}..#{nums[-1]:04d} -> {batch_ok:2d} valid (running total: {len(records)})")
            if batch_ok == 0:
                consecutive_empty_batches += 1
                if consecutive_empty_batches >= 1 and len(records) > 0:
                    break
            else:
                consecutive_empty_batches = 0
            start_num += batch_size

    records.sort(key=lambda r: int(r["mpd_num"]))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(records), encoding="utf-8")

    nums_found = {int(r["mpd_num"]) for r in records}
    mx = max(nums_found) if nums_found else 0
    missing = sorted(set(range(1, mx + 1)) - nums_found)
    print(f"\nCached {len(records)} WPC web MPDs for {year} (max=#{mx:04d}, date span {records[0]['issue_utc'][:10]} to {records[-1]['issue_utc'][:10]})")
    if missing:
        print(f"   Missing numbers 1..{mx} ({len(missing)}): {missing[:20]}")
    if anomalies:
        print(f"   Parse/geom anomalies ({len(anomalies)}): {anomalies[:15]}")
    return records


def score_and_save_year(year: int, records: List[Dict[str, Any]], min_overlap_pct: float = 0.0) -> None:
    if not records:
        raise SystemExit(f"No WPC web records found for {year}.")
    tag = f"full_{year}"
    start_dt = datetime(year, 1, 1, 0, 0, tzinfo=timezone.utc)
    end_dt = datetime(year, 12, 31, 23, 59, tzinfo=timezone.utc)

    print(f"\n=== Scoring {tag} ({len(records)} MPDs) with PARDIG-NRT + v5 FFW Lifecycles ===")
    events, actions = v5.fetch_ffw_lifecycles_svs(start_dt, end_dt, CACHE_DIR)
    print(f"1. Loaded {len(events)} unique {year} FFW events ({len(actions)} NEW/EXT/UPG actions).")

    ds_pardig = mb.open_pardig_archive_2016_2025()
    reusable_pardig = mb.load_reusable_pardig_cache(BENCH_DIR)
    print("2. Opened PARDIG-NRT 2016-2025 Zarr archive.")

    rows: List[Dict[str, Any]] = []
    geom_by_key: Dict[Tuple[int, str], Any] = {}
    meta = {
        "start_utc": start_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "end_utc": end_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "source": "WPC_WEB_ARCHIVE",
        "ffw_schema": "v5_addsvs_lifecycle",
        "ffw_min_overlap_pct": min_overlap_pct,
        "wn3_active": False,
    }

    for idx, rec in enumerate(records, start=1):
        geom = shape(rec["geometry"])
        t0 = mb.parse_utc(rec["issue_utc"])
        t1 = mb.parse_utc(rec["expire_utc"])
        if not t0 or not t1:
            continue
        key = (year, rec["mpd_num"])
        geom_by_key[key] = geom

        ffw_stats = v5.score_mpd_v5(events, actions, geom, t0, t1, min_overlap_pct=min_overlap_pct)
        if key in reusable_pardig:
            p_stats = reusable_pardig[key]
        else:
            p_stats = mb.score_pardig_for_mpd(
                ds_pardig,
                {"year": year, "issue_dt": t0, "expire_dt": t1, "geom": geom},
            )

        row = {
            "year": year,
            "month": rec["month"],
            "season": rec["season"],
            "mpd_num": rec["mpd_num"],
            "issue_utc": rec["issue_utc"],
            "expire_utc": rec["expire_utc"],
            "duration_hr": rec["duration_hr"],
            "ufvs_domain": rec["ufvs_domain"],
            "ff_tag": rec["ff_tag"],
            "prod_id": rec["prod_id"],
            "centroid_lat": rec["centroid_lat"],
            "centroid_lon": rec["centroid_lon"],
            **ffw_stats,
            **p_stats,
        }
        rows.append(row)

        if idx % 50 == 0 or idx == len(records):
            print(
                f"   [{idx:04d}/{len(records):04d}] {row['month']} MPD {row['mpd_num']} | "
                f"{row['ufvs_domain']:22s} | {row['lead_bucket']:22s} | {row['ffw_max_tier']:12s} | "
                f"PARDIG 3h={row.get('pardig_peak_3hr_in')}\""
            )
            mb.save_outputs(BENCH_DIR, tag, rows, geom_by_key, meta)

    rows.sort(key=lambda r: (str(r.get("issue_utc") or ""), str(r.get("mpd_num") or "")))
    csv_p, gj_p, _ = mb.save_outputs(BENCH_DIR, tag, rows, geom_by_key, meta)
    hits = sum(int(r.get("ffw_verified") or 0) for r in rows)
    ffes = sum(1 for r in rows if r.get("ffw_max_tier") == "EMERGENCY")
    print(f"\nCompleted {tag}: {len(rows)} MPDs | v5 Hit={100*hits/len(rows):.1f}% ({hits}/{len(rows)}) | FFE MPDs={ffes}")
    print(f"Saved: {csv_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full_YYYY benchmark directly from WPC web archive (v5 schema)")
    parser.add_argument("--year", type=int, required=True, help="Target year (e.g. 2016)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent WPC web fetch threads (default 6)")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch & cache WPC web MPDs into .cache/")
    parser.add_argument("--force-fetch", action="store_true", help="Ignore cached wpc_web_YYYY.json and re-fetch")
    parser.add_argument("--min-overlap-pct", type=float, default=0.0, help="Min %% FFW overlap (default 0.0 = >0%% area)")
    args = parser.parse_args()

    records = fetch_full_year_from_wpc(args.year, workers=args.workers, force=args.force_fetch)
    if args.fetch_only:
        print("Fetch-only complete. Run without --fetch-only once Window 1 finishes to score and save.")
        return
    score_and_save_year(args.year, records, min_overlap_pct=args.min_overlap_pct)


if __name__ == "__main__":
    main()
