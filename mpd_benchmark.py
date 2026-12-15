"""
mpd_benchmark.py (v4)
All-Season WPC MPD Verification Benchmark (2016-2026):
  - Full-year support via --full-year YYYY (or custom --start / --end)
  - Mutually exclusive NWS FFW IBW tiers: BASE, CONSIDERABLE, EMERGENCY (FFE)
  - Lead-time & event-continuity metrics:
      * ffw_preexisting_count, ffw_prior_3h_count
      * first_new_ffw_lead_min, first_high_ffw_lead_min, lead_bucket
      * prior_mpd_overlap_num, mpd_event_role (PROACTIVE_INITIAL / REACTIVE_LATE / ONGOING_FOLLOWUP)
  - Preserves WPC_WEB_* gap MPDs already backfilled into full_YYYY GeoJSONs
  - Automatic reuse of already-scored PARDIG rows from existing CSVs
  - Auto-scores WeatherNext 3 (2024-2026) once allowlisted
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import obstore
import requests
import shapefile
import xarray as xr
import zarr
from shapely.geometry import Point, box, mapping, shape

try:
    from shapely import contains_xy as _shapely_contains_xy
except ImportError:
    _shapely_contains_xy = None

HEADERS = {"User-Agent": "(WPC-MetWatch-Benchmark, weather.gov)"}
IEM_MPD_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/wpc_mpd.py"
IEM_WWA_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py"

UFVS_DOMAINS = [
    {"id": "west-coast", "label": "West Coast", "west": -125.0, "east": -117.0, "south": 32.0, "north": 49.0},
    {"id": "southwest", "label": "Southwest", "west": -117.0, "east": -104.0, "south": 28.0, "north": 42.0},
    {"id": "interior-mountain-west", "label": "Interior Mountain West", "west": -117.0, "east": -104.0, "south": 42.0, "north": 49.0},
    {"id": "northern-plains", "label": "Northern Plains", "west": -104.0, "east": -85.0, "south": 38.0, "north": 49.0},
    {"id": "southern-plains", "label": "Southern Plains", "west": -104.0, "east": -90.0, "south": 24.0, "north": 38.0},
    {"id": "southeast", "label": "Southeast", "west": -90.0, "east": -75.0, "south": 24.0, "north": 38.0},
    {"id": "northeast", "label": "Northeast", "west": -85.0, "east": -66.0, "south": 38.0, "north": 49.0},
]
UFVS_BOXES = [(d["label"], box(d["west"], d["south"], d["east"], d["north"])) for d in UFVS_DOMAINS]


def parse_utc(val: Any) -> Optional[datetime]:
    if not val:
        return None
    s = str(val).strip()
    if s.isdigit():
        if len(s) == 12:
            return datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        if len(s) == 14:
            return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def month_slices(start_dt: datetime, end_dt: datetime) -> List[Tuple[datetime, datetime]]:
    slices: List[Tuple[datetime, datetime]] = []
    cur = start_dt
    while cur < end_dt:
        nxt_year = cur.year + (1 if cur.month == 12 else 0)
        nxt_month = 1 if cur.month == 12 else cur.month + 1
        month_end = datetime(nxt_year, nxt_month, 1, tzinfo=timezone.utc)
        seg_end = min(end_dt, month_end)
        slices.append((cur, seg_end))
        cur = seg_end
    return slices


def read_zip_shapefile(zip_bytes: bytes) -> List[Tuple[Any, Dict[str, Any]]]:
    buf = io.BytesIO(zip_bytes)
    if not zipfile.is_zipfile(buf):
        return []
    with zipfile.ZipFile(buf) as zf:
        names = zf.namelist()
        shp_name = next((n for n in names if n.lower().endswith(".shp")), None)
        dbf_name = next((n for n in names if n.lower().endswith(".dbf")), None)
        if not shp_name or not dbf_name:
            return []
        sf = shapefile.Reader(shp=io.BytesIO(zf.read(shp_name)), dbf=io.BytesIO(zf.read(dbf_name)))
    fields = [f[0] for f in sf.fields[1:]]
    out = []
    for sr in sf.iterShapeRecords():
        if not sr.shape or sr.shape.shapeType == shapefile.NULL:
            continue
        geom = shape(sr.shape.__geo_interface__)
        if geom.is_empty:
            continue
        raw_p = sr.record.as_dict() if hasattr(sr.record, "as_dict") else dict(zip(fields, sr.record))
        out.append((geom, {str(k).upper(): v for k, v in raw_p.items()}))
    return out


def assign_ufvs_domain(geom) -> str:
    c = geom.centroid
    for label, dom_box in UFVS_BOXES:
        if dom_box.covers(c):
            return label
    best_label, best_area = "Other / OCONUS", 0.0
    for label, dom_box in UFVS_BOXES:
        inter = geom.intersection(dom_box)
        if not inter.is_empty and inter.area > best_area:
            best_area = inter.area
            best_label = label
    return best_label


def _cached_iem_zip(cache_path: Path, url: str, params: Dict[str, Any]) -> bytes:
    if cache_path.exists() and cache_path.stat().st_size > 100:
        return cache_path.read_bytes()
    for attempt in range(1, 4):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=90)
            resp.raise_for_status()
            if zipfile.is_zipfile(io.BytesIO(resp.content)):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(resp.content)
                return resp.content
            return b""
        except Exception:
            if attempt == 3:
                return b""
            time.sleep(2 * attempt)
    return b""


def load_preserved_web_mpds(out_dir: Path, tag: str) -> List[Dict[str, Any]]:
    """Preserves any WPC_WEB_* gap MPDs previously recovered by backfill_wpc_gaps.py."""
    fp = out_dir / f"mpd_benchmark_{tag}.geojson"
    if not fp.exists():
        return []
    recovered: List[Dict[str, Any]] = []
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        for feat in data.get("features", []):
            p = feat.get("properties") or {}
            if not str(p.get("prod_id") or "").startswith("WPC_WEB_"):
                continue
            issue_dt = parse_utc(p.get("issue_utc"))
            expire_dt = parse_utc(p.get("expire_utc"))
            geom_raw = feat.get("geometry")
            if not issue_dt or not expire_dt or not geom_raw:
                continue
            geom = shape(geom_raw)
            if geom.is_empty:
                continue
            recovered.append({
                "year": int(p.get("year") or issue_dt.year),
                "month": issue_dt.strftime("%Y-%m"),
                "season": "WARM" if 5 <= issue_dt.month <= 9 else "COOL",
                "mpd_num": str(p.get("mpd_num")).zfill(4),
                "issue_dt": issue_dt,
                "expire_dt": expire_dt,
                "duration_hr": round((expire_dt - issue_dt).total_seconds() / 3600.0, 2),
                "ufvs_domain": p.get("ufvs_domain") or assign_ufvs_domain(geom),
                "ff_tag": p.get("ff_tag") or "UNSPECIFIED",
                "concerning": "",
                "prod_id": str(p["prod_id"]),
                "centroid_lat": round(geom.centroid.y, 3),
                "centroid_lon": round(geom.centroid.x, 3),
                "geom": geom,
            })
    except Exception:
        return []
    return recovered


def fetch_historical_mpds(start_dt: datetime, end_dt: datetime, cache_dir: Path, extra_mpds: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = list(extra_mpds or [])
    for seg_s, seg_e in month_slices(start_dt, end_dt):
        sts = seg_s.strftime("%Y-%m-%dT%H:%MZ")
        ets = seg_e.strftime("%Y-%m-%dT%H:%MZ")
        cname = f"mpd_{seg_s.strftime('%Y%m%d%H%M')}_{seg_e.strftime('%Y%m%d%H%M')}.zip"
        raw = _cached_iem_zip(cache_dir / cname, IEM_MPD_URL, {"sts": sts, "ets": ets})
        for geom, p in read_zip_shapefile(raw):
            issue_dt = parse_utc(p.get("ISSUE") or p.get("UTC_ISSUE") or p.get("VALID"))
            expire_dt = parse_utc(p.get("EXPIRE") or p.get("UTC_EXPIRE"))
            if not issue_dt:
                continue
            if not expire_dt or expire_dt <= issue_dt:
                expire_dt = issue_dt + timedelta(hours=6)

            mpd_num = str(p.get("NUM") or p.get("MPD_NUM") or "UNK").zfill(4)
            concerning = str(p.get("CONCERNING") or p.get("CONCERN") or "").strip()
            cu = concerning.upper()
            ff_tag = "LIKELY" if "LIKELY" in cu else ("POSSIBLE" if "POSSIBLE" in cu else ("UNLIKELY" if "UNLIKELY" in cu else "UNSPECIFIED"))
            season = "WARM" if 5 <= issue_dt.month <= 9 else "COOL"

            records.append({
                "year": issue_dt.year,
                "month": issue_dt.strftime("%Y-%m"),
                "season": season,
                "mpd_num": mpd_num,
                "issue_dt": issue_dt,
                "expire_dt": expire_dt,
                "duration_hr": round((expire_dt - issue_dt).total_seconds() / 3600.0, 2),
                "ufvs_domain": assign_ufvs_domain(geom),
                "ff_tag": ff_tag,
                "concerning": concerning,
                "prod_id": str(p.get("PROD_ID") or ""),
                "centroid_lat": round(geom.centroid.y, 3),
                "centroid_lon": round(geom.centroid.x, 3),
                "geom": geom,
            })

    dedup: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for rec in records:
        key = (rec["year"], rec["mpd_num"])
        prev = dedup.get(key)
        if prev is None or (rec["prod_id"], rec["issue_dt"]) >= (prev["prod_id"], prev["issue_dt"]):
            dedup[key] = rec
    return sorted(dedup.values(), key=lambda r: r["issue_dt"])


def fetch_historical_ffws(start_dt: datetime, end_dt: datetime, cache_dir: Path) -> List[Dict[str, Any]]:
    # Include 6h lookback before start_dt for New Year's preexisting FFWs without busting monthly cache ZIPs
    ffw_start = start_dt - timedelta(hours=6)
    ffw_end = end_dt + timedelta(hours=6)
    seen: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for seg_s, seg_e in month_slices(ffw_start, ffw_end):
        sts = seg_s.strftime("%Y-%m-%dT%H:%MZ")
        ets = seg_e.strftime("%Y-%m-%dT%H:%MZ")
        cname = f"ffw_{seg_s.strftime('%Y%m%d%H%M')}_{seg_e.strftime('%Y%m%d%H%M')}.zip"
        params = {
            "accept": "shapefile",
            "sts": sts,
            "ets": ets,
            "limit1": "yes",
            "limitps": "yes",
            "phenomena": "FF",
            "significance": "W",
        }
        raw = _cached_iem_zip(cache_dir / cname, IEM_WWA_URL, params)
        for geom, p in read_zip_shapefile(raw):
            issued = parse_utc(p.get("ISSUED") or p.get("UTC_ISSUE"))
            expired = parse_utc(p.get("EXPIRED") or p.get("UTC_EXPIRE"))
            if not issued:
                continue
            if not expired:
                expired = issued + timedelta(hours=3)
            wfo = str(p.get("WFO") or "")
            evid = str(p.get("EVENTID") or p.get("ETN") or "")
            dmg = str(p.get("DAMAGTAG") or p.get("DAMAGE_TAG") or "").upper()
            is_emerg_raw = p.get("IS_EMERG")
            is_emerg = (
                str(is_emerg_raw).strip().lower() in ("1", "true", "t", "yes")
                or "CATASTROPHIC" in dmg
            )
            is_consid = (not is_emerg) and ("CONSIDERABLE" in dmg)
            key = (wfo, evid, issued.strftime("%Y%m%d%H%M"))
            if key not in seen:
                seen[key] = {
                    "wfo": wfo,
                    "eventid": evid,
                    "issued": issued,
                    "expired": expired,
                    "is_emerg": is_emerg,
                    "is_consid": is_consid,
                    "bounds": geom.bounds,
                    "geom": geom,
                }
    return list(seen.values())


def score_ffws_for_mpd(ffws: List[Dict[str, Any]], rec: Dict[str, Any], buffer_deg: float = 0.0) -> Dict[str, Any]:
    """Computes FFW severity tiers plus preexisting FFW counts and exact lead times (min)."""
    geom = rec["geom"].buffer(buffer_deg) if buffer_deg > 0 else rec["geom"]
    m_minx, m_miny, m_maxx, m_maxy = geom.bounds
    t0, t1 = rec["issue_dt"], rec["expire_dt"]
    t_pre3 = t0 - timedelta(hours=3)

    issued_hits = active_hits = base_hits = consid_hits = emerg_hits = 0
    preexisting_hits = prior_3h_hits = 0
    new_leads_min: List[float] = []
    high_leads_min: List[float] = []
    wfos = set()

    for f in ffws:
        if f["expired"] < t_pre3 or f["issued"] > t1:
            continue
        f_minx, f_miny, f_maxx, f_maxy = f["bounds"]
        if f_maxx < m_minx or f_minx > m_maxx or f_maxy < m_miny or f_miny > m_maxy:
            continue
        if not geom.intersects(f["geom"]):
            continue

        if f["issued"] < t0 and f["expired"] > t0:
            preexisting_hits += 1
        if t_pre3 <= f["issued"] < t0:
            prior_3h_hits += 1
        if f["expired"] >= t0 and f["issued"] <= t1:
            active_hits += 1
        if t0 <= f["issued"] <= t1:
            issued_hits += 1
            lead_min = (f["issued"] - t0).total_seconds() / 60.0
            new_leads_min.append(lead_min)
            if f["is_emerg"]:
                emerg_hits += 1
                high_leads_min.append(lead_min)
            elif f["is_consid"]:
                consid_hits += 1
                high_leads_min.append(lead_min)
            else:
                base_hits += 1
            if f["wfo"]:
                wfos.add(f["wfo"])

    if emerg_hits > 0:
        max_tier = "EMERGENCY"
    elif consid_hits > 0:
        max_tier = "CONSIDERABLE"
    elif base_hits > 0:
        max_tier = "BASE"
    else:
        max_tier = "NONE"

    first_new_lead = round(min(new_leads_min), 1) if new_leads_min else None
    first_high_lead = round(min(high_leads_min), 1) if high_leads_min else None

    if preexisting_hits > 0:
        lead_bucket = "PREEXISTING_ACTIVE"
    elif first_new_lead is None:
        lead_bucket = "NO_FFW"
    elif first_new_lead < 60.0:
        lead_bucket = "0_TO_60M"
    elif first_new_lead < 180.0:
        lead_bucket = "1_TO_3H"
    else:
        lead_bucket = "GE_3H"

    return {
        "ffw_issued_count": issued_hits,
        "ffw_active_overlap": active_hits,
        "ffw_verified": 1 if issued_hits >= 1 else 0,
        "ffw_base_count": base_hits,
        "ffw_considerable_count": consid_hits,
        "ffw_emergency_count": emerg_hits,
        "ffw_max_tier": max_tier,
        "ffw_preexisting_count": preexisting_hits,
        "ffw_prior_3h_count": prior_3h_hits,
        "first_new_ffw_lead_min": first_new_lead,
        "first_high_ffw_lead_min": first_high_lead,
        "lead_bucket": lead_bucket,
        "ffw_wfos": ",".join(sorted(wfos)),
    }


def annotate_event_roles(rows: List[Dict[str, Any]], geom_by_key: Dict[Tuple[int, str], Any]) -> None:
    """
    Tags every MPD chronologically with prior_mpd_overlap_num and mpd_event_role:
      - ONGOING_FOLLOWUP  : overlaps (>=15% area) a prior MPD active or expired within 2h
      - REACTIVE_LATE     : no prior overlapping MPD, but >=1 FFW already active at issuance
      - PROACTIVE_INITIAL : no prior overlapping MPD and 0 FFWs active at issuance
    """
    ordered = sorted(rows, key=lambda r: (str(r.get("issue_utc") or ""), str(r.get("mpd_num") or "")))
    recent: List[Tuple[datetime, datetime, str, Any, Tuple[float, float, float, float]]] = []

    for r in ordered:
        t0 = parse_utc(r.get("issue_utc"))
        t1 = parse_utc(r.get("expire_utc"))
        key = (int(r["year"]), str(r["mpd_num"]).zfill(4))
        geom = geom_by_key.get(key)
        prior_num = ""

        if t0 and geom is not None and not geom.is_empty:
            minx, miny, maxx, maxy = geom.bounds
            cutoff = t0 - timedelta(hours=2)
            # Prune expired MPDs older than 2h before current issuance
            recent = [item for item in recent if item[1] >= cutoff]

            for p_issue, p_expire, p_num, p_geom, (px0, py0, px1, py1) in reversed(recent):
                if p_issue >= t0:
                    continue
                if px1 < minx or px0 > maxx or py1 < miny or py0 > maxy:
                    continue
                try:
                    inter = geom.intersection(p_geom)
                    min_area = min(geom.area, p_geom.area)
                    if min_area > 0 and (inter.area / min_area) >= 0.15:
                        prior_num = p_num
                        break
                except Exception:
                    continue

            recent.append((t0, t1 or (t0 + timedelta(hours=6)), str(r["mpd_num"]).zfill(4), geom, geom.bounds))

        pre_cnt = int(float(r.get("ffw_preexisting_count") or 0))
        r["prior_mpd_overlap_num"] = prior_num
        if prior_num:
            r["mpd_event_role"] = "ONGOING_FOLLOWUP"
        elif pre_cnt > 0:
            r["mpd_event_role"] = "REACTIVE_LATE"
        else:
            r["mpd_event_role"] = "PROACTIVE_INITIAL"


def load_reusable_pardig_cache(out_dir: Path) -> Dict[Tuple[int, str], Dict[str, Any]]:
    cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for fp in sorted(out_dir.glob("mpd_benchmark_*.csv")):
        try:
            with fp.open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    frames = r.get("pardig_frames")
                    p3 = r.get("pardig_peak_3hr_in")
                    if not frames or int(float(frames)) <= 0 or p3 in (None, "", "None"):
                        continue
                    key = (int(r["year"]), str(r["mpd_num"]).zfill(4))
                    if key not in cache:
                        cache[key] = {
                            "pardig_frames": int(float(r["pardig_frames"])),
                            "pardig_cells": int(float(r.get("pardig_cells") or 1)),
                            "pardig_peak_1hr_in": round(float(r["pardig_peak_1hr_in"]), 2),
                            "pardig_peak_3hr_in": round(float(r["pardig_peak_3hr_in"]), 2),
                            "pardig_total_max_in": round(float(r["pardig_total_max_in"]), 2),
                            "pardig_total_mean_in": round(float(r["pardig_total_mean_in"]), 2),
                            "pardig_frac_ge_1in_pct": round(float(r["pardig_frac_ge_1in_pct"]), 1),
                            "pardig_frac_ge_2in_pct": round(float(r["pardig_frac_ge_2in_pct"]), 1),
                        }
        except Exception:
            continue
    return cache


def build_polygon_mask(geom, lats: np.ndarray, lons_360: np.ndarray) -> np.ndarray:
    lons_180 = (lons_360 + 180.0) % 360.0 - 180.0
    lon2d, lat2d = np.meshgrid(lons_180, lats)
    if _shapely_contains_xy is not None:
        mask = _shapely_contains_xy(geom, lon2d, lat2d)
    else:
        mask = np.zeros(lon2d.shape, dtype=bool)
        for i in range(lon2d.shape[0]):
            for j in range(lon2d.shape[1]):
                if geom.contains(Point(float(lon2d[i, j]), float(lat2d[i, j]))):
                    mask[i, j] = True
    if not np.any(mask):
        c = geom.centroid
        dist2 = (lat2d - c.y) ** 2 + (lon2d - c.x) ** 2
        mask[np.unravel_index(int(np.argmin(dist2)), dist2.shape)] = True
    return mask


def open_pardig_archive_2016_2025() -> xr.Dataset:
    store = obstore.store.GCSStore(
        bucket="pardig_1",
        prefix="NRT/zarr/2016_to_2025/predictions.zarr",
        skip_signature=True,
    )
    return xr.open_zarr(zarr.storage.ObjectStore(store), chunks={})


def _fetch_single_pardig_2026_frame(
    ts: datetime, lat_lo: float, lat_hi: float, lon_min_360: float, lon_max_360: float
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    prefix = f"NRT/zarr/2026_to_present/{ts.strftime('%Y%m%dT%H%M%S')}/predictions.zarr"
    try:
        st = obstore.store.GCSStore(bucket="pardig_1", prefix=prefix, skip_signature=True)
        ds = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
        lat_desc = bool(ds["latitude"][0] > ds["latitude"][-1])
        lat_slice = slice(lat_hi, lat_lo) if lat_desc else slice(lat_lo, lat_hi)
        sub = ds["precipitation"].sel(latitude=lat_slice, longitude=slice(lon_min_360, lon_max_360)).load()
        return sub.values, sub["latitude"].values, sub["longitude"].values
    except Exception:
        return None


def score_pardig_for_mpd(
    ds_pardig_hist: Optional[xr.Dataset], rec: Dict[str, Any], buffer_deg: float = 0.0
) -> Dict[str, Any]:
    geom = rec["geom"].buffer(buffer_deg) if buffer_deg > 0 else rec["geom"]
    minx, miny, maxx, maxy = geom.bounds
    lon_min_360, lon_max_360 = (minx - 0.15) % 360.0, (maxx + 0.15) % 360.0
    lat_lo, lat_hi = miny - 0.15, maxy + 0.15

    if rec["year"] <= 2025 and ds_pardig_hist is not None:
        lat_desc = bool(ds_pardig_hist["latitude"][0] > ds_pardig_hist["latitude"][-1])
        lat_slice = slice(lat_hi, lat_lo) if lat_desc else slice(lat_lo, lat_hi)
        t0 = np.datetime64(rec["issue_dt"].replace(tzinfo=None))
        t1 = np.datetime64(rec["expire_dt"].replace(tzinfo=None))
        sub = ds_pardig_hist["precipitation"].sel(
            time=slice(t0, t1), latitude=lat_slice, longitude=slice(lon_min_360, lon_max_360)
        ).load()
        if sub.sizes.get("time", 0) == 0:
            return {"pardig_frames": 0}
        arr_raw = sub.values
        lats, lons = sub["latitude"].values, sub["longitude"].values
    else:
        cur = rec["issue_dt"].replace(minute=(rec["issue_dt"].minute // 15) * 15, second=0, microsecond=0)
        stamps: List[datetime] = []
        while cur <= rec["expire_dt"]:
            stamps.append(cur)
            cur += timedelta(minutes=15)
        frames = []
        lats = lons = None
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(lambda ts: _fetch_single_pardig_2026_frame(ts, lat_lo, lat_hi, lon_min_360, lon_max_360), stamps):
                if res is not None:
                    vals, lats, lons = res
                    frames.append(vals)
        if not frames or lats is None or lons is None:
            return {"pardig_frames": 0}
        arr_raw = np.stack(frames, axis=0)

    mask = build_polygon_mask(geom, lats, lons)
    step_in = np.where(mask[None, :, :], arr_raw * 0.25 * 39.3701, np.nan)
    n_t = step_in.shape[0]
    total_vals = np.nansum(step_in, axis=0)[mask]

    def max_rolling(k: int) -> float:
        if n_t < k:
            return float(np.nanmax(total_vals))
        best = 0.0
        for i in range(n_t - k + 1):
            w = np.nansum(step_in[i : i + k], axis=0)[mask]
            if w.size:
                best = max(best, float(np.nanmax(w)))
        return best

    return {
        "pardig_frames": n_t,
        "pardig_cells": int(np.sum(mask)),
        "pardig_peak_1hr_in": round(max_rolling(4), 2),
        "pardig_peak_3hr_in": round(max_rolling(12), 2),
        "pardig_total_max_in": round(float(np.nanmax(total_vals)), 2),
        "pardig_total_mean_in": round(float(np.nanmean(total_vals)), 2),
        "pardig_frac_ge_1in_pct": round(100.0 * float(np.mean(total_vals >= 1.0)), 1),
        "pardig_frac_ge_2in_pct": round(100.0 * float(np.mean(total_vals >= 2.0)), 1),
    }


def check_wn3_allowlist_active() -> bool:
    try:
        st = obstore.store.GCSStore(bucket="weathernext3_statistics_spatial", prefix="weathernext_3_0_0_statistics/zarr")
        st.list_with_delimiter()
        return True
    except Exception:
        return False


def open_wn3_yearly_archive(year: int) -> Optional[xr.Dataset]:
    if year not in (2024, 2025):
        return None
    try:
        st = obstore.store.GCSStore(
            bucket="weathernext3_statistics_spatial",
            prefix=f"weathernext_3_0_0_statistics/zarr/{year}/6hr_inits.zarr",
        )
        obstore.head(st, "zarr.json")
        return xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
    except Exception:
        return None


def score_weathernext3_regime(
    wn3_stores: Dict[int, Optional[xr.Dataset]],
    wn3_active: bool,
    rec: Dict[str, Any],
    min_lag_hours: int,
    buffer_deg: float = 0.0,
) -> Optional[Dict[str, Any]]:
    if not wn3_active or rec["year"] < 2024:
        return None

    target_init = rec["issue_dt"] - timedelta(hours=min_lag_hours)
    if rec["year"] >= 2026:
        init_dt = target_init.replace(minute=0, second=0, microsecond=0)
        prefix = f"weathernext_3_0_0_statistics/zarr/2026_to_present/{init_dt.strftime('%Y%m%d_%H')}hr_01_preds/predictions.zarr"
        st = obstore.store.GCSStore(bucket="weathernext3_statistics_spatial", prefix=prefix)
        obstore.head(st, "zarr.json")
        ds_wn3 = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
        single_init_store = True
    else:
        ds_wn3 = wn3_stores.get(rec["year"])
        if ds_wn3 is None:
            return None
        init_dt = target_init.replace(hour=(target_init.hour // 6) * 6, minute=0, second=0, microsecond=0)
        single_init_store = False

    start_lead = max(1, int(np.floor((rec["issue_dt"] - init_dt).total_seconds() / 3600.0)) + 1)
    end_lead = max(start_lead, int(np.ceil((rec["expire_dt"] - init_dt).total_seconds() / 3600.0)))

    geom = rec["geom"].buffer(buffer_deg) if buffer_deg > 0 else rec["geom"]
    minx, miny, maxx, maxy = geom.bounds
    lon_min_360, lon_max_360 = (minx - 0.15) % 360.0, (maxx + 0.15) % 360.0

    lat_c = "lat" if "lat" in ds_wn3.coords else "latitude"
    lon_c = "lon" if "lon" in ds_wn3.coords else "longitude"
    lat_desc = bool(ds_wn3[lat_c][0] > ds_wn3[lat_c][-1])
    lat_slice = slice(maxy + 0.15, miny - 0.15) if lat_desc else slice(miny - 0.15, maxy + 0.15)

    base = "experimental_tp_1hr" if "experimental_tp_1hr_p90" in ds_wn3.data_vars else "total_precipitation_1hr"
    vars_needed = [f"{base}_mean", f"{base}_p50", f"{base}_p75", f"{base}_p90"]

    if single_init_store:
        sub = ds_wn3[vars_needed].sel({lat_c: lat_slice, lon_c: slice(lon_min_360, lon_max_360)})
    else:
        time_c = "init_time" if "init_time" in ds_wn3.coords else "time"
        init_np = np.datetime64(init_dt.replace(tzinfo=None))
        sub = ds_wn3[vars_needed].sel(
            {time_c: init_np, lat_c: lat_slice, lon_c: slice(lon_min_360, lon_max_360)},
            method="nearest",
        )

    sub = sub.isel(lead_time=slice(start_lead - 1, end_lead)).load()
    mask = build_polygon_mask(geom, sub[lat_c].values, sub[lon_c].values)

    m2in = 39.3701
    out: Dict[str, Any] = {"init_utc": init_dt.strftime("%Y-%m-%dT%H:00Z"), "lead_span": f"+{start_lead}h..+{end_lead}h"}
    for stat in ("mean", "p50", "p75", "p90"):
        arr = np.where(mask[None, :, :], sub[f"{base}_{stat}"].values * m2in, np.nan)
        tot_vals = np.nansum(arr, axis=0)[mask]
        r3 = max(float(np.nanmax(np.nansum(arr[i : i + 3], axis=0)[mask])) for i in range(arr.shape[0] - 2)) if arr.shape[0] >= 3 else float(np.nanmax(tot_vals))
        out[f"3hr_max_{stat}_in"] = round(r3, 2)
        out[f"tot_max_{stat}_in"] = round(float(np.nanmax(tot_vals)), 2)
    return out


def summarize_by_ufvs(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["ufvs_domain"]].append(r)

    summary: Dict[str, Any] = {}
    for dom in [d["label"] for d in UFVS_DOMAINS] + ["Other / OCONUS"]:
        grp = grouped.get(dom, [])
        if not grp:
            continue
        p3 = [float(r["pardig_peak_3hr_in"]) for r in grp if r.get("pardig_peak_3hr_in") not in (None, "", "None")]
        ffw_ver = [int(r["ffw_verified"]) for r in grp if r.get("ffw_verified") not in (None, "")]
        pro_leads = [
            float(r["first_new_ffw_lead_min"])
            for r in grp
            if r.get("mpd_event_role") == "PROACTIVE_INITIAL"
            and r.get("first_new_ffw_lead_min") not in (None, "", "None")
        ]
        summary[dom] = {
            "mpd_count": len(grp),
            "warm_count": sum(1 for r in grp if r.get("season") == "WARM"),
            "cool_count": sum(1 for r in grp if r.get("season") == "COOL"),
            "proactive_initial": sum(1 for r in grp if r.get("mpd_event_role") == "PROACTIVE_INITIAL"),
            "reactive_late": sum(1 for r in grp if r.get("mpd_event_role") == "REACTIVE_LATE"),
            "ongoing_followup": sum(1 for r in grp if r.get("mpd_event_role") == "ONGOING_FOLLOWUP"),
            "ffw_hit_rate_pct": round(100.0 * float(np.mean(ffw_ver)), 1) if ffw_ver else None,
            "proactive_median_lead_min": round(float(np.median(pro_leads)), 1) if pro_leads else None,
            "proactive_ge_3h_pct": round(100.0 * float(np.mean([v >= 180.0 for v in pro_leads])), 1) if pro_leads else None,
            "tier_base_mpds": sum(1 for r in grp if r.get("ffw_max_tier") == "BASE"),
            "tier_consid_mpds": sum(1 for r in grp if r.get("ffw_max_tier") == "CONSIDERABLE"),
            "tier_ffe_mpds": sum(1 for r in grp if r.get("ffw_max_tier") == "EMERGENCY"),
            "ffw_total_issued": sum(int(r.get("ffw_issued_count") or 0) for r in grp),
            "ffw_considerable_total": sum(int(r.get("ffw_considerable_count") or 0) for r in grp),
            "ffw_emergency_total": sum(int(r.get("ffw_emergency_count") or 0) for r in grp),
            "pardig_mean_peak_3hr_in": round(float(np.mean(p3)), 2) if p3 else None,
            "pardig_max_peak_3hr_in": round(float(np.max(p3)), 2) if p3 else None,
        }
    return summary


def save_outputs(out_dir: Path, tag: str, rows: List[Dict[str, Any]], geom_by_key: Dict[Tuple[int, str], Any], meta: Dict[str, Any]):
    annotate_event_roles(rows, geom_by_key)
    csv_path = out_dir / f"mpd_benchmark_{tag}.csv"
    geojson_path = out_dir / f"mpd_benchmark_{tag}.geojson"
    summary_path = out_dir / f"ufvs_summary_{tag}.json"

    if rows:
        fieldnames: List[str] = []
        seen_cols = set()
        for r in rows:
            for k in r.keys():
                if k not in seen_cols:
                    seen_cols.add(k)
                    fieldnames.append(k)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    features = [
        {"type": "Feature", "geometry": mapping(geom_by_key[(int(r["year"]), str(r["mpd_num"]).zfill(4))]), "properties": r}
        for r in rows
        if (int(r["year"]), str(r["mpd_num"]).zfill(4)) in geom_by_key
    ]
    ufvs_summary = summarize_by_ufvs(rows)
    geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "metadata": {**meta, "tag": tag, "mpd_count": len(rows), "ufvs_summary": ufvs_summary}, "features": features}),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(ufvs_summary, indent=2), encoding="utf-8")
    return csv_path, geojson_path, summary_path


def main():
    parser = argparse.ArgumentParser(description="All-Season WPC MPD Benchmark (2016-2026)")
    parser.add_argument("--full-year", type=int, default=0, help="Shortcut: run full calendar year YYYY as tag full_YYYY")
    parser.add_argument("--start", default="2024-09-26T00:00Z", help="Start UTC (ISO-8601)")
    parser.add_argument("--end", default="2024-09-28T23:59Z", help="End UTC (ISO-8601)")
    parser.add_argument("--tag", default="", help="Friendly tag for output files")
    parser.add_argument("--limit", type=int, default=0, help="Optional max MPDs (0 = all)")
    parser.add_argument("--buffer-deg", type=float, default=0.0, help="Optional neighborhood buffer in degrees")
    parser.add_argument("--resume", action="store_true", help="Resume v4 rows already scored in existing CSV for this tag")
    parser.add_argument("--no-reuse", action="store_true", help="Disable reusing PARDIG scores from other CSVs")
    parser.add_argument("--out-dir", default="benchmark_results", help="Output directory")
    args = parser.parse_args()

    if args.full_year:
        yr = args.full_year
        now_utc = datetime.now(timezone.utc)
        start_dt = datetime(yr, 1, 1, 0, 0, tzinfo=timezone.utc)
        year_end = datetime(yr, 12, 31, 23, 59, tzinfo=timezone.utc)
        end_dt = min(year_end, now_utc.replace(minute=0, second=0, microsecond=0))
        args.start = start_dt.strftime("%Y-%m-%dT%H:%MZ")
        args.end = end_dt.strftime("%Y-%m-%dT%H:%MZ")
        tag = args.tag.strip() or f"full_{yr}"
    else:
        start_dt, end_dt = parse_utc(args.start), parse_utc(args.end)
        if not start_dt or not end_dt:
            raise SystemExit("Invalid --start or --end ISO-8601 UTC timestamp.")
        tag = args.tag.strip() or f"{args.start[:10]}_to_{args.end[:10]}"

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / ".cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Benchmark [{tag}] ({args.start} -> {args.end}) ===")
    preserved = load_preserved_web_mpds(out_dir, tag)
    mpds = fetch_historical_mpds(start_dt, end_dt, cache_dir, extra_mpds=preserved)
    if args.limit > 0:
        mpds = mpds[: args.limit]
    print(f"1. Loaded {len(mpds)} deduplicated WPC MPDs (preserved {len(preserved)} WPC-web backfills).")
    if not mpds:
        return

    ffws = fetch_historical_ffws(start_dt, end_dt, cache_dir)
    print(f"2. Loaded {len(ffws)} storm-based NWS Flash Flood Warnings (FF.W).")

    reusable_pardig = {} if (args.no_reuse or args.buffer_deg > 0) else load_reusable_pardig_cache(out_dir)
    if reusable_pardig:
        print(f"3. Found {len(reusable_pardig)} cached PARDIG MPD scores in {out_dir}/.")

    years_present = sorted({m["year"] for m in mpds})
    need_pardig_stream = any((m["year"], m["mpd_num"]) not in reusable_pardig for m in mpds)
    ds_pardig_hist = open_pardig_archive_2016_2025() if (need_pardig_stream and any(y <= 2025 for y in years_present)) else None

    wn3_active = check_wn3_allowlist_active()
    wn3_stores: Dict[int, Optional[xr.Dataset]] = {yr: open_wn3_yearly_archive(yr) for yr in years_present if wn3_active and yr in (2024, 2025)}
    print(f"4. WeatherNext 3 allowlist: {'ACTIVE' if wn3_active else 'PENDING (PARDIG + FFW + Lead-Time)'}")

    geom_by_key = {(m["year"], m["mpd_num"]): m["geom"] for m in mpds}
    existing_rows: Dict[Tuple[int, str], Dict[str, Any]] = {}
    csv_existing = out_dir / f"mpd_benchmark_{tag}.csv"
    if args.resume and csv_existing.exists():
        with csv_existing.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("mpd_event_role"):
                    existing_rows[(int(r["year"]), str(r["mpd_num"]).zfill(4))] = r
        print(f"   Resuming {tag}: {len(existing_rows)} v4 MPDs already complete.")

    meta = {"start_utc": args.start, "end_utc": args.end, "buffer_deg": args.buffer_deg, "wn3_active": wn3_active}
    rows: List[Dict[str, Any]] = []
    reused_n = 0

    for idx, rec in enumerate(mpds, start=1):
        key = (rec["year"], rec["mpd_num"])
        if key in existing_rows and not wn3_active:
            rows.append(existing_rows[key])
            continue

        ffw_stats = score_ffws_for_mpd(ffws, rec, buffer_deg=args.buffer_deg)
        if key in reusable_pardig:
            p_stats = reusable_pardig[key]
            reused_n += 1
        else:
            p_stats = score_pardig_for_mpd(ds_pardig_hist, rec, buffer_deg=args.buffer_deg)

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
                    w_res = score_weathernext3_regime(wn3_stores, wn3_active, rec, min_lag_hours=lag_h, buffer_deg=args.buffer_deg)
                except Exception:
                    w_res = None
            for k in ("init_utc", "lead_span", "3hr_max_mean_in", "3hr_max_p50_in", "3hr_max_p75_in", "3hr_max_p90_in", "tot_max_mean_in", "tot_max_p90_in"):
                row[f"{prefix}_{k}"] = w_res.get(k) if w_res else None

        rows.append(row)
        if idx % 50 == 0 or idx == len(mpds):
            print(
                f"   [{idx:04d}/{len(mpds):04d}] {rec['month']} MPD {rec['mpd_num']} | {rec['ufvs_domain']:22s} | "
                f"{row['lead_bucket']:18s} | {row['ffw_max_tier']:12s}"
            )
            if not (key in reusable_pardig):
                save_outputs(out_dir, tag, rows, geom_by_key, meta)

    csv_path, geojson_path, summary_path = save_outputs(out_dir, tag, rows, geom_by_key, meta)
    ufvs_summary = summarize_by_ufvs(rows)
    print(f"\nCompleted {tag}: {len(rows)} MPDs ({reused_n} PARDIG reused from cache)")
    print(f"{'UFVS Domain':23s} | {'N':>4s} | {'Init/Late/Fup':>13s} | {'Hit%':>6s} | {'MedLead':>7s} | {'>=3h':>5s} | {'FFE':>3s}")
    print("-" * 78)
    for dom, s in ufvs_summary.items():
        ilf = f"{s['proactive_initial']}/{s['reactive_late']}/{s['ongoing_followup']}"
        ml = f"{s['proactive_median_lead_min']:.0f}m" if s["proactive_median_lead_min"] is not None else "--"
        g3 = f"{s['proactive_ge_3h_pct']:.0f}%" if s["proactive_ge_3h_pct"] is not None else "--"
        print(
            f"{dom:23s} | {s['mpd_count']:4d} | {ilf:>13s} | {str(s['ffw_hit_rate_pct'])+'%':>6s} | "
            f"{ml:>7s} | {g3:>5s} | {s['tier_ffe_mpds']:3d}"
        )
    print(f"Saved: {csv_path}\n")


if __name__ == "__main__":
    main()
