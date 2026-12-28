"""
tle_qpf_engine.py — Live 12-Member (6-HRRR + 6-RRFS) Time-Lagged Ensemble
QPF + WPC 5km FFG + MRMS QPE Ingestion & Stage 2 v3.0 MPD Recommender Engine.

Run standalone:  python tle_qpf_engine.py
Imported by:     metwatch_web.py (hourly background recommender worker)
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import re
import struct
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import threading as _thr_ec

# Serialize libeccodes C Flex/Bison calls process-wide across all imported helper modules
if not getattr(eccodes, "_wpc_rlock_patched", False):
    _EC_GLOBAL_RLOCK = _thr_ec.RLock()
    def _wrap_ec_fn(fn):
        def _locked(*args, **kwargs):
            with _EC_GLOBAL_RLOCK:
                return fn(*args, **kwargs)
        _locked.__name__ = getattr(fn, "__name__", "eccodes_fn")
        return _locked
    import sys as _sys_ec
    for _mod_name in ("eccodes", "gribapi", "gribapi.gribapi"):
        _m = _sys_ec.modules.get(_mod_name)
        if _m is None:
            continue
        for _attr in dir(_m):
            if _attr.startswith(("codes_", "grib_")):
                _obj = getattr(_m, _attr, None)
                if callable(_obj):
                    try:
                        setattr(_m, _attr, _wrap_ec_fn(_obj))
                    except Exception:
                        pass
    eccodes._wpc_rlock_patched = True
import numpy as np
import requests
from scipy import ndimage
from shapely.geometry import MultiPoint, Polygon, mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
BENCHMARK_DIR = ROOT / "benchmark_results"
CACHE_DIR = BENCHMARK_DIR / "tle_slice_cache"
LUT_PATH = BENCHMARK_DIR / "tle_grid_luts_v1.npz"
import os as _os_tle
_IS_CI_ENV = _os_tle.environ.get("GITHUB_ACTIONS", "").lower() == "true" or _os_tle.environ.get("METWATCH_WRITE_TRACKED", "") == "1"
LOCAL_STATE_DIR = BENCHMARK_DIR.parent / "grib_cache" / "local_state"
if not _IS_CI_ENV:
    LOCAL_STATE_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON_PATH = (BENCHMARK_DIR / "tle_recommender_latest.json") if _IS_CI_ENV else (LOCAL_STATE_DIR / "tle_recommender_latest.json")
HIST_JSONL_PATH = (BENCHMARK_DIR / "tle_recommender_history.jsonl") if _IS_CI_ENV else (LOCAL_STATE_DIR / "tle_recommender_history.jsonl")
SOIL_LUT_PATH = BENCHMARK_DIR / "tle_hrrr_soil_lut_v1.npz"
NLCD_URBAN_PATH = BENCHMARK_DIR / "tle_nlcd_urban_0p1_v1.npy"

BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HDR = {"User-Agent": "WPC-MetWatch-TLE-Engine/1.0"}
_ECCODES_LOCK = threading.Lock()

# Common 0.1-degree CONUS analysis grid (matches PARDIG 0.1-deg spatial scale)
LAT_MIN, LAT_MAX, DDEG = 24.0, 50.0, 0.1
LON_MIN, LON_MAX = -126.0, -66.0
NY = int(round((LAT_MAX - LAT_MIN) / DDEG))  # 260 rows (0 = 24.05N .. 259 = 49.95N)
NX = int(round((LON_MAX - LON_MIN) / DDEG))  # 600 cols (0 = -125.95 .. 599 = -66.05)
NCELLS = NY * NX
LAT_CENTERS = LAT_MIN + (np.arange(NY) + 0.5) * DDEG
LON_CENTERS = LON_MIN + (np.arange(NX) + 0.5) * DDEG

# Stage 2 v3.0 operational alert thresholds (%)
THR_ANY = 37.0
THR_CON = 37.0
THR_FFE = 14.0


def _http_get(url: str, timeout: int = 12, byte_range: Optional[str] = None, retries: int = 2) -> Optional[requests.Response]:
    headers = dict(HDR)
    if byte_range:
        headers["Range"] = f"bytes={byte_range}"
    for attempt in range(max(1, retries)):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code in (200, 206):
                return r
            if r.status_code in (403, 404):
                return None
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(0.5)
    return None


def _http_head_ok(url: str, timeout: int = 6) -> bool:
    try:
        r = requests.head(url, headers=HDR, timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def _decode_grib2_single(raw: bytes, need_latlon: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
    with _ECCODES_LOCK:
        gid = eccodes.codes_new_from_message(raw)
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            miss = float(eccodes.codes_get(gid, "missingValue"))
            vals = eccodes.codes_get_values(gid).astype(np.float64, copy=False)
            vals = np.where((vals == miss) | (~np.isfinite(vals)) | (vals < -1e-6) | (vals > 2000.0), np.nan, vals)
            meta: Dict[str, Any] = {
                "ni": ni,
                "nj": nj,
                "dataDate": int(eccodes.codes_get(gid, "dataDate")),
                "dataTime": int(eccodes.codes_get(gid, "dataTime")),
                "stepRange": str(eccodes.codes_get(gid, "stepRange")),
            }
            if need_latlon:
                lats = eccodes.codes_get_array(gid, "latitudes").astype(np.float64)
                lons = eccodes.codes_get_array(gid, "longitudes").astype(np.float64)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                meta["lats"] = lats
                meta["lons"] = lons
            return vals, meta
        finally:
            eccodes.codes_release(gid)


def _split_grib2_messages(buf: bytes) -> List[bytes]:
    msgs: List[bytes] = []
    pos = 0
    n = len(buf)
    while pos + 16 <= n:
        idx = buf.find(b"GRIB", pos)
        if idx < 0 or idx + 16 > n:
            break
        msg_len = int.from_bytes(buf[idx + 8 : idx + 16], "big")
        if msg_len < 16 or idx + msg_len > n:
            break
        msgs.append(buf[idx : idx + msg_len])
        pos = idx + msg_len
    return msgs


# ---------------------------------------------------------------------------
# Fast 0.1-degree CONUS Lookup Table (LUT) Builder & Bin-Averager
# ---------------------------------------------------------------------------
_LUT_MEM: Dict[str, np.ndarray] = {}


def _load_luts() -> Dict[str, np.ndarray]:
    global _LUT_MEM
    if _LUT_MEM:
        return _LUT_MEM
    if LUT_PATH.exists():
        try:
            with np.load(LUT_PATH) as z:
                _LUT_MEM = {k: z[k] for k in z.files}
        except Exception:
            _LUT_MEM = {}
    return _LUT_MEM


def _save_luts(luts: Dict[str, np.ndarray]) -> None:
    global _LUT_MEM
    _LUT_MEM = dict(luts)
    np.savez_compressed(LUT_PATH, **_LUT_MEM)


def _build_bin_lut(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Maps every native grid cell to flat 0.1-deg CONUS cell index (-1 if outside)."""
    iy = np.floor((lats - LAT_MIN) / DDEG).astype(np.int32)
    ix = np.floor((lons - LON_MIN) / DDEG).astype(np.int32)
    inside = (iy >= 0) & (iy < NY) & (ix >= 0) & (ix < NX)
    flat = np.full(lats.shape[0], -1, dtype=np.int32)
    flat[inside] = iy[inside] * NX + ix[inside]
    return flat


def _regrid_to_0p1(vals_1d: np.ndarray, lut: np.ndarray, scale: float = 1.0 / 25.4) -> np.ndarray:
    """Fast vectorized box-average onto the 260x600 0.1-deg CONUS grid."""
    ok = (lut >= 0) & np.isfinite(vals_1d)
    idx = lut[ok]
    v = vals_1d[ok] * scale
    sums = np.bincount(idx, weights=v, minlength=NCELLS)
    cnts = np.bincount(idx, minlength=NCELLS)
    out = np.full(NCELLS, np.nan, dtype=np.float32)
    m = cnts > 0
    out[m] = (sums[m] / cnts[m]).astype(np.float32)
    return out.reshape(NY, NX)


def _ensure_lut(key: str, raw_grib: bytes) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    luts = _load_luts()
    if key in luts:
        vals, meta = _decode_grib2_single(raw_grib, need_latlon=False)
        if luts[key].shape[0] == vals.shape[0]:
            return luts[key], vals, meta
    vals, meta = _decode_grib2_single(raw_grib, need_latlon=True)
    lut = _build_bin_lut(meta["lats"], meta["lons"])
    luts[key] = lut
    _save_luts(luts)
    return lut, vals, meta


# ---------------------------------------------------------------------------
# Live HRRR & RRFS Cycle Discovery + Cached Byte-Range APCP Fetching
# ---------------------------------------------------------------------------
def _model_urls(model: str, cycle_dt: datetime, fhr: int) -> Tuple[str, str]:
    ymd, hh = cycle_dt.strftime("%Y%m%d"), cycle_dt.strftime("%H")
    if model == "HRRR":
        base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf{fhr:02d}.grib2"
    else:
        base = f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{ymd}/{hh}/rrfs.t{hh}z.2dfld.3km.f{fhr:03d}.conus.grib2"
    return base, base + ".idx"


def _discover_cycles(model: str, t0_utc: datetime, max_cycles: int = 6) -> List[Dict[str, Any]]:
    """
    Finds the newest `max_cycles` cycles covering 0-6h and the newest `max_cycles`
    cycles covering 6-12h independently (prevents off-synoptic 18h runs from starving 6-12h).
    """
    candidates: List[datetime] = []
    if model == "HRRR":
        for lag in range(1, 18):
            dt = t0_utc - timedelta(hours=lag)
            if (dt.hour % 6 != 0) and (lag + 6 > 18):
                continue
            candidates.append(dt)
    else:
        # Operational RRFS: 00/06/12/18Z run to f060; 03/09/15/21Z run to f018
        for lag in range(1, 52):
            dt = t0_utc - timedelta(hours=lag)
            if dt.hour % 3 != 0:
                continue
            if (dt.hour % 6 != 0) and (lag + 6 > 18):
                continue
            candidates.append(dt)

    def _probe(dt: datetime) -> Optional[Dict[str, Any]]:
        lag_h = int((t0_utc - dt).total_seconds() // 3600)
        f_end_6 = lag_h + 6
        f_end_12 = lag_h + 12
        _, idx6 = _model_urls(model, dt, f_end_6)
        if not _http_head_ok(idx6, timeout=6):
            return None
        if (dt.hour % 6 != 0) and (f_end_12 > 18):
            has_12 = False
        else:
            _, idx12 = _model_urls(model, dt, f_end_12)
            has_12 = _http_head_ok(idx12, timeout=6)
        return {
            "model": model,
            "cycle_dt": dt,
            "cycle_id": dt.strftime("%Y%m%d%H"),
            "lag_h": lag_h,
            "covers_0_6": True,
            "covers_6_12": has_12,
            "use_0_6": False,
            "use_6_12": False,
        }

    found: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_probe, dt) for dt in candidates]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                found.append(res)

    found.sort(key=lambda x: x["cycle_dt"], reverse=True)
    c06, c612 = 0, 0
    selected: List[Dict[str, Any]] = []
    for item in found:
        keep = False
        if item["covers_0_6"] and c06 < max_cycles:
            item["use_0_6"] = True
            c06 += 1
            keep = True
        if item["covers_6_12"] and c612 < max_cycles:
            item["use_6_12"] = True
            c612 += 1
            keep = True
        if keep:
            selected.append(item)
        if c06 >= max_cycles and c612 >= max_cycles:
            break
    return selected


def _slice_cache_path(model: str, cycle_id: str, fhr: int) -> Path:
    return CACHE_DIR / f"{model}_{cycle_id}_f{fhr:03d}.npy"


def _prune_old_cache(max_age_hours: int = 36) -> None:
    cutoff = time.time() - max_age_hours * 3600
    for fp in CACHE_DIR.glob("*.npy"):
        try:
            if fp.stat().st_mtime < cutoff:
                fp.unlink(missing_ok=True)
        except Exception:
            pass


def _fetch_apcp_0p1(model: str, cycle_dt: datetime, fhr: int) -> Optional[np.ndarray]:
    """Fetches a single 1-hr incremental APCP slice via .idx byte-range, box-averages to 0.1-deg, and caches."""
    cid = cycle_dt.strftime("%Y%m%d%H")
    cp = _slice_cache_path(model, cid, fhr)
    if cp.exists():
        try:
            return np.load(cp).astype(np.float32)
        except Exception:
            cp.unlink(missing_ok=True)

    grib_url, idx_url = _model_urls(model, cycle_dt, fhr)
    ri = _http_get(idx_url, timeout=10)
    if ri is None:
        return None
    lines = ri.text.splitlines()
    pat = re.compile(rf":APCP:surface:{fhr - 1}-{fhr}\s+hour\s+acc\s+fcst:", re.I)
    hit_i = next((i for i, ln in enumerate(lines) if pat.search(ln)), None)
    if hit_i is None and fhr == 1:
        pat1 = re.compile(r":APCP:surface:0-1\s+hour\s+acc\s+fcst:", re.I)
        hit_i = next((i for i, ln in enumerate(lines) if pat1.search(ln)), None)
    if hit_i is None:
        return None

    b0 = int(lines[hit_i].split(":")[1])
    b1 = str(int(lines[hit_i + 1].split(":")[1]) - 1) if hit_i + 1 < len(lines) else ""
    rg = _http_get(grib_url, timeout=16, byte_range=f"{b0}-{b1}")
    if rg is None:
        return None

    lut_key = f"lut_{model.lower()}_3km"
    lut, vals, _ = _ensure_lut(lut_key, rg.content)
    # Clamp rare unphysical CAM spikes (>15"/hr) after mm->in conversion inside _regrid_to_0p1
    grid = _regrid_to_0p1(vals, lut, scale=1.0 / 25.4)
    grid = np.where(np.isfinite(grid), np.clip(grid, 0.0, 15.0), 0.0).astype(np.float32)
    try:
        np.save(cp, grid.astype(np.float16))
    except Exception:
        pass
    return grid


# ---------------------------------------------------------------------------
# Live WPC 5km CONUS FFG (1h, 3h, 6h) & Live MRMS Pass2 QPE (1h, 3h)
# ---------------------------------------------------------------------------
def fetch_live_wpc_ffg_0p1(target_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """Downloads WPC 5km CONUS FFG GRIB2 valid at target_utc (or latest), box-averages 1h/3h/6h to 0.1-deg, and caches."""
    r_dir = _http_get("https://ftp.wpc.ncep.noaa.gov/workoff/ffg/", timeout=12)
    if r_dir is None:
        return {"ok": False, "error": "WPC FFG directory unreachable"}
    files = sorted(set(re.findall(r'href="(5kmffg_\d{10}\.grb2)"', r_dir.text)))
    if not files:
        return {"ok": False, "error": "No 5kmffg files found"}

    if target_utc is not None:
        tgt_id = target_utc.strftime("%Y%m%d%H")
        eligible = [f for f in files if f[7:17] <= tgt_id]
        chosen = eligible[-1] if eligible else files[0]
    else:
        chosen = files[-1]

    cid = chosen[7:17]
    cp = CACHE_DIR / f"WPC_FFG_{cid}.npz"
    if cp.exists():
        try:
            z = np.load(cp)
            grids = {k: z[k].astype(np.float32) for k in z.files}
            if len(grids) >= 2:
                return {"ok": True, "filename": chosen, "cycle_id": cid, **grids}
        except Exception:
            cp.unlink(missing_ok=True)

    rf = _http_get(f"https://ftp.wpc.ncep.noaa.gov/workoff/ffg/{chosen}", timeout=18)
    if rf is None:
        return {"ok": False, "error": f"Failed to fetch {chosen}"}

    msgs = _split_grib2_messages(rf.content)
    grids: Dict[str, np.ndarray] = {}
    for msg in msgs:
        lut, vals, meta = _ensure_lut("lut_wpc_ffg_5km", msg)
        step = meta.get("stepRange", "")
        if step in ("0-1", "1"):
            grids["ffg_1h"] = _regrid_to_0p1(vals, lut, scale=1.0 / 25.4)
        elif step in ("0-3", "3"):
            grids["ffg_3h"] = _regrid_to_0p1(vals, lut, scale=1.0 / 25.4)
        elif step in ("0-6", "6"):
            grids["ffg_6h"] = _regrid_to_0p1(vals, lut, scale=1.0 / 25.4)
    if len(grids) >= 2:
        try:
            np.savez_compressed(cp, **grids)
        except Exception:
            pass
    return {"ok": len(grids) >= 2, "filename": chosen, "cycle_id": cid, **grids}


def _decode_mrms_grib2_gz(raw_gz: bytes) -> Tuple[Optional[np.ndarray], str]:
    """Decompresses an MRMS CONUS 0.01-deg .grib2.gz and block-averages to the 0.1-deg grid (inches)."""
    try:
        raw = gzip.decompress(raw_gz)
        with _ECCODES_LOCK:
            gid = eccodes.codes_new_from_message(raw)
            try:
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                if lon0 > 180.0:
                    lon0 -= 360.0
                dt_str = f"{eccodes.codes_get(gid, 'dataDate')} {int(eccodes.codes_get(gid, 'dataTime')):04d}Z"
                vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
            finally:
                eccodes.codes_release(gid)

        vals = np.where((vals < 0.0) | (vals > 1000.0) | (~np.isfinite(vals)), np.nan, vals / 25.4)
        if lat0 > 40.0:
            vals = vals[::-1, :]
            lat_south = lat0 - (nj - 1) * 0.01
        else:
            lat_south = lat0
        i0 = int(round((LAT_MIN - lat_south) / 0.01))
        j0 = int(round((LON_MIN - lon0) / 0.01))
        sub = vals[i0 : i0 + NY * 10, j0 : j0 + NX * 10]
        if sub.shape == (NY * 10, NX * 10):
            blk = sub.reshape(NY, 10, NX, 10)
            valid_m = np.isfinite(blk)
            cnt_m = np.sum(valid_m, axis=(1, 3))
            sum_m = np.sum(np.where(valid_m, blk, 0.0), axis=(1, 3))
            g01 = np.where(cnt_m > 0, sum_m / np.maximum(cnt_m, 1), 0.0).astype(np.float32)
            return g01, dt_str
    except Exception:
        pass
    return None, "Unavailable"


def _fetch_iem_mrms_1h_0p1(valid_dt: datetime) -> Tuple[Optional[np.ndarray], str]:
    """Fetches a single historical 1-hr MRMS QPE slice from IEM MTArchive (Pass2 -> RadarOnly fallback) with local caching."""
    cid = valid_dt.strftime("%Y%m%d%H")
    dt_label = valid_dt.strftime("%Y%m%d %H00Z")
    cp = CACHE_DIR / f"MRMS_1H_{cid}.npy"
    if cp.exists():
        try:
            arr = np.load(cp).astype(np.float32)
            if arr.shape == (NY, NX):
                return arr, dt_label
        except Exception:
            cp.unlink(missing_ok=True)

    y, m, d, hh = valid_dt.strftime("%Y"), valid_dt.strftime("%m"), valid_dt.strftime("%d"), valid_dt.strftime("%H")
    ymd = f"{y}{m}{d}"
    urls = [
        f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/mrms/ncep/MultiSensor_QPE_01H_Pass2/MultiSensor_QPE_01H_Pass2_00.00_{ymd}-{hh}0000.grib2.gz",
        f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/mrms/ncep/RadarOnly_QPE_01H/RadarOnly_QPE_01H_00.00_{ymd}-{hh}0000.grib2.gz",
    ]
    for url in urls:
        r = _http_get(url, timeout=20)
        if r is None or not r.content:
            continue
        g01, dt_str = _decode_mrms_grib2_gz(r.content)
        if g01 is not None:
            try:
                np.save(cp, g01)
            except Exception:
                pass
            return g01, dt_str
    return None, "Unavailable"


def fetch_live_mrms_qpe_0p1(target_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """Fetches live NCEP MRMS 01H/03H Pass2 QPE, or reconstructs historical 01H/03H at target_utc via IEM MTArchive."""
    out: Dict[str, Any] = {"ok": False}
    if target_utc is not None:
        # Match operational latency: Pass2 valid at target_utc - 1h; sum 3 consecutive 1h slices for 3h QPE
        grids_1h: List[np.ndarray] = []
        latest_lbl = "Unavailable"
        for lag_h in (1, 2, 3):
            g, lbl = _fetch_iem_mrms_1h_0p1(target_utc - timedelta(hours=lag_h))
            if g is not None:
                if lag_h == 1:
                    out["mrms_1h"] = g
                    out["mrms_1h_utc"] = lbl
                    latest_lbl = lbl
                grids_1h.append(g)
        if grids_1h:
            out["mrms_3h"] = np.sum(grids_1h, axis=0).astype(np.float32)
            out["mrms_3h_utc"] = latest_lbl if latest_lbl != "Unavailable" else (target_utc - timedelta(hours=1)).strftime("%Y%m%d %H00Z")
            out["ok"] = True
        return out

    for hrs, key in ((1, "mrms_1h"), (3, "mrms_3h")):
        url = (
            f"https://mrms.ncep.noaa.gov/data/2D/MultiSensor_QPE_{hrs:02d}H_Pass2/"
            f"MRMS_MultiSensor_QPE_{hrs:02d}H_Pass2.latest.grib2.gz"
        )
        r = _http_get(url, timeout=18)
        if r is None or not r.content:
            continue
        g01, dt_str = _decode_mrms_grib2_gz(r.content)
        if g01 is not None:
            out[key] = g01
            out[f"{key}_utc"] = dt_str
            out["ok"] = True
    return out


def _parse_iem_ts(val: str) -> Optional[datetime]:
    s = (val or "").strip().upper()
    if not s:
        return None
    if len(s) == 12 and s.isdigit():
        try:
            return datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%MZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _parse_shp_dbf_zip(raw_zip: bytes) -> List[Tuple[Any, Dict[str, str]]]:
    """Pure-Python reader for zipped ESRI Polygon shapefiles (.shp + .dbf)."""
    out: List[Tuple[Any, Dict[str, str]]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            shp_name = next((n for n in zf.namelist() if n.lower().endswith(".shp")), None)
            dbf_name = next((n for n in zf.namelist() if n.lower().endswith(".dbf")), None)
            if not shp_name or not dbf_name:
                return out
            shp = zf.read(shp_name)
            dbf = zf.read(dbf_name)
    except Exception:
        return out

    # Parse DBF field headers & rows
    n_rec = struct.unpack("<I", dbf[4:8])[0]
    hdr_len = struct.unpack("<H", dbf[8:10])[0]
    rec_len = struct.unpack("<H", dbf[10:12])[0]
    fields: List[Tuple[str, int]] = []
    off = 32
    while off + 32 <= hdr_len and dbf[off] != 0x0D:
        fname = dbf[off:off + 11].split(b"\x00", 1)[0].decode("ascii", "ignore").strip().upper()
        flen = dbf[off + 16]
        fields.append((fname, flen))
        off += 32

    attrs: List[Dict[str, str]] = []
    for i in range(n_rec):
        r0 = hdr_len + i * rec_len
        rec = dbf[r0:r0 + rec_len]
        if not rec or rec[0:1] == b"*":
            attrs.append({})
            continue
        row: Dict[str, str] = {}
        p = 1
        for fname, flen in fields:
            row[fname] = rec[p:p + flen].decode("ascii", "ignore").strip()
            p += flen
        attrs.append(row)

    # Parse SHP polygon records
    geoms: List[Any] = []
    pos = 100
    while pos + 8 <= len(shp):
        _, clen_words = struct.unpack(">II", shp[pos:pos + 8])
        rec = shp[pos + 8:pos + 8 + clen_words * 2]
        pos += 8 + clen_words * 2
        if len(rec) < 4:
            geoms.append(None)
            continue
        stype = struct.unpack("<I", rec[0:4])[0]
        if stype in (5, 15, 25) and len(rec) >= 44:
            n_parts, n_pts = struct.unpack("<II", rec[36:44])
            parts = list(struct.unpack(f"<{n_parts}I", rec[44:44 + 4 * n_parts]))
            pts_off = 44 + 4 * n_parts
            pts = [struct.unpack("<dd", rec[pts_off + k * 16:pts_off + (k + 1) * 16]) for k in range(n_pts)]
            polys = []
            for pi in range(n_parts):
                a = parts[pi]
                b = parts[pi + 1] if pi + 1 < n_parts else n_pts
                ring = pts[a:b]
                if len(ring) >= 4:
                    try:
                        pg = Polygon(ring)
                        if not pg.is_valid:
                            pg = pg.buffer(0)
                        if not pg.is_empty:
                            polys.append(pg)
                    except Exception:
                        pass
            geoms.append(unary_union(polys) if polys else None)
        else:
            geoms.append(None)

    for g, row in zip(geoms, attrs):
        if g is not None:
            out.append((g, row))
    return out


def fetch_historical_alerts_at(target_utc: datetime, is_historical: bool = True) -> Dict[str, Any]:
    """
    Fetches genuine NWS Flash Flood Warnings (FF.W, deduplicated by wfo+eventid) across the
    prior 3 hours (for Stage 2 ML ffw_prior_3h_count continuity on BOTH live and backfill scans),
    plus active-at-t0 FF.W and WPC MPD polygons when is_historical=True.
    """
    ref_utc = target_utc if is_historical else datetime.now(timezone.utc)
    win_start = ref_utc - timedelta(hours=3)
    active_ffw_by_id: Dict[str, Any] = {}
    prior3h_ffw_by_id: Dict[str, Any] = {}
    mpd_geoms: List[Any] = []

    sts = win_start.strftime("%Y-%m-%dT%H:%MZ")
    ets = ref_utc.strftime("%Y-%m-%dT%H:%MZ")
    try:
        rf = _http_get(
            f"https://mesonet.agron.iastate.edu/geojson/sbw.geojson?sts={sts}&ets={ets}",
            timeout=25,
            retries=2,
        )
        if rf is not None and rf.text.strip().startswith("{"):
            for idx, feat in enumerate(rf.json().get("features") or []):
                props = feat.get("properties") or {}
                if props.get("phenomena") != "FF" or props.get("significance") != "W":
                    continue
                iss = _parse_iem_ts(str(props.get("issue") or ""))
                exp = _parse_iem_ts(str(props.get("expire") or ""))
                if iss and iss > ref_utc:
                    continue
                if exp and exp < win_start:
                    continue
                try:
                    geom = shape(feat["geometry"])
                    wid = f"{props.get('wfo', '')}_{props.get('eventid', idx)}"
                    prior3h_ffw_by_id[wid] = unary_union([prior3h_ffw_by_id[wid], geom]) if wid in prior3h_ffw_by_id else geom
                    if is_historical and (not exp or exp >= ref_utc):
                        active_ffw_by_id[wid] = unary_union([active_ffw_by_id[wid], geom]) if wid in active_ffw_by_id else geom
                except Exception:
                    continue
    except Exception:
        pass

    if is_historical:
        t_lo = ref_utc - timedelta(hours=8)
        t_hi = ref_utc + timedelta(minutes=1)
        mpd_url = (
            "https://mesonet.agron.iastate.edu/cgi-bin/request/gis/wpc_mpd.py?"
            f"year1={t_lo.year}&month1={t_lo.month}&day1={t_lo.day}&hour1={t_lo.hour}&minute1={t_lo.minute}"
            f"&year2={t_hi.year}&month2={t_hi.month}&day2={t_hi.day}&hour2={t_hi.hour}&minute2={t_hi.minute}"
        )
        try:
            rm = _http_get(mpd_url, timeout=25, retries=2)
            if rm is not None and rm.content[:2] == b"PK":
                for geom, row in _parse_shp_dbf_zip(rm.content):
                    iss_s = next((v for k, v in row.items() if "ISSUE" in k), "")
                    exp_s = next((v for k, v in row.items() if "EXPIRE" in k), "")
                    iss = _parse_iem_ts(iss_s)
                    exp = _parse_iem_ts(exp_s)
                    if iss and iss > ref_utc:
                        continue
                    if exp and exp < ref_utc:
                        continue
                    mpd_geoms.append(geom)
        except Exception:
            pass

    return {
        "is_historical": is_historical,
        "ffw_geoms": list(active_ffw_by_id.values()),
        "prior_3h_ffw_geoms": list(prior3h_ffw_by_id.values()),
        "mpd_geoms": mpd_geoms,
    }


# ---------------------------------------------------------------------------
# Candidate Polygon Clustering & Stage 2 v3.0 Member-by-Member Scoring
# ---------------------------------------------------------------------------
def _format_wpc_latlon(poly: Polygon) -> str:
    coords = list(poly.exterior.coords)[:-1]
    pts = []
    for lon, lat in coords:
        la = int(round(lat * 100))
        lo = int(round(abs(lon) * 100))
        pts.append(f"{la:04d}{lo % 10000:04d}")
    return " ".join(pts)


def _cluster_to_polygon(ys: np.ndarray, xs: np.ndarray) -> Optional[Polygon]:
    pts = [(float(LON_CENTERS[x]), float(LAT_CENTERS[y])) for y, x in zip(ys, xs)]
    if len(pts) < 4:
        return None
    mp = MultiPoint(pts)
    # Buffer by ~0.35 deg so corridors form clean WPC-style smooth outlines without tiny spikes
    buf = mp.buffer(0.35, resolution=4)
    poly = buf.convex_hull if buf.area > 0 and (buf.convex_hull.area / max(buf.area, 1e-6)) < 1.65 else buf
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    poly = poly.simplify(0.18, preserve_topology=True)
    if not isinstance(poly, Polygon) or not poly.is_valid:
        poly = poly.buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return poly if isinstance(poly, Polygon) and len(poly.exterior.coords) >= 4 else None


def _mask_for_polygon(poly: Polygon) -> np.ndarray:
    minx, miny, maxx, maxy = poly.bounds
    j0 = max(0, int(math.floor((minx - LON_MIN) / DDEG)))
    j1 = min(NX, int(math.ceil((maxx - LON_MIN) / DDEG)) + 1)
    i0 = max(0, int(math.floor((miny - LAT_MIN) / DDEG)))
    i1 = min(NY, int(math.ceil((maxy - LAT_MIN) / DDEG)) + 1)
    mask = np.zeros((NY, NX), dtype=bool)
    from shapely import vectorized as shp_vec  # fallback below if unavailable

    try:
        gx, gy = np.meshgrid(LON_CENTERS[j0:j1], LAT_CENTERS[i0:i1])
        mask[i0:i1, j0:j1] = shp_vec.contains(poly, gx, gy)
    except Exception:
        from shapely.geometry import Point

        for ii in range(i0, i1):
            for jj in range(j0, j1):
                if poly.contains(Point(float(LON_CENTERS[jj]), float(LAT_CENTERS[ii]))):
                    mask[ii, jj] = True
    return mask


def _mask_for_polygon_fast(poly: Polygon) -> np.ndarray:
    """Fast CONUS 0.1-deg polygon mask using shapely 2.x contains_xy or prepared Point fallback."""
    minx, miny, maxx, maxy = poly.bounds
    j0 = max(0, int(math.floor((minx - LON_MIN) / DDEG)))
    j1 = min(NX, int(math.ceil((maxx - LON_MIN) / DDEG)) + 1)
    i0 = max(0, int(math.floor((miny - LAT_MIN) / DDEG)))
    i1 = min(NY, int(math.ceil((maxy - LAT_MIN) / DDEG)) + 1)
    mask = np.zeros((NY, NX), dtype=bool)
    if i0 >= i1 or j0 >= j1:
        return mask
    gx, gy = np.meshgrid(LON_CENTERS[j0:j1], LAT_CENTERS[i0:i1])
    try:
        import shapely

        mask[i0:i1, j0:j1] = shapely.contains_xy(poly, gx, gy)
    except Exception:
        from shapely.prepared import prep
        from shapely.geometry import Point

        pp = prep(poly)
        for ii in range(i0, i1):
            for jj in range(j0, j1):
                if pp.contains(Point(float(LON_CENTERS[jj]), float(LAT_CENTERS[ii]))):
                    mask[ii, jj] = True
    return mask



def _decode_uncompressed_geotiff_u8(raw: bytes) -> Optional[np.ndarray]:
    """Pure-NumPy decoder for uncompressed 8-bit GeoTIFF (supports tiled and stripped layouts)."""
    if len(raw) < 16 or raw[:2] not in (b"II", b"MM"):
        return None
    endian = "<" if raw[:2] == b"II" else ">"
    ifd_off = struct.unpack(endian + "I", raw[4:8])[0]
    n_ent = struct.unpack(endian + "H", raw[ifd_off:ifd_off + 2])[0]
    tags: Dict[int, Tuple[int, int, int]] = {}
    for k in range(n_ent):
        off = ifd_off + 2 + k * 12
        tag, typ, cnt, val = struct.unpack(endian + "HHII", raw[off:off + 12])
        if typ == 3 and cnt == 1:
            val = struct.unpack(endian + "H", raw[off + 8:off + 10])[0]
        tags[tag] = (typ, cnt, val)

    if tags.get(258, (0, 0, 0))[2] != 8 or tags.get(259, (0, 0, 0))[2] != 1:
        return None
    W, H = tags[256][2], tags[257][2]

    def _read_u32_list(tag_id: int) -> List[int]:
        typ, cnt, val = tags[tag_id]
        if cnt == 1:
            return [val]
        fmt = "H" if typ == 3 else "I"
        sz = 2 if typ == 3 else 4
        return list(struct.unpack(endian + f"{cnt}{fmt}", raw[val:val + sz * cnt]))

    grid = np.zeros((H, W), dtype=np.uint8)
    if 322 in tags and 323 in tags and 324 in tags:
        tw, th = tags[322][2], tags[323][2]
        t_offs = _read_u32_list(324)
        tx_n = (W + tw - 1) // tw
        for ti, toff in enumerate(t_offs):
            ty, tx = divmod(ti, tx_n)
            tile = np.frombuffer(raw, dtype=np.uint8, count=tw * th, offset=toff).reshape(th, tw)
            y0, x0 = ty * th, tx * tw
            ye, xe = min(y0 + th, H), min(x0 + tw, W)
            grid[y0:ye, x0:xe] = tile[:ye - y0, :xe - x0]
        return grid

    if 273 in tags:
        rps = tags.get(278, (4, 1, H))[2]
        s_offs = _read_u32_list(273)
        for si, soff in enumerate(s_offs):
            y0 = si * rps
            ye = min(y0 + rps, H)
            rows = ye - y0
            if rows <= 0:
                break
            strip = np.frombuffer(raw, dtype=np.uint8, count=rows * W, offset=soff).reshape(rows, W)
            grid[y0:ye, :] = strip
        return grid
    return None


def load_or_fetch_nlcd_urban_0p1() -> Optional[np.ndarray]:
    """
    Loads cached 0.1-deg CONUS NLCD 2021 urban imperviousness (%) grid, or fetches it once
    from MRLC GeoServer WCS (3x3 spatially averaged to 0.1-deg, NaN over water/ocean).
    """
    if NLCD_URBAN_PATH.exists():
        try:
            arr = np.load(NLCD_URBAN_PATH).astype(np.float32)
            if arr.shape == (NY, NX):
                return arr
        except Exception:
            NLCD_URBAN_PATH.unlink(missing_ok=True)

    for w_req, h_req in ((NX * 3, NY * 3), (NX, NY)):
        url = (
            "https://www.mrlc.gov/geoserver/mrlc_display/wcs?service=WCS&version=1.0.0&request=GetCoverage"
            f"&coverage=mrlc_display:NLCD_2021_Impervious_L48&crs=EPSG:4326"
            f"&bbox={int(LON_MIN)},{int(LAT_MIN)},{int(LON_MAX)},{int(LAT_MAX)}"
            f"&width={w_req}&height={h_req}&format=GeoTIFF"
        )
        r = _http_get(url, timeout=25)
        if r is None or not r.content:
            continue
        raw_grid = _decode_uncompressed_geotiff_u8(r.content)
        if raw_grid is None or raw_grid.shape != (h_req, w_req):
            continue
        # Top-down GeoTIFF (50N -> 24N) -> flip to match LAT_CENTERS (24.05N -> 49.95N)
        imp_hi = np.where(raw_grid <= 100, raw_grid.astype(np.float32), np.nan)[::-1, :]
        fy, fx = h_req // NY, w_req // NX
        if fy > 1 or fx > 1:
            blk = imp_hi.reshape(NY, fy, NX, fx)
            fin = np.isfinite(blk)
            cnt = fin.sum(axis=(1, 3))
            sm = np.where(fin, blk, 0.0).sum(axis=(1, 3))
            imp_0p1 = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan).astype(np.float32)
        else:
            imp_0p1 = imp_hi.astype(np.float32)
        try:
            np.save(NLCD_URBAN_PATH, imp_0p1)
        except Exception:
            pass
        return imp_0p1
    return None


def fetch_live_hrrr_soil_0p1(t0_utc: datetime) -> Dict[str, Any]:
    """
    Fetches the latest HRRR f00 3 km Moisture Availability (MSTAV, %) via byte-range .idx
    and box-averages onto the 0.1-deg CONUS grid (cached per cycle).
    """
    for lag in range(1, 6):
        dt = t0_utc - timedelta(hours=lag)
        ymd, hh = dt.strftime("%Y%m%d"), dt.strftime("%H")
        cid = dt.strftime("%Y%m%d%H")
        cp = CACHE_DIR / f"HRRR_MSTAV_{cid}.npy"
        if cp.exists():
            try:
                g = np.load(cp).astype(np.float32)
                if g.shape == (NY, NX):
                    return {"mstav_pct": g, "cycle_utc": f"{ymd} {hh}Z"}
            except Exception:
                cp.unlink(missing_ok=True)

        base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf00.grib2"
        ri = _http_get(base + ".idx", timeout=10)
        if ri is None:
            continue
        lines = ri.text.splitlines()
        hit_i = next((i for i, ln in enumerate(lines) if ":MSTAV:" in ln), None)
        if hit_i is None:
            continue
        b0 = int(lines[hit_i].split(":")[1])
        b1 = str(int(lines[hit_i + 1].split(":")[1]) - 1) if hit_i + 1 < len(lines) else ""
        rg = _http_get(base, timeout=18, byte_range=f"{b0}-{b1}")
        if rg is None or not rg.content:
            continue

        need_ll = not SOIL_LUT_PATH.exists()
        vals, meta = _decode_grib2_single(rg.content, need_latlon=need_ll)
        if need_ll:
            lats, lons = meta["lats"], meta["lons"]
            iy = np.floor((lats - LAT_MIN) / DDEG).astype(np.int32)
            ix = np.floor((lons - LON_MIN) / DDEG).astype(np.int32)
            ok = (iy >= 0) & (iy < NY) & (ix >= 0) & (ix < NX)
            src_idx = np.flatnonzero(ok).astype(np.int32)
            dst_idx = (iy[ok] * NX + ix[ok]).astype(np.int32)
            np.savez_compressed(SOIL_LUT_PATH, src_idx=src_idx, dst_idx=dst_idx)
        else:
            lut = np.load(SOIL_LUT_PATH)
            src_idx = lut["src_idx"]
            dst_idx = lut["dst_idx"]

        v = vals[src_idx]
        good = np.isfinite(v) & (v >= 0.0) & (v <= 100.0)
        sums = np.bincount(dst_idx[good], weights=v[good], minlength=NCELLS)
        cnts = np.bincount(dst_idx[good], minlength=NCELLS)
        out = np.full(NCELLS, np.nan, dtype=np.float32)
        m = cnts > 0
        out[m] = (sums[m] / cnts[m]).astype(np.float32)
        grid = out.reshape(NY, NX)
        try:
            np.save(cp, grid)
        except Exception:
            pass
        return {"mstav_pct": grid, "cycle_utc": f"{ymd} {hh}Z"}
    return {"mstav_pct": None, "cycle_utc": "Unavailable"}




def _clean_num(val: Any, ndigits: int = 2) -> Optional[float]:
    try:
        f = float(val)
        if math.isfinite(f):
            return round(f, ndigits)
    except Exception:
        pass
    return None


def _safe_fetch_mrms_flash(target_utc: Optional[datetime]) -> Dict[str, Any]:
    try:
        import met_hydro_features as _mhf
        q_dt = (target_utc - timedelta(minutes=10)) if target_utc is not None else None
        return _mhf.fetch_mrms_flash_0p1(q_dt)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "timestamps": {}, "grids_max": {}, "grids_mean": {}}


def _safe_fetch_hrrr_env(target_utc: Optional[datetime]) -> Dict[str, Any]:
    try:
        import met_hydro_features as _mhf
        q_dt = (target_utc - timedelta(minutes=45)) if target_utc is not None else None
        return _mhf.fetch_hrrr_f00_env_0p1(q_dt)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "cycle_utc": None, "grids": {}}


def _safe_fetch_lightningcast(target_utc: Optional[datetime]) -> Dict[str, Any]:
    try:
        import met_hydro_features as _mhf
        return _mhf.fetch_lightningcast_v2(target_utc)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "timestamps": {}, "feature_count": 0, "geoms_probs": [], "geojson": {"type": "FeatureCollection", "features": []}}


def _extract_candidate_mhf_telemetry(
    poly: Polygon,
    flash_res: Optional[Dict[str, Any]],
    hrrr_env: Optional[Dict[str, Any]],
    lc_res: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Extracts JSON-safe FLASH, HRRR f00 mesoscale, and LightningCast v2 telemetry via met_hydro_features."""
    import met_hydro_features as _mhf

    raw = _mhf.extract_polygon_flash_hrrr_features(poly, flash_res, hrrr_env)
    lc = _mhf.score_polygon_lightningcast_v2(poly, lc_res)

    crest = _clean_num(raw.get("flash_crest_max"), 2)
    ffg_mx = _clean_num(raw.get("flash_ffgmax_max"), 0)
    ari_mx = _clean_num(raw.get("flash_arimax_max"), 1)
    soil_m = _clean_num(raw.get("flash_soil_mean"), 0)
    soil_x = _clean_num(raw.get("flash_soil_max"), 0)

    if crest is None and ffg_mx is None and soil_m is None:
        fl_flag = "NA"
    elif (crest is not None and crest >= 5.0) or (ffg_mx is not None and ffg_mx >= 100.0) or (ari_mx is not None and ari_mx >= 10.0):
        fl_flag = "EXTREME"
    elif (crest is not None and crest >= 2.0) or (ffg_mx is not None and ffg_mx >= 75.0) or (ari_mx is not None and ari_mx >= 2.0):
        fl_flag = "HIGH"
    elif (crest is not None and crest >= 0.75) or (ffg_mx is not None and ffg_mx >= 40.0) or (soil_m is not None and soil_m >= 70.0):
        fl_flag = "ELEVATED"
    else:
        fl_flag = "LOW"

    flash_hydro = {
        "flag": fl_flag,
        "valid_frac_pct": _clean_num(raw.get("flash_valid_frac"), 0),
        "crest_max": crest,
        "crest_p90": _clean_num(raw.get("flash_crest_p90"), 2),
        "soil_mean_pct": soil_m,
        "soil_max_pct": soil_x,
        "ffgmax_max_pct": ffg_mx,
        "arimax_max_yr": ari_mx,
    }
    meso_env = {
        "cycle_utc": (hrrr_env or {}).get("cycle_utc") or "Unavailable",
        "pwat_mm_max": _clean_num(raw.get("hrrr_pwat_mm_max"), 1),
        "pwat_pct_max": _clean_num(raw.get("hrrr_pwat_pct_max"), 0),
        "pwat_anom_mm_max": _clean_num(raw.get("hrrr_pwat_anom_mm_max"), 1),
        "mucape_max": _clean_num(raw.get("hrrr_mucape_max"), 0),
        "mucin_p10": _clean_num(raw.get("hrrr_mucin_p10"), 0),
        "wcd_m_p90": _clean_num(raw.get("hrrr_wcd_m_p90"), 0),
        "mfc850_max": _clean_num(raw.get("hrrr_mfc850_max"), 2),
        "sfc_mfc_max": _clean_num(raw.get("hrrr_sfc_mfc_max"), 2),
        "sfc_conv_max": _clean_num(raw.get("hrrr_sfc_conv_max"), 1),
        "omega700_min": _clean_num(raw.get("hrrr_omega700_min"), 2),
        "llj850_kt_max": _clean_num(raw.get("hrrr_llj850_kt_max"), 1),
        "corfidi_kt_min": _clean_num(raw.get("hrrr_corfidi_kt_min"), 1),
        "pwat_cape_force_max": _clean_num(raw.get("hrrr_pwat_cape_force_max"), 2),
    }
    return flash_hydro, meso_env, lc


def _evaluate_window(
    window_id: str,
    window_label: str,
    start_dt: datetime,
    end_dt: datetime,
    members: List[Dict[str, Any]],
    ffg: Dict[str, Any],
    mrms: Dict[str, Any],
    mw_mod: Any,
    include_mrms_blend: bool = False,
    soil: Optional[Dict[str, Any]] = None,
    urban: Optional[np.ndarray] = None,
    hist_alerts: Optional[Dict[str, List[Any]]] = None,
    flash_res: Optional[Dict[str, Any]] = None,
    hrrr_env: Optional[Dict[str, Any]] = None,
    lc_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Aggregates 12-member TLE grids for one 6-hour valid window (0-6h or 6-12h),
    clusters high-risk corridors, and scores each candidate across all members via Stage 2 v3.0.
    """
    n_mem = len(members)
    if n_mem == 0:
        return {"window_id": window_id, "label": window_label, "n_members": 0, "candidates": [], "heatmap_cells": []}

    ffg1 = ffg.get("ffg_1h")
    ffg3 = ffg.get("ffg_3h")
    ffg6 = ffg.get("ffg_6h")
    mrms1 = mrms.get("mrms_1h") if include_mrms_blend else None
    mrms3 = mrms.get("mrms_3h") if include_mrms_blend else None

    # Strict CONUS land mask from WPC 5km FFG (eliminates offshore ocean clusters)
    if ffg3 is not None:
        conus_land = np.isfinite(ffg3) & (ffg3 > 0.0)
    elif ffg6 is not None:
        conus_land = np.isfinite(ffg6) & (ffg6 > 0.0)
    else:
        conus_land = np.ones((NY, NX), dtype=bool)

    mem_1h_list, mem_3h_list, mem_6h_list, mem_ffg_ratio_list = [], [], [], []
    mem_nb40_3h_list, mem_nb40_6h_list, mem_train_hrs_list = [], [], []
    mem_weights: List[float] = []
    # Circular ~40-km neighborhood disk on 0.1-deg grid (radius 4 cells ~ 44 km)
    _yy, _xx = np.ogrid[-4:5, -4:5]
    _disk40 = (_yy * _yy + _xx * _xx) <= 16
    exceed_cnt = np.zeros((NY, NX), dtype=np.float32)
    ffg100_cnt = np.zeros((NY, NX), dtype=np.float32)

    m1_safe = np.where(np.isfinite(mrms1), np.maximum(mrms1, 0.0), 0.0).astype(np.float32) if mrms1 is not None else None
    m3_safe = np.where(np.isfinite(mrms3), np.maximum(mrms3, 0.0), 0.0).astype(np.float32) if mrms3 is not None else None
    urb_safe = np.where(np.isfinite(urban), urban, 0.0).astype(np.float32) if urban is not None else None
    is_high_urban = (urb_safe >= 35.0) if urb_safe is not None else np.zeros((NY, NX), dtype=bool)
    mrms_active = (m1_safe >= 0.25) if m1_safe is not None else np.zeros((NY, NX), dtype=bool)
    mrms_heavy = np.zeros((NY, NX), dtype=bool)
    if m1_safe is not None:
        mrms_heavy |= (m1_safe >= 0.75)
    if m3_safe is not None:
        mrms_heavy |= (mrms_active & (m3_safe >= 1.75))
    mrms_ongoing_intense = (m1_safe >= 1.10) if m1_safe is not None else np.zeros((NY, NX), dtype=bool)

    for mem in members:
        lag_h = int(mem.get("lag_h", 3))
        # HREF-style age weighting: newest cycles 1.0, mid-lag 0.875, oldest lagged runs 0.75
        w_age = 1.0 if lag_h <= 3 else (0.875 if lag_h <= 7 else (0.75 if lag_h <= 12 else 0.65))
        mem_weights.append(w_age)
        h_grids = mem["hourly"]  # shape (6, NY, NX)
        p1 = np.max(h_grids, axis=0)
        p6 = np.sum(h_grids, axis=0)
        # Rolling 3-hr max inside the 6-hr forecast window
        r3_stack = [h_grids[i] + h_grids[i + 1] + h_grids[i + 2] for i in range(4)]
        # On 0-6h window, fuse recent MRMS QPE where CAM shows local rain (>=0.35"),
        # ongoing heavy MRMS has nearby CAM continuation (>=0.15" within ~40 km),
        # or intense active radar rainfall (>=1.10"/hr box avg) is underway.
        p1_eff = p1
        if include_mrms_blend:
            f02 = h_grids[0] + h_grids[1]
            f02_nb = ndimage.maximum_filter(f02, footprint=_disk40)
            active_in = (f02 >= 0.35) | (mrms_heavy & (f02_nb >= 0.15)) | mrms_ongoing_intense
            if m1_safe is not None:
                p1_eff = np.maximum(p1, np.where(active_in, m1_safe, 0.0)).astype(np.float32)
                r3_stack.append(np.where(active_in, m1_safe + f02, 0.0))
            if m3_safe is not None:
                r3_stack.append(np.where(active_in, 0.67 * m3_safe + h_grids[0], 0.0))
        p3 = np.max(np.stack(r3_stack, axis=0), axis=0)
        p6_eff = np.maximum(p6, p3)

        ratios = [np.zeros((NY, NX), dtype=np.float32)]
        if ffg1 is not None:
            ratios.append(np.where((ffg1 > 0.25) & np.isfinite(ffg1), p1_eff / ffg1, 0.0))
        if ffg3 is not None:
            ratios.append(np.where((ffg3 > 0.35) & np.isfinite(ffg3), p3 / ffg3, 0.0))
        if ffg6 is not None:
            ratios.append(np.where((ffg6 > 0.45) & np.isfinite(ffg6), p6_eff / ffg6, 0.0))
        ffg_rat = np.max(np.stack(ratios, axis=0), axis=0).astype(np.float32)

        # CONUS-only member flash-flood trigger (using MRMS-fused p6_eff + dense-urban impervious runoff sensitivity)
        urban_trig = is_high_urban & (((ffg_rat >= 0.60) & (p6_eff >= 0.60)) | ((p3 >= 1.25) & (p6_eff >= 0.75)))
        trig = conus_land & (
            ((ffg_rat >= 0.75) & (p6_eff >= 0.50))
            | ((p3 >= 1.50) & (p6_eff >= 0.75))
            | (p6_eff >= 2.25)
            | urban_trig
        )
        exceed_cnt += w_age * trig.astype(np.float32)
        ffg100_cnt += w_age * (conus_land & (ffg_rat >= 1.0) & (p6_eff >= 0.60)).astype(np.float32)

        mem_1h_list.append(p1_eff)
        mem_3h_list.append(p3)
        mem_6h_list.append(p6_eff)
        mem_ffg_ratio_list.append(ffg_rat)
        mem_nb40_3h_list.append(ndimage.maximum_filter(p3, footprint=_disk40).astype(np.float32))
        mem_nb40_6h_list.append(ndimage.maximum_filter(p6_eff, footprint=_disk40).astype(np.float32))
        mem_train_hrs_list.append(np.sum(h_grids >= 0.50, axis=0).astype(np.float32))

    w_sum = max(float(sum(mem_weights)), 1e-6)
    w_arr = np.asarray(mem_weights, dtype=np.float64)
    exceed_prob = (100.0 * exceed_cnt / w_sum).astype(np.float32)
    ffg100_prob = (100.0 * ffg100_cnt / w_sum).astype(np.float32)
    # Land-normalized neighborhood smoothing (~20 km sigma) so ocean zeros never dilute coastal cities
    land_f = conus_land.astype(np.float32)
    land_w = ndimage.gaussian_filter(land_f, sigma=1.4)
    exceed_num = ndimage.gaussian_filter(exceed_prob * land_f, sigma=1.4)
    exceed_smooth = np.where(conus_land & (land_w > 1e-4), exceed_num / np.maximum(land_w, 1e-4), 0.0).astype(np.float32)

    q3_stack = np.stack(mem_3h_list, axis=0)
    q6_stack = np.stack(mem_6h_list, axis=0)
    rat_stack = np.stack(mem_ffg_ratio_list, axis=0)
    q6_p75 = np.percentile(q6_stack, 75, axis=0)
    q3_p75 = np.percentile(q3_stack, 75, axis=0)
    rat_p75 = np.percentile(rat_stack, 75, axis=0)

    # Compact CONUS heatmap cells (>=20% smoothed TLE exceedance) for Leaflet overlay
    hy, hx = np.where(exceed_smooth >= 20.0)
    heatmap_cells = [
        [
            round(float(LAT_CENTERS[y]), 2),
            round(float(LON_CENTERS[x]), 2),
            round(float(exceed_smooth[y, x]), 1),
            round(float(ffg100_prob[y, x]), 1),
            round(float(q6_p75[y, x]), 2),
        ]
        for y, x in zip(hy, hx)
    ]

    # Active radar/urban nowcast seed (0-6h only): catches stalled coastal/urban rainbands underdone by CAMs
    nowcast_seed = np.zeros((NY, NX), dtype=bool)
    if include_mrms_blend and m1_safe is not None:
        mrms_ffg3_rat = (
            np.where((ffg3 > 0.35) & np.isfinite(ffg3), m3_safe / ffg3, 0.0)
            if (m3_safe is not None and ffg3 is not None)
            else np.zeros((NY, NX), dtype=np.float32)
        )
        nowcast_seed = conus_land & (m1_safe >= 0.75) & (
            (mrms_ffg3_rat >= 0.70)
            | (is_high_urban & ((m3_safe >= 1.75) if m3_safe is not None else False))
            | (is_high_urban & (m1_safe >= 1.25))
        )

    # Cluster contiguous corridors where smoothed TLE exceedance >= 25% (or active urban/FFG nowcast seed)
    seed_mask = (exceed_smooth >= 25.0) | nowcast_seed
    # Close tiny 1-2 pixel gaps so split convective bands stay one coherent MPD corridor
    seed_closed = ndimage.binary_closing(seed_mask, structure=np.ones((3, 3)))
    labeled, n_comp = ndimage.label(seed_closed, structure=np.ones((3, 3)))

    raw_clusters: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for cid in range(1, n_comp + 1):
        ys, xs = np.where((labeled == cid) & seed_mask)
        has_urban_or_nowcast = bool(np.any(is_high_urban[ys, xs]) or np.any(nowcast_seed[ys, xs]))
        min_pix = 2 if has_urban_or_nowcast else 4
        if len(ys) < min_pix:
            continue
        peak_sig = max(float(np.max(exceed_smooth[ys, xs])), 35.0 if np.any(nowcast_seed[ys, xs]) else 0.0)
        score = float(peak_sig * (1.0 + 0.12 * math.log1p(len(ys))))
        raw_clusters.append((score, ys, xs))

    raw_clusters.sort(key=lambda x: -x[0])
    raw_clusters = raw_clusters[:8]

    # Consolidate touching/nearby candidate polygons (<=0.30 deg / ~33 km) within the same 6-hr window
    # so model spatial spread produces one coherent WPC MPD envelope instead of 2-3 bumping boxes.
    built_clusters: List[Dict[str, Any]] = []
    for sc, ys, xs in raw_clusters:
        p0 = _cluster_to_polygon(ys, xs)
        if p0 is not None:
            built_clusters.append({"score": sc, "ys": ys, "xs": xs, "poly": p0, "n_sub": 1})

    merged_pass = True
    while merged_pass and len(built_clusters) > 1:
        merged_pass = False
        for i in range(len(built_clusters)):
            for j in range(i + 1, len(built_clusters)):
                pa = built_clusters[i]["poly"]
                pb = built_clusters[j]["poly"]
                if pa.distance(pb) <= 0.30:
                    ys_m = np.concatenate([built_clusters[i]["ys"], built_clusters[j]["ys"]])
                    xs_m = np.concatenate([built_clusters[i]["xs"], built_clusters[j]["xs"]])
                    pm = _cluster_to_polygon(ys_m, xs_m)
                    if pm is not None:
                        minx, miny, maxx, maxy = pm.bounds
                        if (maxy - miny) <= 4.5 and (maxx - minx) <= 5.2 and pm.area <= 14.0:
                            built_clusters[i] = {
                                "score": max(built_clusters[i]["score"], built_clusters[j]["score"]),
                                "ys": ys_m,
                                "xs": xs_m,
                                "poly": pm,
                                "n_sub": built_clusters[i]["n_sub"] + built_clusters[j]["n_sub"],
                            }
                            built_clusters.pop(j)
                            merged_pass = True
                            break
            if merged_pass:
                break

    built_clusters.sort(key=lambda c: -c["score"])

    candidates: List[Dict[str, Any]] = []
    for rank_i, c_item in enumerate(built_clusters, start=1):
        ys, xs, poly, n_sub = c_item["ys"], c_item["xs"], c_item["poly"], c_item["n_sub"]
        pmask = _mask_for_polygon_fast(poly) & conus_land
        if int(pmask.sum()) < 2:
            continue

        # Fetch live/replay context once per candidate polygon (+ pre-fetched v3 NLCD/FLASH/HRRR features)
        _is_hist_scan = bool(hist_alerts is not None and hist_alerts.get("is_historical", True))
        _scan_t0 = (start_dt - timedelta(hours=6)) if window_id == "PRE_STAGE_6_12H" else start_dt
        ufvs_ctx = mw_mod.get_ufvs_calibration_context(poly)
        hyd_ctx = mw_mod.extract_live_stage2_context(poly, valid_utc=_scan_t0 if _is_hist_scan else None)
        if urban is not None:
            try:
                from train_stage2_flash_hrrr import extract_polygon_nlcd_0p1_features as _ext_nlcd01
                hyd_ctx.update(_ext_nlcd01(poly, urban))
            except Exception:
                pass
        if (flash_res and flash_res.get("ok")) or (hrrr_env and hrrr_env.get("ok")):
            try:
                import met_hydro_features as _mhf
                hyd_ctx.update(
                    _mhf.extract_polygon_flash_hrrr_features(
                        poly,
                        flash_res if isinstance(flash_res, dict) else {"ok": False},
                        hrrr_env if isinstance(hrrr_env, dict) else {"ok": False},
                    )
                )
            except Exception:
                pass
        if hist_alerts is not None and hist_alerts.get("is_historical", True):
            act_ffw = {"active_ffw_count": sum(1 for g in hist_alerts.get("ffw_geoms", []) if poly.intersects(g))}
            act_mpd = {"active_mpd_count": sum(1 for g in hist_alerts.get("mpd_geoms", []) if poly.intersects(g))}
        else:
            act_ffw = mw_mod.check_active_ffw_overlap(poly)
            act_mpd = mw_mod.check_active_mpd_overlap(poly)
        p3h_geoms = (hist_alerts or {}).get("prior_3h_ffw_geoms") or []
        n_prior_3h_ffw = max(
            int(act_ffw.get("active_ffw_count", 0)),
            sum(1 for g in p3h_geoms if poly.intersects(g)),
        )

        # Score EVERY TLE member individually through Stage 2 v3.0 (no QPF smearing!)
        any_probs, con_probs, ffe_probs = [], [], []
        hrrr_any, rrfs_any, wn3_any = [], [], []
        m_p1s, m_p3s, m_p6maxs, m_p6means, m_a1s, m_ffg_rats = [], [], [], [], [], []
        member_rows: List[Dict[str, Any]] = []

        for idx_m, mem in enumerate(members):
            p1_arr = mem_1h_list[idx_m][pmask]
            p3_arr = mem_3h_list[idx_m][pmask]
            p6_arr = mem_6h_list[idx_m][pmask]
            rt_arr = mem_ffg_ratio_list[idx_m][pmask]

            pk1 = float(np.max(p1_arr))
            pk3 = float(np.max(p3_arr))
            t_max = float(np.max(p6_arr))
            t_mean = float(np.mean(p6_arr))
            a1 = float(100.0 * np.mean(p6_arr >= 1.0))
            a2 = float(100.0 * np.mean(p6_arr >= 2.0))
            r_max = float(np.max(rt_arr))

            qpf_ov = {
                "peak_1hr_in": round(pk1, 3),
                "peak_3hr_in": round(max(pk3, pk1), 3),
                "total_max_in": round(max(t_max, pk3, pk1), 3),
                "total_mean_in": round(t_mean, 3),
                "frac_ge_1in_pct": round(a1, 1),
                "frac_ge_2in_pct": round(a2, 1),
                "duration_hr": 6.0,
                "preexisting_ffw": act_ffw.get("active_ffw_count", 0),
                "prior_3h_ffw": n_prior_3h_ffw,
                "prior_mpd_24h": act_mpd.get("active_mpd_count", 0),
            }
            ml = mw_mod.score_stage2_prod_ml(
                poly,
                ufvs_ctx,
                wn3=None,
                active_ffw_count=act_ffw.get("active_ffw_count", 0),
                active_mpd_count=act_mpd.get("active_mpd_count", 0),
                qpf_override=qpf_ov,
                hydro_ctx=hyd_ctx,
                compute_shap=False,
                valid_utc=start_dt,
            )
            pa = float((ml.get("any_ffw") or {}).get("prob_pct", 0.0))
            pc = float((ml.get("con_ffe") or {}).get("prob_pct", 0.0))
            pf = float((ml.get("ffe") or {}).get("prob_pct", 0.0))
            ml_hyd = ml.get("hydro_context") or {}

            any_probs.append(pa)
            con_probs.append(pc)
            ffe_probs.append(pf)
            if mem["model"] == "HRRR":
                hrrr_any.append(pa)
            elif mem["model"] == "RRFS":
                rrfs_any.append(pa)
            elif mem["model"] == "WN3":
                wn3_any.append(pa)
            m_p1s.append(pk1)
            m_p3s.append(pk3)
            m_p6maxs.append(t_max)
            m_p6means.append(t_mean)
            m_a1s.append(a1)
            m_ffg_rats.append(r_max)
            member_rows.append(
                {
                    "model": mem["model"],
                    "cycle": mem["cycle_id"],
                    "any_pct": round(pa, 1),
                    "con_pct": round(pc, 1),
                    "ffe_pct": round(pf, 1),
                    "peak_3hr_in": round(pk3, 2),
                    "total_max_in": round(t_max, 2),
                    "max_ffg_pct": round(100.0 * r_max, 0),
                }
            )

        mean_any = float(np.average(any_probs, weights=w_arr))
        p75_any = float(np.percentile(any_probs, 75))
        mean_con = float(np.average(con_probs, weights=w_arr))
        p75_con = float(np.percentile(con_probs, 75))
        mean_ffe = float(np.average(ffe_probs, weights=w_arr))
        p75_ffe = float(np.percentile(ffe_probs, 75))

        # Cycle-to-cycle QPF trend: newer initializations vs older lagged initializations
        _lags = [int(m.get("lag_h", 3)) for m in members]
        _med_lag = float(np.median(_lags))
        _new_p3 = [m_p3s[i] for i, lg in enumerate(_lags) if lg <= _med_lag]
        _old_p3 = [m_p3s[i] for i, lg in enumerate(_lags) if lg > _med_lag]
        qpf_trend_3h_in = round(float(np.mean(_new_p3) - np.mean(_old_p3)), 2) if (_new_p3 and _old_p3) else 0.0

        # 40-km neighborhood maxima, polygon p90/p99 QPF, and cell-training hours
        nb40_max_3h_in = round(float(np.median([float(np.max(g[pmask])) for g in mem_nb40_3h_list])), 2)
        nb40_max_6h_in = round(float(np.median([float(np.max(g[pmask])) for g in mem_nb40_6h_list])), 2)
        p90_total_in = round(float(np.median([float(np.percentile(g[pmask], 90)) for g in mem_6h_list])), 2)
        p99_total_in = round(float(np.median([float(np.percentile(g[pmask], 99)) for g in mem_6h_list])), 2)
        med_training_hrs = round(float(np.median([float(np.max(g[pmask])) for g in mem_train_hrs_list])), 1)

        # Single fast exact TreeSHAP attribution on the ensemble median QPF profile
        cand_shap_primary = []
        try:
            _med_ov = {
                "peak_1hr_in": round(float(np.median(m_p1s)), 3),
                "peak_3hr_in": round(float(np.median(m_p3s)), 3),
                "total_max_in": round(float(np.median(m_p6maxs)), 3),
                "total_mean_in": round(float(np.median(m_p6means)), 3),
                "frac_ge_1in_pct": round(float(np.median(m_a1s)), 1),
                "duration_hr": 6.0,
                "preexisting_ffw": act_ffw.get("active_ffw_count", 0),
                "prior_3h_ffw": n_prior_3h_ffw,
                "prior_mpd_24h": act_mpd.get("active_mpd_count", 0),
            }
            _ml_shap = mw_mod.score_stage2_prod_ml(
                poly, ufvs_ctx, wn3=None,
                active_ffw_count=act_ffw.get("active_ffw_count", 0),
                active_mpd_count=act_mpd.get("active_mpd_count", 0),
                qpf_override=_med_ov, hydro_ctx=hyd_ctx, compute_shap=True,
                valid_utc=start_dt,
            )
            cand_shap_primary = ((_ml_shap.get("shap_drivers") or {}).get("primary") or [])[:3]
        except Exception:
            cand_shap_primary = []

        n_any_sup = sum(1 for v in any_probs if v >= THR_ANY)
        n_con_sup = sum(1 for v in con_probs if v >= THR_CON)
        n_ffe_sup = sum(1 for v in ffe_probs if v >= THR_FFE)
        hrrr_sup = sum(1 for v in hrrr_any if v >= THR_ANY)
        rrfs_sup = sum(1 for v in rrfs_any if v >= THR_ANY)
        wn3_sup = sum(1 for v in wn3_any if v >= THR_ANY)

        py_idx, px_idx = np.where(pmask)
        h_cores, r_cores = [], []
        for idx_m, mem in enumerate(members):
            p6_sub = mem_6h_list[idx_m][py_idx, px_idx]
            if float(np.max(p6_sub)) >= 0.75:
                k_max = int(np.argmax(mem_3h_list[idx_m][py_idx, px_idx]))
                clat, clon = float(LAT_CENTERS[py_idx[k_max]]), float(LON_CENTERS[px_idx[k_max]])
                if mem["model"] == "HRRR":
                    h_cores.append((clat, clon))
                elif mem["model"] == "RRFS":
                    r_cores.append((clat, clon))
        spread_km, axis_dir = 0.0, ""
        if len(h_cores) >= 2 and len(r_cores) >= 2:
            h_lat = float(np.median([c[0] for c in h_cores]))
            h_lon = float(np.median([c[1] for c in h_cores]))
            r_lat = float(np.median([c[0] for c in r_cores]))
            r_lon = float(np.median([c[1] for c in r_cores]))
            dy_km = (h_lat - r_lat) * 111.0
            dx_km = (h_lon - r_lon) * 111.0 * math.cos(math.radians(0.5 * (h_lat + r_lat)))
            spread_km = math.hypot(dy_km, dx_km)
            axis_dir = "N-S" if abs(dy_km) >= abs(dx_km) else "E-W"
        sp_parts = []
        if n_sub > 1:
            sp_parts.append(f"CONSOLIDATED ({n_sub} adjacent zones)")
        if spread_km >= 75.0:
            sp_parts.append(f"HRRR/RRFS ~{int(round(spread_km, -1))} km {axis_dir} spread")
        elif hrrr_sup >= 4 and rrfs_sup <= 1:
            sp_parts.append(f"HRRR-led ({hrrr_sup}/6 vs RRFS {rrfs_sup}/6)")
        elif rrfs_sup >= 4 and hrrr_sup <= 1:
            sp_parts.append(f"RRFS-led ({rrfs_sup}/6 vs HRRR {hrrr_sup}/6)")
        spatial_note = " · ".join(sp_parts)

        med_ffg_pct = round(100.0 * float(np.median(m_ffg_rats)), 0)
        p75_ffg_pct = round(100.0 * float(np.percentile(m_ffg_rats, 75)), 0)

        # Ongoing MRMS observed 3h max inside candidate polygon
        mrms_1h_max = float(np.max(mrms["mrms_1h"][pmask])) if mrms.get("mrms_1h") is not None else 0.0
        mrms_3h_max = float(np.max(mrms["mrms_3h"][pmask])) if mrms.get("mrms_3h") is not None else 0.0
        mrms_1h_to_3h_ratio = round(mrms_1h_max / mrms_3h_max, 2) if mrms_3h_max >= 0.25 else None

        # Active NIFC burn-scar overlap (live scans only; guarded so GIS hiccups never block)
        burn_scar_count, burn_scar_acres, burn_scar_overlap_pct = 0, 0.0, 0.0
        if hist_alerts is None and hasattr(mw_mod, "check_nifc_burn_scars"):
            try:
                _sc = mw_mod.check_nifc_burn_scars(poly, min_acres=500.0)
                burn_scar_count = int(_sc.get("count") or 0)
                if burn_scar_count > 0:
                    from shapely.geometry import shape as _sh_shape
                    _cos_lat = max(0.2, math.cos(math.radians(float(poly.centroid.y))))
                    _ov_deg2 = 0.0
                    for _ft in ((_sc.get("geojson") or {}).get("features") or []):
                        try:
                            _sg = _sh_shape(_ft["geometry"])
                            if not _sg.is_valid:
                                _sg = _sg.buffer(0)
                            _ov_deg2 += float(poly.intersection(_sg).area)
                        except Exception:
                            continue
                    _ov_km2 = _ov_deg2 * (111.12 ** 2) * _cos_lat
                    _p_km2 = max(float(hyd_ctx.get("poly_area_km2", 1.0)), 1.0)
                    burn_scar_overlap_pct = round(min(100.0, 100.0 * _ov_km2 / _p_km2), 2)
                    burn_scar_acres = round(sum(float(x.get("acres") or 0.0) for x in (_sc.get("top_scars") or [])), 0)
            except Exception:
                pass

        # Real-time HRRR soil saturation (MSTAV, masked to CONUS land) + NLCD 2021 urban imperviousness
        soil_grid = (soil or {}).get("mstav_pct")
        soil_mean_pct, soil_p90_pct, soil_flag = None, None, "NA"
        if soil_grid is not None:
            land_sel = pmask & np.isfinite(soil_grid)
            if urban is not None and np.any(land_sel & np.isfinite(urban)):
                land_sel = land_sel & np.isfinite(urban)
            if np.any(land_sel):
                sv = soil_grid[land_sel]
                soil_mean_pct = round(float(np.mean(sv)), 0)
                soil_p90_pct = round(float(np.percentile(sv, 90)), 0)
                if soil_mean_pct >= 75.0 or soil_p90_pct >= 88.0:
                    soil_flag = "SATURATED"
                elif soil_mean_pct >= 55.0 or soil_p90_pct >= 72.0:
                    soil_flag = "MOIST"
                elif soil_mean_pct < 35.0:
                    soil_flag = "DRY"
                else:
                    soil_flag = "NORMAL"

        urban_mean_pct, urban_p95_pct, urban_max_pct, urban_flag = None, None, None, "NA"
        if urban is not None:
            usel = pmask & np.isfinite(urban)
            if np.any(usel):
                uv = urban[usel]
                urban_mean_pct = round(float(np.mean(uv)), 1)
                urban_p95_pct = round(float(np.percentile(uv, 95)), 0)
                urban_max_pct = round(float(np.max(uv)), 0)
                if urban_mean_pct >= 15.0 or urban_p95_pct >= 40.0:
                    urban_flag = "HIGH URBAN"
                elif urban_mean_pct >= 6.0 or urban_p95_pct >= 20.0:
                    urban_flag = "URBAN/METRO"
                else:
                    urban_flag = "RURAL/MIXED"

        # Operational MPD Recommendation Tier
        frac_sup = n_any_sup / max(n_mem, 1)
        if (mean_any >= 55.0 or mean_con >= THR_CON) and frac_sup >= 0.50:
            rec_tier = "ISSUE_HIGH"
            rec_label = "MPD RECOMMENDED"
        elif mean_any >= THR_ANY or (p75_any >= 55.0 and p75_ffg_pct >= 85.0):
            rec_tier = "LIKELY_MOD"
            rec_label = "LIKELY NEED"
        else:
            rec_tier = "MONITOR_LOW"
            rec_label = "WATCH / MONITOR"

        # Active MPD coverage status
        n_act_mpd = int(act_mpd.get("active_mpd_count", 0))
        n_act_ffw = int(act_ffw.get("active_ffw_count", 0))
        if n_act_mpd > 0:
            mpd_status = f"ACTIVE MPD OVERLAP ({n_act_mpd})"
        elif n_act_ffw > 0:
            mpd_status = f"UNCOVERED ACTIVE FFW ({n_act_ffw})"
        else:
            mpd_status = "NEW CANDIDATE"

        min_ffg3_in = (
            float(np.nanmin(ffg3[pmask]))
            if ffg3 is not None and np.any(np.isfinite(ffg3[pmask]))
            else None
        )

        try:
            if _os_tle.environ.get("METWATCH_PUBLIC_TLE") == "1":
                raise RuntimeError("WeatherNext 3 disabled on public forecast")
            import wn3_stacking as _wn3s
            _qpf_tmp = {
                "med_peak_3hr_in": round(float(np.median(m_p3s)), 2),
                "p75_peak_3hr_in": round(float(np.percentile(m_p3s, 75)), 2),
                "med_total_max_in": round(float(np.median(m_p6maxs)), 2),
                "p75_total_max_in": round(float(np.percentile(m_p6maxs, 75)), 2),
            }
            _ml_tmp = {"mean_any_pct": round(mean_any, 1), "mean_con_pct": round(mean_con, 1), "mean_ffe_pct": round(mean_ffe, 1)}
            wn3_stack_info = _wn3s.evaluate_candidate_wn3_stack(poly, _qpf_tmp, _ml_tmp, mw_mod=mw_mod, is_historical=(hist_alerts is not None), valid_start_utc=start_dt, window_hours=6)
        except Exception:
            wn3_stack_info = {"status": "DORMANT", "active": False}

        try:
            flash_hydro_info, meso_env_info, lc_v2_info = _extract_candidate_mhf_telemetry(poly, flash_res, hrrr_env, lc_res)
        except Exception:
            flash_hydro_info = {"flag": "NA"}
            meso_env_info = {"cycle_utc": "Unavailable"}
            lc_v2_info = {"lc_max_prob_pct": 0, "lc_hits": 0, "lc_status": "UNAVAILABLE"}

        candidates.append(
            {
                "id": f"{window_id}_{rank_i}",
                "window_id": window_id,
                "window_label": window_label,
                "valid_start_utc": start_dt.strftime("%Y-%m-%dT%H:%MZ"),
                "valid_end_utc": end_dt.strftime("%Y-%m-%dT%H:%MZ"),
                "ufvs_domain": ufvs_ctx.get("domain", "CONUS"),
                "centroid": [round(float(poly.centroid.y), 2), round(float(poly.centroid.x), 2)],
                "area_km2": round(float(ml_hyd.get("poly_area_km2", hyd_ctx.get("poly_area_km2", 0.0))), 0),
                "relief_m": round(float(ml_hyd.get("elev_relief_m", hyd_ctx.get("elev_relief_m", 0.0))), 0),
                "cpc_ant_7d_in": round(float(ml_hyd.get("ant_7d_mean_in", hyd_ctx.get("ant_7d_mean_in", 0.0))), 2),
                "cpc_api_in": round(float(ml_hyd.get("ant_api_in", hyd_ctx.get("ant_api_in", 0.0))), 2),
                "cpc_as_of": ml_hyd.get("cpc_as_of", hyd_ctx.get("cpc_as_of", "")),
                "hydro_surface": {
                    "soil_mean_pct": soil_mean_pct,
                    "soil_p90_pct": soil_p90_pct,
                    "soil_flag": soil_flag,
                    "soil_cycle": (soil or {}).get("cycle_utc", "Unavailable"),
                    "urban_mean_pct": urban_mean_pct,
                    "urban_p95_pct": urban_p95_pct,
                    "urban_max_pct": urban_max_pct,
                    "urban_flag": urban_flag,
                    "burn_scar_count": burn_scar_count,
                    "burn_scar_acres": burn_scar_acres,
                    "burn_scar_overlap_pct": burn_scar_overlap_pct,
                },
                "rec_tier": rec_tier,
                "rec_label": rec_label,
                "mpd_status": mpd_status,
                "active_mpd_count": n_act_mpd,
                "active_ffw_count": n_act_ffw,
                "sub_corridors": n_sub,
                "spatial_note": spatial_note,
                "prior_3h_ffw_count": n_prior_3h_ffw,
                "n_members": n_mem,
                "ml_summary": {
                    "mean_any_pct": round(mean_any, 1),
                    "p75_any_pct": round(p75_any, 1),
                    "mean_con_pct": round(mean_con, 1),
                    "p75_con_pct": round(p75_con, 1),
                    "mean_ffe_pct": round(mean_ffe, 1),
                    "p75_ffe_pct": round(p75_ffe, 1),
                    "any_support": n_any_sup,
                    "con_support": n_con_sup,
                    "ffe_support": n_ffe_sup,
                    "hrrr_support": f"{hrrr_sup}/{len(hrrr_any)}",
                    "rrfs_support": f"{rrfs_sup}/{len(rrfs_any)}",
                    "wn3_support": f"{wn3_sup}/{len(wn3_any)}",
                    "age_weighted": True,
                    "shap_drivers": cand_shap_primary,
                },
                "qpf_summary": {
                    "med_peak_1hr_in": round(float(np.median(m_p1s)), 2),
                    "med_peak_3hr_in": round(float(np.median(m_p3s)), 2),
                    "p75_peak_3hr_in": round(float(np.percentile(m_p3s, 75)), 2),
                    "med_total_max_in": round(float(np.median(m_p6maxs)), 2),
                    "p75_total_max_in": round(float(np.percentile(m_p6maxs, 75)), 2),
                    "med_total_mean_in": round(float(np.median(m_p6means)), 2),
                    "med_area_ge1_pct": round(float(np.median(m_a1s)), 0),
                    "med_ffg_pct": med_ffg_pct,
                    "p75_ffg_pct": p75_ffg_pct,
                    "min_3hr_ffg_in": round(min_ffg3_in, 2) if min_ffg3_in is not None else None,
                    "mrms_1hr_max_in": round(mrms_1h_max, 2),
                    "mrms_3hr_max_in": round(mrms_3h_max, 2),
                    "mrms_1h_to_3h_ratio": mrms_1h_to_3h_ratio,
                    "qpf_trend_3h_in": qpf_trend_3h_in,
                    "nb40_max_3h_in": nb40_max_3h_in,
                    "nb40_max_6h_in": nb40_max_6h_in,
                    "p90_total_in": p90_total_in,
                    "p99_total_in": p99_total_in,
                    "med_training_hrs": med_training_hrs,
                    "max_tle_exceed_pct": round(float(np.max(exceed_prob[pmask])), 1),
                },
                "flash_hydro": flash_hydro_info,
                "meso_env": meso_env_info,
                "lightningcast": lc_v2_info,
                "wn3_stack": wn3_stack_info,
                "latlon_wpc": _format_wpc_latlon(poly),
                "geojson": {"type": "Feature", "geometry": mapping(poly), "properties": {}},
                "members": member_rows,
            }
        )

    # Sort candidates by ML severity (Mean Any-FFW + Con+FFE boost + FFG exceedance)
    candidates.sort(
        key=lambda c: (
            c["ml_summary"]["mean_any_pct"]
            + 0.6 * c["ml_summary"]["mean_con_pct"]
            + 0.8 * c["ml_summary"]["mean_ffe_pct"]
            + 0.1 * c["qpf_summary"]["p75_ffg_pct"]
        ),
        reverse=True,
    )
    for idx_c, c in enumerate(candidates, start=1):
        c["rank"] = idx_c

    return {
        "window_id": window_id,
        "label": window_label,
        "valid_start_utc": start_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "valid_end_utc": end_dt.strftime("%Y-%m-%dT%H:%MZ"),
        "n_members": n_mem,
        "n_hrrr": sum(1 for m in members if m["model"] == "HRRR"),
        "n_rrfs": sum(1 for m in members if m["model"] == "RRFS"),
        "n_wn3": sum(1 for m in members if m["model"] == "WN3"),
        "candidates": candidates,
        "heatmap_cells": heatmap_cells,
    }


def _append_tle_history(payload: Dict[str, Any]) -> None:
    """Appends/updates a compact hourly snapshot in tle_recommender_history.jsonl, sorted chronologically."""
    base_hr = payload.get("base_hour_utc")
    if not base_hr:
        return
    compact_wins = {}
    for wid, w in (payload.get("windows") or {}).items():
        compact_wins[wid] = {k: v for k, v in w.items() if k != "heatmap_cells"}
    rec = {
        "generated_utc": payload.get("generated_utc"),
        "base_hour_utc": base_hr,
        "backfill": bool(payload.get("backfill", False)),
        "runtime_sec": payload.get("runtime_sec"),
        "feeds": payload.get("feeds"),
        "windows": compact_wins,
    }
    by_hr: Dict[str, Dict[str, Any]] = {}
    if HIST_JSONL_PATH.exists():
        for ln in HIST_JSONL_PATH.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                bh = obj.get("base_hour_utc")
                if bh:
                    by_hr[bh] = obj
            except Exception:
                continue
    by_hr[base_hr] = rec
    ordered = [json.dumps(by_hr[k]) for k in sorted(by_hr.keys())]
    HIST_JSONL_PATH.write_text("\n".join(ordered) + "\n", encoding="utf-8")


def run_tle_recommender(
    verbose: bool = True,
    mw_mod: Any = None,
    target_utc: Optional[datetime] = None,
    write_latest: bool = True,
) -> Dict[str, Any]:
    """Runs a full 12-member (6-HRRR + 6-RRFS) TLE CONUS scan for live or historical target_utc."""
    t_start = time.time()
    now_utc = datetime.now(timezone.utc)
    if target_utc is not None:
        t0_utc = target_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    else:
        t0_utc = now_utc.replace(minute=0, second=0, microsecond=0)
    is_historical = (now_utc - t0_utc) > timedelta(minutes=90)
    if not is_historical:
        _prune_old_cache(max_age_hours=72)

    if verbose:
        tag = " [BACKFILL]" if is_historical else ""
        print(f"=== WPC TLE MPD Recommender Scan{tag} @ {t0_utc.strftime('%Y-%m-%d %H:%MZ')} ===")

    # 1. Parallel discovery of HRRR/RRFS cycles + WPC 5km FFG + MRMS + HRRR Soil + NLCD Urban (+ hist alerts)
    hist_t = t0_utc if is_historical else None
    with ThreadPoolExecutor(max_workers=11) as ex:
        f_hrrr = ex.submit(_discover_cycles, "HRRR", t0_utc, 6)
        f_rrfs = ex.submit(_discover_cycles, "RRFS", t0_utc, 6)
        f_ffg = ex.submit(fetch_live_wpc_ffg_0p1, hist_t)
        f_mrms = ex.submit(fetch_live_mrms_qpe_0p1, hist_t)
        f_soil = ex.submit(fetch_live_hrrr_soil_0p1, t0_utc)
        f_urb = ex.submit(load_or_fetch_nlcd_urban_0p1)
        f_alerts = ex.submit(fetch_historical_alerts_at, t0_utc, is_historical)
        f_flash = ex.submit(_safe_fetch_mrms_flash, hist_t)
        f_henv = ex.submit(_safe_fetch_hrrr_env, hist_t)
        f_lc = ex.submit(_safe_fetch_lightningcast, hist_t)
        def _safe_wn3_tle():
            if _os_tle.environ.get("METWATCH_PUBLIC_TLE") == "1":
                return {"active": False, "members_0_6": [], "members_6_12": [], "note": "Disabled for public TLE"}
            if is_historical:
                return {"active": False, "members_0_6": [], "members_6_12": [], "note": "Historical"}
            try:
                import wn3_engine as _w3e
                return _w3e.fetch_wn3_tle_members(t0_utc, verbose=verbose)
            except Exception as _exc:
                return {"active": False, "members_0_6": [], "members_6_12": [], "note": str(_exc)[:100]}
        f_wn3 = ex.submit(_safe_wn3_tle)
        hrrr_cycles = f_hrrr.result()
        rrfs_cycles = f_rrfs.result()
        ffg = f_ffg.result()
        mrms = f_mrms.result()
        soil = f_soil.result()
        urban = f_urb.result()
        hist_alerts = f_alerts.result() if f_alerts is not None else None
        flash_res = f_flash.result()
        hrrr_env = f_henv.result()
        lc_res = f_lc.result()
        wn3_tle = f_wn3.result()

    if verbose: print(f"  Input discovery completed in {time.time() - t_start:.1f}s", flush=True)
    all_cycles = hrrr_cycles + rrfs_cycles
    if verbose:
        print(f"  HRRR cycles ({len(hrrr_cycles)}): {[c['cycle_id'][-4:] + 'Z' for c in hrrr_cycles]}")
        def _tag(c):
            if c.get("use_0_6") and c.get("use_6_12"):
                return c["cycle_id"][-4:] + "Z*"
            return c["cycle_id"][-4:] + ("Z(0-6)" if c.get("use_0_6") else "Z(6-12)")
        print(f"  RRFS cycles ({len(rrfs_cycles)} total -> 6/win): {[_tag(c) for c in rrfs_cycles]}")
        print(
            f"  WPC 5km FFG: {ffg.get('filename', 'ERR')} | "
            f"MRMS 1h={mrms.get('mrms_1h_utc', 'NA')} / 3h={mrms.get('mrms_3h_utc', 'NA')} | "
            f"Soil={soil.get('cycle_utc', 'NA')} | NLCD={'OK' if urban is not None else 'NA'}"
        )

    # 2. Fetch all required 1-hr APCP slices for each cycle's assigned window(s)
    jobs: List[Tuple[str, datetime, str, int, int]] = []  # (model, cycle_dt, cycle_id, fhr, lead_1_to_12)
    for c in all_cycles:
        if c.get("use_0_6", True):
            for lead in range(1, 7):
                jobs.append((c["model"], c["cycle_dt"], c["cycle_id"], c["lag_h"] + lead, lead))
        if c.get("use_6_12", c.get("covers_6_12", False)):
            for lead in range(7, 13):
                jobs.append((c["model"], c["cycle_dt"], c["cycle_id"], c["lag_h"] + lead, lead))

    # Warm the LUT once sequentially if missing so parallel threads don't race on lut creation
    luts = _load_luts()
    for m_name in ("HRRR", "RRFS"):
        if f"lut_{m_name.lower()}_3km" not in luts:
            first_j = next((j for j in jobs if j[0] == m_name), None)
            if first_j:
                _fetch_apcp_0p1(first_j[0], first_j[1], first_j[3])

    slice_map: Dict[Tuple[str, str, int], np.ndarray] = {}
    n_cached_before = sum(1 for j in jobs if _slice_cache_path(j[0], j[2], j[3]).exists())
    with ThreadPoolExecutor(max_workers=12) as ex:
        fut_map = {ex.submit(_fetch_apcp_0p1, j[0], j[1], j[3]): j for j in jobs}
        for fut in as_completed(fut_map):
            j = fut_map[fut]
            g = fut.result()
            if g is not None:
                slice_map[(j[0], j[2], j[4])] = g

    if verbose:
        print(
            f"  Fetched/loaded {len(slice_map)}/{len(jobs)} hourly 0.1-deg APCP slices "
            f"({n_cached_before} from local cache) in {time.time() - t_start:.1f}s"
        )

    # 3. Assemble complete 6-hr member stacks for 0-6h (Act Now) and 6-12h (Pre-Stage)
    members_0_6: List[Dict[str, Any]] = []
    members_6_12: List[Dict[str, Any]] = []
    for c in all_cycles:
        if c.get("use_0_6", True):
            k0 = [slice_map.get((c["model"], c["cycle_id"], ld)) for ld in range(1, 7)]
            if all(g is not None for g in k0):
                members_0_6.append({"model": c["model"], "cycle_id": c["cycle_id"], "lag_h": int(c.get("lag_h", 0)), "hourly": np.stack(k0, axis=0)})
        if c.get("use_6_12", c.get("covers_6_12", False)):
            k1 = [slice_map.get((c["model"], c["cycle_id"], ld)) for ld in range(7, 13)]
            if all(g is not None for g in k1):
                members_6_12.append({"model": c["model"], "cycle_id": c["cycle_id"], "lag_h": int(c.get("lag_h", 0)), "hourly": np.stack(k1, axis=0)})

    if wn3_tle.get("active"):
        members_0_6.extend(wn3_tle.get("members_0_6") or [])
        members_6_12.extend(wn3_tle.get("members_6_12") or [])

    # 4. Reuse caller's metwatch_web module when imported from server (avoids double model load)
    if mw_mod is None:
        import metwatch_web as mw
    else:
        mw = mw_mod

    if verbose: print("  Evaluating 0–6h window", flush=True)
    win_0_6 = _evaluate_window(
        "ACT_NOW_0_6H",
        "0-6 hr Act Now",
        t0_utc,
        t0_utc + timedelta(hours=6),
        members_0_6,
        ffg,
        mrms,
        mw,
        include_mrms_blend=True,
        soil=soil,
        urban=urban,
        hist_alerts=hist_alerts,
        flash_res=flash_res,
        hrrr_env=hrrr_env,
        lc_res=lc_res,
    )
    if verbose: print("  Evaluating 6–12h window", flush=True)
    win_6_12 = _evaluate_window(
        "PRE_STAGE_6_12H",
        "6-12 hr Pre-Stage",
        t0_utc + timedelta(hours=6),
        t0_utc + timedelta(hours=12),
        members_6_12,
        ffg,
        mrms,
        mw,
        include_mrms_blend=False,
        soil=soil,
        urban=urban,
        hist_alerts=hist_alerts,
        flash_res=flash_res,
        hrrr_env=hrrr_env,
        lc_res=lc_res,
    )

    elapsed = round(time.time() - t_start, 2)
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_hour_utc": t0_utc.strftime("%Y-%m-%dT%H:%MZ"),
        "backfill": is_historical,
        "runtime_sec": elapsed,
        "feeds": {
            "hrrr_cycles": [c["cycle_id"] for c in hrrr_cycles],
            "rrfs_cycles": [c["cycle_id"] for c in rrfs_cycles],
            "wpc_ffg": ffg.get("filename", "Unavailable"),
            "mrms_1h_utc": mrms.get("mrms_1h_utc", "Unavailable"),
            "mrms_3h_utc": mrms.get("mrms_3h_utc", "Unavailable"),
            "hrrr_soil_utc": soil.get("cycle_utc", "Unavailable"),
            "nlcd_urban_ready": urban is not None,
            "mrms_flash_ok": bool(flash_res.get("ok")),
            "mrms_flash_utc": (flash_res.get("timestamps") or {}).get("CREST_MAXUNITSTREAMFLOW", "Unavailable"),
            "hrrr_env_utc": hrrr_env.get("cycle_utc") or "Unavailable",
            "lightningcast_ok": bool(lc_res.get("ok")),
            "lightningcast_utc": next(iter((lc_res.get("timestamps") or {}).values()), "Unavailable"),
            "lightningcast_count": int(lc_res.get("feature_count", 0)),
            "wn3_active": bool(wn3_tle.get("active")),
            "wn3_init_utc": wn3_tle.get("init_utc", "Unavailable"),
            "wn3_lag_h": wn3_tle.get("lag_h"),
        },
        "lightningcast_geojson": lc_res.get("geojson") if lc_res.get("ok") else {"type": "FeatureCollection", "features": []},
        "windows": {
            "ACT_NOW_0_6H": win_0_6,
            "PRE_STAGE_6_12H": win_6_12,
        },
    }
    if write_latest:
        OUT_JSON_PATH.write_text(json.dumps(payload), encoding="utf-8")
    _append_tle_history(payload)

    if verbose:
        print(f"\n=== TLE MPD Recommender Summary ({elapsed:.1f}s total) -> {OUT_JSON_PATH.name} ===")
        for wid, w in payload["windows"].items():
            cands = w["candidates"]
            print(
                f"  [{w['label']} | {w['valid_start_utc']} -> {w['valid_end_utc']} | "
                f"{w['n_members']} members ({w['n_hrrr']} HRRR + {w['n_rrfs']} RRFS" + (f" + {w.get('n_wn3', 0)} WN3" if w.get("n_wn3", 0) else "") + ")] "
                f"Heatmap cells={len(w['heatmap_cells'])} | Candidates={len(cands)}"
            )
            for c in cands[:5]:
                ms, qs = c["ml_summary"], c["qpf_summary"]
                print(
                    f"    #{c['rank']} [{c['rec_label']:15s}] {c['ufvs_domain']:18s} ({c['centroid'][0]}N, {c['centroid'][1]}W) | "
                    f"ML Any={ms['mean_any_pct']}% (p75 {ms['p75_any_pct']}%) Con+={ms['mean_con_pct']}% FFE={ms['mean_ffe_pct']}% | "
                    f"Sup={ms['any_support']}/{c['n_members']} (H:{ms['hrrr_support']} R:{ms['rrfs_support']}" + (f" W:{ms['wn3_support']}" if ms.get("wn3_support", "0/0") != "0/0" else "") + ") | "
                    f"3h={qs['med_peak_3hr_in']}\" 6h={qs['med_total_max_in']}\" FFG={qs['med_ffg_pct']:.0f}% | "
                    f"MRMS3h={qs['mrms_3hr_max_in']}\" | {c['mpd_status']}"
                )
    # CI forecast publication must never wait on historical warning verification.
    # Explicit --verify is still available; the dedicated verifier owns its writes.
    return payload


def _parse_utc_hour(s: str) -> datetime:
    s = s.strip().upper().replace(" ", "T")
    for fmt in ("%Y-%m-%dT%H:%MZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%HZ", "%Y-%m-%dT%H", "%Y%m%d%H"):
        try:
            return datetime.strptime(s, fmt).replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized UTC timestamp '{s}'. Use e.g. 2026-12-14T12Z")


def _archived_base_hours() -> set:
    hrs = set()
    if HIST_JSONL_PATH.exists():
        for ln in HIST_JSONL_PATH.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                bh = json.loads(ln).get("base_hour_utc")
                if bh:
                    hrs.add(bh)
            except Exception:
                continue
    return hrs


def run_backfill_range(
    start_utc: datetime,
    end_utc: datetime,
    force: bool = False,
    update_latest_on_current: bool = True,
    verbose: bool = True,
) -> int:
    """Backfills hourly TLE scans across [start_utc, end_utc] inclusive (reuses local slice cache + loaded ML model)."""
    import metwatch_web as mw

    now_hr = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    existing = _archived_base_hours()
    cur = start_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = min(end_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0), now_hr)

    todo: List[datetime] = []
    while cur <= end:
        key = cur.strftime("%Y-%m-%dT%H:%MZ")
        if force or (key not in existing) or (cur == now_hr and update_latest_on_current):
            todo.append(cur)
        cur += timedelta(hours=1)

    if verbose:
        print(f"=== TLE Catch-Up Backfill: {len(todo)} hour(s) queued ({start_utc.strftime('%Y-%m-%d %HZ')} -> {end.strftime('%Y-%m-%d %HZ')}) ===")
    for i, dt in enumerate(todo, 1):
        is_now = (dt == now_hr)
        if verbose:
            print(f"\n[{i}/{len(todo)}] Running {'LIVE' if is_now else 'BACKFILL'} hour {dt.strftime('%Y-%m-%d %H:%MZ')}...")
        run_tle_recommender(
            verbose=verbose,
            mw_mod=mw,
            target_utc=dt,
            write_latest=(is_now and update_latest_on_current),
        )
    return len(todo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="WPC 12-Member TLE MPD Recommender (Live & Laptop Catch-Up Backfill)")
    ap.add_argument("--base-hour", help="Run a single UTC hour (e.g., 2026-12-14T12Z) without overwriting live latest.json")
    ap.add_argument("--start", help="Backfill start UTC hour inclusive (e.g., 2026-12-14T06Z)")
    ap.add_argument("--end", help="Backfill end UTC hour inclusive (defaults to current UTC hour)")
    ap.add_argument("--catchup", action="store_true", help="Auto-backfill missing hours since last archived scan + run current hour")
    ap.add_argument("--max-hours", type=int, default=24, help="Max lookback hours for --catchup (default: 24)")
    ap.add_argument("--force", action="store_true", help="Re-run hours even if already present in tle_recommender_history.jsonl")
    ap.add_argument("--verify", action="store_true", help="Run verify_tle_history.py after scan(s) finish")
    args = ap.parse_args()

    if args.base_hour:
        dt = _parse_utc_hour(args.base_hour)
        now_hr = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        run_tle_recommender(verbose=True, target_utc=dt, write_latest=(dt == now_hr))
    elif args.catchup:
        now_hr = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        existing = sorted(_archived_base_hours())
        earliest_cap = now_hr - timedelta(hours=max(1, args.max_hours))
        if existing:
            last_dt = _parse_utc_hour(existing[-1])
            start_dt = max(last_dt + timedelta(hours=1), earliest_cap)
        else:
            start_dt = earliest_cap
        if start_dt > now_hr:
            start_dt = now_hr
        run_backfill_range(start_dt, now_hr, force=args.force, update_latest_on_current=True, verbose=True)
    elif args.start:
        start_dt = _parse_utc_hour(args.start)
        end_dt = _parse_utc_hour(args.end) if args.end else datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        run_backfill_range(start_dt, end_dt, force=args.force, update_latest_on_current=False, verbose=True)
    else:
        run_tle_recommender(verbose=True)

    if args.verify:
        print("\n=== Running IEM NWS Flash Flood Warning Verification ===")
        import verify_tle_history as vth
        vth.verify_all()
