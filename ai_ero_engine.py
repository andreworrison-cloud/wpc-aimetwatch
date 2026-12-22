"""
ai_ero_engine.py -- Days 1-5 Hydrologic 82-Member AI ERO, FFW Proxy & MPD Need Engine (v3)
Outputs three distinct operational fields per 12Z-12Z ERO Day (Days 1-5):
  1. ERO First-Guess Prob (%): 40 km neighborhood prob >= 24h FFG + NLCD Urban (5/15/40/70% contours; 2.5-4.9% blue fringe)
  2. FFW Proxy Prob (%): 6-hr AIGEFS burst vs WPC 5km 6h FFG + NLCD Urban cap, anchored by EC-AIFS-ENS geometry
  3. MPD Need Score (0-100 + Desk Tier): Combines FFW Proxy intensity, mesoscale footprint coherence,
     and multi-6hr persistence/training proxy (QUIET / MONITOR / LIKELY MPD / MULTI-MPD)
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import xarray as xr
from scipy import ndimage
from shapely.geometry import MultiPoint, Polygon, MultiPolygon, mapping
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "grib_cache" / "ai_ero"
import os as _os_ero
_IS_CI_ENV = _os_ero.environ.get("GITHUB_ACTIONS", "").lower() == "true" or _os_ero.environ.get("METWATCH_WRITE_TRACKED", "") == "1"
LOCAL_STATE_DIR = ROOT / "grib_cache" / "local_state"
if not _IS_CI_ENV:
    LOCAL_STATE_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = (ROOT / "benchmark_results" / "ai_ero_latest.json") if _IS_CI_ENV else (LOCAL_STATE_DIR / "ai_ero_latest.json")
HDR = {"User-Agent": "WPC-MetWatch-AI-ERO/3.0 (weather.gov)"}

CONUS_LAT_MIN, CONUS_LAT_MAX = 24.0, 50.0
CONUS_LON_MIN, CONUS_LON_MAX = -126.0, -66.0
GRID_LATS = np.round(np.arange(CONUS_LAT_MIN, CONUS_LAT_MAX + 0.001, 0.25), 2)  # 105
GRID_LONS = np.round(np.arange(CONUS_LON_MIN, CONUS_LON_MAX + 0.001, 0.25), 2)  # 241
NY, NX = len(GRID_LATS), len(GRID_LONS)

ECMWF_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://data.ecmwf.int/forecasts",
]

AIGEFS_BASES = [
    "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com/EAGLE_ensemble",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigefs/prod",
]

AIGFS_BASES = [
    "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com",
    "https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod",
]

_SESSION = requests.Session()
_SESSION.headers.update(HDR)
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
_SESSION.mount("https://", _ADAPTER)
_GRIB_DECODE_LOCK = threading.Lock()


def _recent_cycles(now_utc: datetime, hours: Tuple[int, ...] = (0, 6, 12, 18), count: int = 8) -> List[datetime]:
    out = []
    cur = now_utc.replace(minute=0, second=0, microsecond=0)
    while len(out) < count:
        if cur.hour in hours:
            out.append(cur)
        cur -= timedelta(hours=1)
    return out


def _probe_ec_det_cycle_available(c: datetime, need_hr: int = 120) -> bool:
    ymd, hh, stp = c.strftime("%Y%m%d"), c.strftime("%H"), c.strftime("%Y%m%d%H0000")
    try:
        r = _SESSION.head(
            f"{ECMWF_MIRRORS[0]}/{ymd}/{hh}z/aifs-single/0p25/oper/{stp}-{need_hr}h-oper-fc.index",
            timeout=8,
        )
        return r.status_code == 200
    except Exception:
        return False


def _probe_aigfs_cycle_available(c: datetime, need_hr: int = 120) -> bool:
    ymd, hh = c.strftime("%Y%m%d"), c.strftime("%H")
    for b in AIGFS_BASES:
        try:
            r = _SESSION.get(
                f"{b}/aigfs.{ymd}/{hh}/model/atmos/grib2/aigfs.t{hh}z.sfc.f{need_hr:03d}.grib2.idx",
                timeout=8,
            )
            if r.status_code == 200 and "APCP" in r.text:
                return True
        except Exception:
            continue
    return False


def _determine_wpc_shift_and_days(now_utc: datetime) -> Tuple[str, str, datetime, List[Dict[str, Any]]]:
    """
    WPC Operational Shift-Aware ERO Window Logic:
      - 00Z AI cycle available -> NIGHT SHIFT (00Z New Suite): Day 1 = 00Z_day 12Z -> +1d 12Z (24h)
      - 06Z AI cycle available -> NIGHT SHIFT UPDATE (06Z):    Day 1 = 06Z_day 12Z -> +1d 12Z (24h)
      - 12Z AI cycle available -> DAY SHIFT (12Z Suite):       Day 1 = 12Z_day 12Z -> +1d 12Z (24h)
      - 18Z AI cycle available -> DAY SHIFT UPDATE (18Z->12Z): Day 1 = 18Z_day 18Z -> +1d 12Z (18h!)
        Days 2-5 remain anchored on +1d 12Z -> +5d 12Z (24h each).
    """
    lead_cyc = None
    for c in _recent_cycles(now_utc, hours=(0, 6, 12, 18), count=6):
        check_hr = 132 if c.hour == 0 else (126 if c.hour == 6 else (120 if c.hour == 12 else 114))
        if _probe_ec_det_cycle_available(c, check_hr) or _probe_aigfs_cycle_available(c, check_hr):
            lead_cyc = c
            break

    if lead_cyc is None:
        # Clock-based fallback if network probe temporarily fails
        h = now_utc.hour
        base_day = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
        if h >= 21:
            lead_cyc = base_day.replace(hour=18)
        elif h >= 15:
            lead_cyc = base_day.replace(hour=12)
        elif h >= 9:
            lead_cyc = base_day.replace(hour=6)
        elif h >= 3:
            lead_cyc = base_day.replace(hour=0)
        else:
            lead_cyc = (base_day - timedelta(days=1)).replace(hour=18)

    c_day = lead_cyc.replace(hour=0, minute=0, second=0, microsecond=0)
    if lead_cyc.hour == 18:
        shift_phase = "DAY SHIFT 18Z UPDATE"
        shift_note = "18Z AI cycle active: Day 1 updated to 18Z->12Z (18h remaining); Days 2-5 stay 12Z-12Z."
        d1_start = c_day.replace(hour=18)
        d1_end = (c_day + timedelta(days=1)).replace(hour=12)
        d2_base = d1_end
    elif lead_cyc.hour == 12:
        shift_phase = "DAY SHIFT 12Z SUITE"
        shift_note = "12Z AI cycle active: Current Day 1-5 operational suite (12Z-12Z)."
        d1_start = c_day.replace(hour=12)
        d1_end = d1_start + timedelta(hours=24)
        d2_base = d1_end
    elif lead_cyc.hour == 6:
        shift_phase = "NIGHT SHIFT 06Z UPDATE"
        shift_note = "06Z AI cycle active: Upcoming Night Shift Days 1-5 suite (12Z-12Z)."
        d1_start = c_day.replace(hour=12)
        d1_end = d1_start + timedelta(hours=24)
        d2_base = d1_end
    else:  # 00Z
        shift_phase = "NIGHT SHIFT 00Z NEW SUITE"
        shift_note = "00Z AI cycle active: Rolled forward to new upcoming Days 1-5 suite (12Z-12Z)."
        d1_start = c_day.replace(hour=12)
        d1_end = d1_start + timedelta(hours=24)
        d2_base = d1_end

    days: List[Dict[str, Any]] = [{
        "day": 1,
        "label": "Day 1 (18Z Upd)" if lead_cyc.hour == 18 else "Day 1",
        "window_hours": int((d1_end - d1_start).total_seconds() // 3600),
        "valid_start_utc": d1_start.strftime("%Y-%m-%dT%H:%MZ"),
        "valid_end_utc": d1_end.strftime("%Y-%m-%dT%H:%MZ"),
        "start_dt": d1_start,
        "end_dt": d1_end,
    }]
    for d in range(2, 6):
        s = d2_base + timedelta(days=d - 2)
        e = s + timedelta(hours=24)
        days.append({
            "day": d,
            "label": f"Day {d}",
            "window_hours": 24,
            "valid_start_utc": s.strftime("%Y-%m-%dT%H:%MZ"),
            "valid_end_utc": e.strftime("%Y-%m-%dT%H:%MZ"),
            "start_dt": s,
            "end_dt": e,
        })
    return shift_phase, shift_note, lead_cyc, days


def _load_conus_hydrology(now_utc: datetime) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Loads WPC 5km FFG (0.1-deg) + NLCD 2021 Urban Imperviousness (0.1-deg) onto 0.25-deg CONUS grid:
      - eff_ffg24: uncapped rural 24h FFG (1.8-9.5") with urban runoff cap (~3.75" at 80% impervious)
      - eff_ffg6 : uncapped rural 6h FFG (1.0-6.5") with urban 6h runoff cap (~2.05" at 80% impervious)
    """
    ffg6_0p1 = None
    urb_0p1 = None
    src_label = "fallback-bbox"
    try:
        import tle_qpf_engine as tle
        ffg = tle.fetch_live_wpc_ffg_0p1(now_utc)
        if ffg and ffg.get("ok"):
            if ffg.get("ffg_6h") is not None:
                ffg6_0p1 = np.asarray(ffg["ffg_6h"], dtype=np.float32)
                src_label = str(ffg.get("filename") or "WPC-5km-FFG")
            elif ffg.get("ffg_3h") is not None:
                ffg6_0p1 = np.asarray(ffg["ffg_3h"], dtype=np.float32) * 1.25
                src_label = str(ffg.get("filename") or "WPC-5km-FFG")
        u = tle.load_or_fetch_nlcd_urban_0p1()
        if u is not None and u.shape == (260, 600):
            urb_0p1 = np.asarray(u, dtype=np.float32)
    except Exception:
        pass

    if ffg6_0p1 is not None and ffg6_0p1.shape == (260, 600):
        iy_c = np.clip(np.round((GRID_LATS - 24.05) / 0.1).astype(int), 0, 259)
        ix_c = np.clip(np.round((GRID_LONS - (-125.95)) / 0.1).astype(int), 0, 599)

        ffg6_center = ffg6_0p1[np.ix_(iy_c, ix_c)]
        land = np.isfinite(ffg6_center) & (ffg6_center > 0.0)
        ffg6_0p25 = np.where(land, ffg6_center, np.nan).astype(np.float32)

        urb_0p25 = np.zeros((NY, NX), dtype=np.float32)
        if urb_0p1 is not None:
            u_clean = np.where(np.isfinite(urb_0p1), urb_0p1, 0.0).astype(np.float32)
            u_max3 = ndimage.maximum_filter(u_clean, size=3)
            urb_0p25 = np.where(land, u_max3[np.ix_(iy_c, ix_c)], 0.0).astype(np.float32)
            src_label += " + NLCD-2021"

        u_frac = np.clip((urb_0p25 - 15.0) / 65.0, 0.0, 1.0)

        ffg24_rural = np.clip(ffg6_0p25 * 1.45, 1.8, 9.5)
        urban_cap24 = 4.9 - 1.15 * u_frac
        eff_ffg24 = np.where(
            land,
            np.where(urb_0p25 >= 20.0, np.minimum(ffg24_rural, urban_cap24), ffg24_rural),
            np.nan,
        ).astype(np.float32)

        ffg6_rural = np.clip(ffg6_0p25, 1.0, 6.5)
        urban_cap6 = 3.2 - 1.15 * u_frac  # ~3.0" suburban -> ~2.05" dense metro
        eff_ffg6 = np.where(
            land,
            np.where(urb_0p25 >= 20.0, np.minimum(ffg6_rural, urban_cap6), ffg6_rural),
            np.nan,
        ).astype(np.float32)

        return land, eff_ffg24, eff_ffg6, urb_0p25, src_label

    lon2d, lat2d = np.meshgrid(GRID_LONS, GRID_LATS)
    land = (lat2d >= 25.0) & (lat2d <= 49.0) & (lon2d >= -124.5) & (lon2d <= -67.0)
    eff_ffg24 = np.where(land, 3.5, np.nan).astype(np.float32)
    eff_ffg6 = np.where(land, 2.4, np.nan).astype(np.float32)
    return land, eff_ffg24, eff_ffg6, np.zeros((NY, NX), dtype=np.float32), src_label


def _regrid_to_conus_0p25(lats: np.ndarray, lons: np.ndarray, vals: np.ndarray) -> np.ndarray:
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    lon_ord = np.argsort(lons)
    lons = lons[lon_ord]
    vals = vals[..., :, lon_ord]
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        vals = vals[..., ::-1, :]

    lat_idx = np.clip(np.searchsorted(lats, GRID_LATS), 0, len(lats) - 1)
    lon_idx = np.clip(np.searchsorted(lons, GRID_LONS), 0, len(lons) - 1)
    lat_idx = np.where(
        (lat_idx > 0) & (np.abs(lats[lat_idx - 1] - GRID_LATS) < np.abs(lats[lat_idx] - GRID_LATS)),
        lat_idx - 1,
        lat_idx,
    )
    lon_idx = np.where(
        (lon_idx > 0) & (np.abs(lons[lon_idx - 1] - GRID_LONS) < np.abs(lons[lon_idx] - GRID_LONS)),
        lon_idx - 1,
        lon_idx,
    )
    return vals[..., lat_idx, :][..., :, lon_idx]


def _decode_grib_to_inches(raw_bytes: bytes, multi_member: bool = False) -> np.ndarray:
    fd, tmp_path = tempfile.mkstemp(suffix=".grib2")
    os.close(fd)
    try:
        Path(tmp_path).write_bytes(raw_bytes)
        with _GRIB_DECODE_LOCK:
            ds = xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"indexpath": ""})
            vname = list(ds.data_vars)[0]
            da = ds[vname]
            units = str(da.attrs.get("units") or "").lower().strip()
            lats = np.asarray(ds["latitude"].values, dtype=np.float64)
            lons = np.asarray(ds["longitude"].values, dtype=np.float64)
            vals = np.asarray(da.values, dtype=np.float32)
            ds.close()

        arr = _regrid_to_conus_0p25(lats, lons, vals)
        finite = arr[np.isfinite(arr)]
        vmax = float(np.max(finite)) if finite.size else 0.0
        if units == "m" or (units not in ("kg m**-2", "kg m-2", "mm") and 0.0 < vmax < 1.5):
            arr = arr * 39.37007874
        else:
            arr = arr / 25.4
        arr = np.where(np.isfinite(arr) & (arr >= 0.0), arr, 0.0).astype(np.float32)
        if multi_member and arr.ndim == 2:
            arr = arr[None, :, :]
        return arr
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def _decode_grib_raw(raw_bytes: bytes) -> np.ndarray:
    """Decodes a single GRIB2 field onto the 0.25-deg CONUS grid in native SI units."""
    fd, tmp_path = tempfile.mkstemp(suffix=".grib2")
    os.close(fd)
    try:
        Path(tmp_path).write_bytes(raw_bytes)
        with _GRIB_DECODE_LOCK:
            ds = xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"indexpath": ""})
            vname = list(ds.data_vars)[0]
            da = ds[vname]
            lats = np.asarray(ds["latitude"].values, dtype=np.float64)
            lons = np.asarray(ds["longitude"].values, dtype=np.float64)
            vals = np.asarray(da.values, dtype=np.float32)
            ds.close()
        arr = _regrid_to_conus_0p25(lats, lons, vals)
        return np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


def _load_static_ari_slope() -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Loads precomputed 0.25-deg CONUS 5-yr 24h ARI (in) and ETOPO5 terrain slope gradients."""
    p = ROOT / "benchmark_results" / "conus_ari5_slope_0p25.npz"
    if not p.exists():
        return None, None, None, None
    try:
        z = np.load(p)
        return (
            np.asarray(z["ari5_24h_in"], dtype=np.float32),
            np.asarray(z["slope_m_km"], dtype=np.float32),
            np.asarray(z["dz_dx_m_km"], dtype=np.float32),
            np.asarray(z["dz_dy_m_km"], dtype=np.float32),
        )
    except Exception:
        return None, None, None, None


def fetch_ec_aifs_synoptics(cyc: datetime, step: int, dz_dx: Optional[np.ndarray] = None, dz_dy: Optional[np.ndarray] = None) -> Optional[Dict[str, np.ndarray]]:
    """
    Byte-range pulls pressure-level q/u/v/t from ECMWF AIFS-Single for synoptic flash-flood ingredients:
      - pwat_in: column precipitable water (1000-300 hPa, inches)
      - ivt850: 850 hPa moisture transport magnitude (g/kg * m/s proxy, scaled to kg/m/s equiv)
      - lapse_850_500_c: 850-500 hPa temperature difference (deg C)
      - flow_700_500_kt: 700-500 hPa mean steering wind speed (knots)
      - upslope_flux: positive upslope 850 hPa moisture flux (if ETOPO5 gradients provided)
    """
    if step <= 0:
        return None
    cfile = CACHE_DIR / f"ec_aifs_syn_{cyc.strftime('%Y%m%d%H')}_f{step:03d}.npz"
    if cfile.exists():
        try:
            z = np.load(cfile)
            return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
        except Exception:
            pass

    ymd, hh, stamp = cyc.strftime("%Y%m%d"), cyc.strftime("%H"), cyc.strftime("%Y%m%d%H0000")
    rel_path = f"{ymd}/{hh}z/aifs-single/0p25/oper/{stamp}-{step}h-oper-fc"
    wanted = {
        ("q", "1000"), ("q", "850"), ("q", "700"), ("q", "500"), ("q", "300"),
        ("u", "850"), ("v", "850"), ("u", "700"), ("v", "700"), ("u", "500"), ("v", "500"),
        ("t", "850"), ("t", "500"),
    }

    fields: Dict[Tuple[str, str], np.ndarray] = {}
    for base in ECMWF_MIRRORS:
        idx_url = f"{base}/{rel_path}.index"
        grib_url = f"{base}/{rel_path}.grib2"
        try:
            ri = _SESSION.get(idx_url, timeout=15)
            if ri.status_code != 200:
                continue
            key_by_slice: Dict[Tuple[int, int], Tuple[str, str]] = {}
            slices: List[Tuple[int, int]] = []
            for ln in ri.text.splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                k = (str(rec.get("param") or ""), str(rec.get("levelist") or ""))
                if k in wanted:
                    sl = (int(rec["_offset"]), int(rec["_length"]))
                    slices.append(sl)
                    key_by_slice[sl] = k
            if len(slices) < 6:
                continue
            chunks = _coalesce_ranges(slices)

            def _pull(ch):
                s_b, e_b, sub_items = ch
                rg = _SESSION.get(grib_url, headers={"Range": f"bytes={s_b}-{e_b}"}, timeout=35)
                if rg.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {rg.status_code}")
                buf = rg.content
                return [(key_by_slice[it], buf[it[0] - s_b : it[0] - s_b + it[1]]) for it in sub_items]

            raw_pairs = []
            with ThreadPoolExecutor(max_workers=min(6, len(chunks))) as ex:
                for res in ex.map(_pull, chunks):
                    raw_pairs.extend(res)
            for k, b in raw_pairs:
                fields[k] = _decode_grib_raw(b)
            if fields:
                break
        except Exception:
            continue

    if not fields:
        return None

    # 1. Column PWAT via trapezoidal integration in pressure (Pa): PWAT(mm) = (1/g) * integral(q dp)
    q_lvls = sorted([(int(lvl), fields[("q", str(lvl))]) for lvl in (1000, 850, 700, 500, 300) if ("q", str(lvl)) in fields], reverse=True)
    pwat_in = np.zeros((NY, NX), dtype=np.float32)
    if len(q_lvls) >= 2:
        pwat_mm = np.zeros((NY, NX), dtype=np.float32)
        for i in range(len(q_lvls) - 1):
            p_lo, q_lo = q_lvls[i]
            p_hi, q_hi = q_lvls[i + 1]
            dp_pa = float(p_lo - p_hi) * 100.0
            pwat_mm += 0.5 * (np.maximum(0.0, q_lo) + np.maximum(0.0, q_hi)) * dp_pa / 9.80665
        pwat_in = (pwat_mm / 25.4).astype(np.float32)

    # 2. 850 hPa Moisture Transport (IVT-like proxy: q850 * |V850| * 25000 Pa / g -> kg/(m*s))
    q850 = np.maximum(0.0, fields.get(("q", "850"), np.zeros((NY, NX), dtype=np.float32)))
    u850 = fields.get(("u", "850"), np.zeros((NY, NX), dtype=np.float32))
    v850 = fields.get(("v", "850"), np.zeros((NY, NX), dtype=np.float32))
    spd850 = np.hypot(u850, v850)
    ivt850 = (q850 * spd850 * (25000.0 / 9.80665)).astype(np.float32)

    # 3. Upslope 850 hPa moisture flux (g/kg * m/s * m/km -> positive forcing only)
    if dz_dx is not None and dz_dy is not None:
        upslope_flux = np.maximum(0.0, (u850 * dz_dx + v850 * dz_dy) * (q850 * 1000.0)).astype(np.float32)
    else:
        upslope_flux = np.zeros((NY, NX), dtype=np.float32)

    # 4. 850-500 hPa lapse difference (deg C; >24 C = steep instability)
    if ("t", "850") in fields and ("t", "500") in fields:
        lapse_850_500_c = (fields[("t", "850")] - fields[("t", "500")]).astype(np.float32)
    else:
        lapse_850_500_c = np.full((NY, NX), np.nan, dtype=np.float32)

    # 5. 700-500 hPa mean steering wind speed (knots)
    u7 = fields.get(("u", "700"))
    v7 = fields.get(("v", "700"))
    u5 = fields.get(("u", "500"))
    v5 = fields.get(("v", "500"))
    if u7 is not None and v7 is not None and u5 is not None and v5 is not None:
        flow_700_500_kt = (np.hypot(0.5 * (u7 + u5), 0.5 * (v7 + v5)) * 1.94384).astype(np.float32)
    else:
        flow_700_500_kt = np.full((NY, NX), np.nan, dtype=np.float32)

    out = {
        "pwat_in": np.where(np.isfinite(pwat_in), pwat_in, 0.0).astype(np.float32),
        "ivt850": np.where(np.isfinite(ivt850), ivt850, 0.0).astype(np.float32),
        "upslope_flux": np.where(np.isfinite(upslope_flux), upslope_flux, 0.0).astype(np.float32),
        "lapse_850_500_c": np.where(np.isfinite(lapse_850_500_c), lapse_850_500_c, 0.0).astype(np.float32),
        "flow_700_500_kt": np.where(np.isfinite(flow_700_500_kt), flow_700_500_kt, 0.0).astype(np.float32),
    }
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cfile, **out)
    except Exception:
        pass
    return out




def _enrich_syn_with_pwat_climo(
    syn: Optional[Dict[str, np.ndarray]],
    valid_dt: datetime,
) -> Optional[Dict[str, np.ndarray]]:
    """Adds NARR daily PWAT anomaly (% normal & inches) + grid-co-located lapse/IVT overlaps."""
    if syn is None or "pwat_in" not in syn:
        return syn
    try:
        import met_hydro_features as _mhf
        climo_in = _mhf.get_pwat_climo_0p25_in(valid_dt)
    except Exception:
        climo_in = None
    if climo_in is None or climo_in.shape != syn["pwat_in"].shape:
        return syn
    out = dict(syn)
    pw = np.maximum(0.0, syn["pwat_in"].astype(np.float32))
    c_safe = np.maximum(climo_in.astype(np.float32), 0.16)  # ~4.0 mm mountain winter floor
    pw_anom = (pw - climo_in).astype(np.float32)
    pw_pct = np.clip(100.0 * pw / c_safe, 0.0, 400.0).astype(np.float32)
    pw_exc = np.maximum(0.0, pw_pct - 100.0) / 100.0
    lap = np.maximum(0.0, syn.get("lapse_850_500_c", np.zeros_like(pw)) - 18.0)
    ivt = np.maximum(0.0, syn.get("ivt850", np.zeros_like(pw)))
    out["pwat_anom_in"] = pw_anom
    out["pwat_pct_norm"] = pw_pct
    out["pwat_anom_x_lapse"] = (pw_exc * lap).astype(np.float32)
    out["pwat_anom_x_ivt"] = (pw_exc * np.log1p(ivt / 100.0)).astype(np.float32)
    return out


def _coalesce_ranges(items: List[Tuple[int, int]], max_gap: int = 131072, max_chunk: int = 8_000_000):
    if not items:
        return []
    srt = sorted(items, key=lambda x: x[0])
    chunks = []
    c_start, c_len = srt[0]
    c_end = c_start + c_len
    cur_list = [(c_start, c_len)]
    for off, ln in srt[1:]:
        if off - c_end <= max_gap and (off + ln - c_start) <= max_chunk:
            c_end = max(c_end, off + ln)
            cur_list.append((off, ln))
        else:
            chunks.append((c_start, c_end - 1, cur_list))
            c_start, c_end = off, off + ln
            cur_list = [(off, ln)]
    chunks.append((c_start, c_end - 1, cur_list))
    return chunks


def _fetch_ec_tp_file(rel_path: str, expect_multi: bool = False) -> Optional[np.ndarray]:
    for base in ECMWF_MIRRORS:
        idx_url = f"{base}/{rel_path}.index"
        grib_url = f"{base}/{rel_path}.grib2"
        try:
            ri = _SESSION.get(idx_url, timeout=15)
            if ri.status_code != 200:
                continue
            slices = []
            for ln in ri.text.splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("param") == "tp":
                    slices.append((int(rec["_offset"]), int(rec["_length"])))
            if not slices:
                continue
            chunks = _coalesce_ranges(slices)
            msg_bytes_list: List[bytes] = []

            def _pull_chunk(ch):
                s_b, e_b, sub_items = ch
                rg = _SESSION.get(grib_url, headers={"Range": f"bytes={s_b}-{e_b}"}, timeout=35)
                if rg.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {rg.status_code}")
                buf = rg.content
                return [buf[o - s_b : o - s_b + l] for (o, l) in sub_items]

            with ThreadPoolExecutor(max_workers=min(8, len(chunks))) as ex:
                for parts in ex.map(_pull_chunk, chunks):
                    msg_bytes_list.extend(parts)

            if not msg_bytes_list:
                continue
            if expect_multi and len(msg_bytes_list) > 1:
                try:
                    return _decode_grib_to_inches(b"".join(msg_bytes_list), multi_member=True)
                except Exception:
                    return np.stack([_decode_grib_to_inches(b, multi_member=False) for b in msg_bytes_list], axis=0)
            return _decode_grib_to_inches(msg_bytes_list[0], multi_member=expect_multi)
        except Exception:
            continue
    return None


def fetch_ec_aifs_ens_step(cyc: datetime, step: int) -> Optional[np.ndarray]:
    if step == 0:
        return np.zeros((51, NY, NX), dtype=np.float32)
    cfile = CACHE_DIR / f"ec_aifs_ens51_{cyc.strftime('%Y%m%d%H')}_f{step:03d}.npz"
    if cfile.exists():
        return np.load(cfile)["vals"]
    ymd, hh, stamp = cyc.strftime("%Y%m%d"), cyc.strftime("%H"), cyc.strftime("%Y%m%d%H0000")
    rel_cf = f"{ymd}/{hh}z/aifs-ens/0p25/enfo/{stamp}-{step}h-enfo-cf"
    rel_pf = f"{ymd}/{hh}z/aifs-ens/0p25/enfo/{stamp}-{step}h-enfo-pf"
    with ThreadPoolExecutor(max_workers=2) as ex:
        cf_arr = ex.submit(_fetch_ec_tp_file, rel_cf, False).result()
        pf_arr = ex.submit(_fetch_ec_tp_file, rel_pf, True).result()
    if cf_arr is None and pf_arr is None:
        return None
    parts = []
    if cf_arr is not None:
        parts.append(cf_arr[None, :, :] if cf_arr.ndim == 2 else cf_arr)
    if pf_arr is not None:
        parts.append(pf_arr[None, :, :] if pf_arr.ndim == 2 else pf_arr)
    stack = np.concatenate(parts, axis=0).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cfile, vals=stack)
    return stack


def fetch_ec_aifs_det_step(cyc: datetime, step: int) -> Optional[np.ndarray]:
    if step == 0:
        return np.zeros((NY, NX), dtype=np.float32)
    cfile = CACHE_DIR / f"ec_aifs_det_{cyc.strftime('%Y%m%d%H')}_f{step:03d}.npz"
    if cfile.exists():
        return np.load(cfile)["vals"]
    ymd, hh, stamp = cyc.strftime("%Y%m%d"), cyc.strftime("%H"), cyc.strftime("%Y%m%d%H0000")
    arr = _fetch_ec_tp_file(f"{ymd}/{hh}z/aifs-single/0p25/oper/{stamp}-{step}h-oper-fc", expect_multi=False)
    if arr is not None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cfile, vals=arr)
    return arr


def _fetch_noaa_cum_apcp(grib_url: str, step: int) -> Optional[np.ndarray]:
    if step == 0:
        return np.zeros((NY, NX), dtype=np.float32)
    try:
        ri = _SESSION.get(grib_url + ".idx", timeout=15)
        if ri.status_code != 200 or "APCP" not in ri.text:
            return None
        lines = [ln.strip() for ln in ri.text.splitlines() if ln.strip()]
        cum_range = None
        any_range = None
        for i, ln in enumerate(lines):
            parts = ln.split(":")
            if len(parts) >= 6 and parts[3] == "APCP" and "surface" in parts[4]:
                sb = int(parts[1])
                eb = int(lines[i + 1].split(":")[1]) - 1 if (i + 1 < len(lines) and len(lines[i + 1].split(":")) >= 2 and lines[i + 1].split(":")[1].isdigit()) else None
                any_range = (sb, eb)
                if parts[5].startswith("0-"):
                    cum_range = (sb, eb)
        chosen = cum_range or any_range
        if chosen is None:
            return None
        sb, eb = chosen
        rg = _SESSION.get(grib_url, headers={"Range": f"bytes={sb}-{eb}" if eb is not None else f"bytes={sb}-"}, timeout=25)
        if rg.status_code in (200, 206) and len(rg.content) > 100:
            return _decode_grib_to_inches(rg.content, multi_member=False)
    except Exception:
        return None
    return None


def fetch_aigefs_step(cyc: datetime, step: int, base: str) -> Optional[np.ndarray]:
    if step <= 0:
        return np.zeros((31, NY, NX), dtype=np.float32)
    cfile = CACHE_DIR / f"noaa_aigefs31_6h_{cyc.strftime('%Y%m%d%H')}_f{step:03d}.npz"
    if cfile.exists():
        return np.load(cfile)["vals"]

    ymd, hh = cyc.strftime("%Y%m%d"), cyc.strftime("%H")

    def _one_mem(m: int) -> Optional[np.ndarray]:
        if "nomads.ncep.noaa.gov" in base:
            time.sleep(0.18)
        u = f"{base}/aigefs.{ymd}/{hh}/mem{m:03d}/model/atmos/grib2/aigefs.t{hh}z.sfc.f{step:03d}.grib2"
        return _fetch_noaa_cum_apcp(u, step)

    workers = 14 if "amazonaws.com" in base else 2
    results: Dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one_mem, m): m for m in range(31)}
        for fut in as_completed(futs):
            arr = fut.result()
            if arr is not None:
                results[futs[fut]] = arr

    if len(results) < 10:
        return None
    stack = np.stack([results[k] for k in sorted(results.keys())], axis=0).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cfile, vals=stack)
    return stack


def fetch_aigfs_det_step(cyc: datetime, step: int) -> Optional[np.ndarray]:
    if step == 0:
        return np.zeros((NY, NX), dtype=np.float32)
    cfile = CACHE_DIR / f"noaa_aigfs_det_{cyc.strftime('%Y%m%d%H')}_f{step:03d}.npz"
    if cfile.exists():
        return np.load(cfile)["vals"]
    ymd, hh = cyc.strftime("%Y%m%d"), cyc.strftime("%H")
    for base in AIGFS_BASES:
        u = f"{base}/aigfs.{ymd}/{hh}/model/atmos/grib2/aigfs.t{hh}z.sfc.f{step:03d}.grib2"
        arr = _fetch_noaa_cum_apcp(u, step)
        if arr is not None:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cfile, vals=arr)
            return arr
    return None


def _mpd_need_tier(score: float, active_cells: int = 0) -> str:
    if score >= 72.0 or (score >= 55.0 and active_cells >= 40):
        return "MULTI-MPD"
    if score >= 48.0:
        return "LIKELY MPD"
    if score >= 24.0:
        return "MONITOR"
    return "QUIET"


def _build_conus_clip_geom(land: np.ndarray):
    ys, xs = np.where(land)
    pts = [(float(GRID_LONS[x]), float(GRID_LATS[y])) for y, x in zip(ys, xs)]
    # Gentle outer coastal envelope so coastal contours wrap smoothly without flat truncation
    return MultiPoint(pts).buffer(0.32, resolution=6).simplify(0.06, preserve_topology=True)


def _chaikin_ring(coords: List[Tuple[float, float]], iterations: int = 3) -> List[Tuple[float, float]]:
    if len(coords) < 4:
        return coords
    pts = list(coords[:-1]) if coords[0] == coords[-1] else list(coords)
    if len(pts) < 3:
        return coords
    for _ in range(iterations):
        nxt: List[Tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        pts = nxt
    pts.append(pts[0])
    return pts


def _smooth_geom_chaikin(geom, simplify_tol: float = 0.032, iterations: int = 3):
    if geom is None or geom.is_empty:
        return None
    g = geom.simplify(simplify_tol, preserve_topology=True)
    parts = list(g.geoms) if isinstance(g, MultiPolygon) else ([g] if isinstance(g, Polygon) else [])
    smoothed = []
    for poly in parts:
        if poly.is_empty or poly.area < 0.015:
            continue
        ext = _chaikin_ring(list(poly.exterior.coords), iterations=iterations)
        holes = []
        for h in poly.interiors:
            if Polygon(h).area >= 0.025:
                holes.append(_chaikin_ring(list(h.coords), iterations=iterations))
        sp = Polygon(ext, holes).buffer(0)
        if not sp.is_empty and sp.area >= 0.015:
            smoothed.append(sp)
    if not smoothed:
        return None
    out = unary_union(smoothed).buffer(0)
    return None if out.is_empty else out


def _round_coords(obj, ndigits: int = 3):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [_round_coords(v, ndigits) for v in obj]
    if isinstance(obj, tuple):
        return [_round_coords(v, ndigits) for v in obj]
    if isinstance(obj, dict):
        return {k: _round_coords(v, ndigits) for k, v in obj.items()}
    return obj


def _geom_to_feature(geom, props: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if geom is None or geom.is_empty:
        return None
    g = geom.simplify(0.012, preserve_topology=True)
    if g.is_empty:
        return None
    return {
        "type": "Feature",
        "properties": props,
        "geometry": _round_coords(mapping(g), 3),
    }


def _extract_threshold_geom(
    hi_field: np.ndarray,
    hi_lats: np.ndarray,
    hi_lons: np.ndarray,
    thr: float,
    min_area: float = 0.04,
):
    """Extracts smooth contour polygons >= thr using contourpy (marching squares) or fine-grid shapely fallback."""
    if float(np.max(hi_field)) < thr:
        return None
    polys = []
    used_contourpy = False
    try:
        import contourpy
        cg = contourpy.contour_generator(x=hi_lons, y=hi_lats, z=hi_field, fill_type=contourpy.FillType.OuterOffset)
        pts_list, off_list = cg.filled(float(thr), 1e9)
        used_contourpy = True
        for pts, offs in zip(pts_list, off_list):
            if len(offs) < 2:
                continue
            ext = pts[offs[0]:offs[1]]
            if len(ext) < 4:
                continue
            holes = [pts[offs[k]:offs[k + 1]] for k in range(1, len(offs) - 1) if (offs[k + 1] - offs[k]) >= 4]
            p = Polygon(ext, holes).buffer(0)
            if not p.is_empty and p.area >= min_area:
                polys.append(p)
    except Exception:
        used_contourpy = False

    if not used_contourpy:
        mask = hi_field >= thr
        if not np.any(mask):
            return None
        ys, xs = np.where(mask)
        pts = [(float(hi_lons[x]), float(hi_lats[y])) for y, x in zip(ys, xs)]
        raw = MultiPoint(pts).buffer(0.085, resolution=6).buffer(-0.02, resolution=6)
        parts = list(raw.geoms) if isinstance(raw, MultiPolygon) else ([raw] if isinstance(raw, Polygon) else [])
        polys = [p for p in parts if not p.is_empty and p.area >= min_area]

    if not polys:
        return None
    merged = unary_union(polys).buffer(0)
    return _smooth_geom_chaikin(merged, simplify_tol=0.032, iterations=3)


def _extract_smooth_nested_tiers(
    field_0p25: np.ndarray,
    land: np.ndarray,
    land_clip,
    tiers: List[Tuple[str, float, str, str]],
    halo_deg: float = 0.065,
    min_area: float = 0.045,
) -> List[Dict[str, Any]]:
    """
    Produces smooth, hand-drawn WPC-style nested contours and non-overlapping fill bands.
    tiers: ordered LOWEST -> HIGHEST as [(tier_name, threshold, color_hex, label_str), ...]
    Guarantees strict statistical nesting: every higher tier sits completely inside the
    lower tier with at least `halo_deg` smooth outer margin, and fill bands punch out inner
    tiers via .difference() so colors stay pure and never muddy together.
    """
    clean = np.where(land & np.isfinite(field_0p25), field_0p25, 0.0).astype(np.float32)
    if float(np.max(clean)) < tiers[0][1]:
        return []

    # 4x bilinear upsample (0.25 -> 0.0625 deg) + mild Gaussian smoothing (preserves compact urban peaks)
    scale = 4
    hi_lin = ndimage.zoom(clean, scale, order=1)
    hi_sm = ndimage.gaussian_filter(hi_lin, sigma=1.15)
    hi_field = np.maximum(hi_sm, hi_lin * 0.94).astype(np.float32)
    hi_lats = np.linspace(float(GRID_LATS[0]), float(GRID_LATS[-1]), hi_field.shape[0])
    hi_lons = np.linspace(float(GRID_LONS[0]), float(GRID_LONS[-1]), hi_field.shape[1])

    # 1. Extract smooth contour geometry per tier
    geoms: List[Any] = []
    for idx, (tname, thr, _col, _lbl) in enumerate(tiers):
        ma = min_area if idx == 0 else min_area * 0.65
        g = _extract_threshold_geom(hi_field, hi_lats, hi_lons, thr, min_area=ma)
        geoms.append(g)

    # 2. Enforce strict top-down nesting with smooth visible outer halo (e.g. green strictly inside blue)
    for idx in range(len(tiers) - 2, -1, -1):
        inner = geoms[idx + 1]
        if inner is None or inner.is_empty:
            continue
        halo = inner.buffer(halo_deg, resolution=10)
        if geoms[idx] is None or geoms[idx].is_empty:
            geoms[idx] = _smooth_geom_chaikin(halo, simplify_tol=0.028, iterations=2)
        else:
            combined = unary_union([geoms[idx], halo]).buffer(0)
            geoms[idx] = _smooth_geom_chaikin(combined, simplify_tol=0.028, iterations=2)

    # 3. Gentle clip ONLY far offshore (preserving the coastal blue halo around green)
    if land_clip is not None:
        for idx in range(len(tiers)):
            if geoms[idx] is not None and not geoms[idx].is_empty:
                clip_env = land_clip.buffer(0.08 * (len(tiers) - 1 - idx), resolution=6) if idx < len(tiers) - 1 else land_clip
                clipped = geoms[idx].intersection(clip_env).buffer(0)
                geoms[idx] = None if clipped.is_empty else clipped

    # 4. Build non-overlapping fill bands + full smooth contour outlines (lowest -> highest)
    out: List[Dict[str, Any]] = []
    for idx, (tname, thr, col, lbl) in enumerate(tiers):
        g = geoms[idx]
        if g is None or g.is_empty:
            continue
        inner_union = None
        for j in range(idx + 1, len(tiers)):
            if geoms[j] is not None and not geoms[j].is_empty:
                inner_union = geoms[j] if inner_union is None else unary_union([inner_union, geoms[j]])
        band = g.difference(inner_union).buffer(0) if inner_union is not None else g

        minx, miny, maxx, maxy = g.bounds
        in_box = (
            land
            & (GRID_LATS[:, None] >= miny - 0.25)
            & (GRID_LATS[:, None] <= maxy + 0.25)
            & (GRID_LONS[None, :] >= minx - 0.25)
            & (GRID_LONS[None, :] <= maxx + 0.25)
        )
        pk_val = float(np.max(clean[in_box])) if np.any(in_box) else thr
        c = g.centroid

        props = {"tier": tname, "label": lbl, "color": col, "threshold": thr, "max_val": round(pk_val, 2)}
        outline_gj = _geom_to_feature(g, props)
        band_gj = _geom_to_feature(band, props) if (band is not None and not band.is_empty) else outline_gj
        if outline_gj is None:
            continue
        out.append({
            "tier": tname,
            "prob_pct_label": lbl,
            "color": col,
            "threshold": thr,
            "max_score": round(pk_val, 1),
            "centroid": [round(float(c.y), 2), round(float(c.x), 2)],
            "geojson": outline_gj,
            "band_geojson": band_gj,
        })
    return out


def _extract_ero_polygons(prob_pct: np.ndarray, land: np.ndarray, land_clip) -> List[Dict[str, Any]]:
    ero_tiers = [
        ("SUB",  2.5,  "#388bfd", "2.5-4.9%"),
        ("MRGL", 5.0,  "#2ea043", "5%+"),
        ("SLGT", 15.0, "#e3b341", "15%+"),
        ("MDT",  40.0, "#f85149", "40%+"),
        ("HIGH", 70.0, "#ff4dff", "70%+"),
    ]
    return _extract_smooth_nested_tiers(prob_pct, land, land_clip, ero_tiers, halo_deg=0.075, min_area=0.045)


def _extract_focus_corridors(
    prob_pct: np.ndarray,
    ffw_prob_pct: np.ndarray,
    mpd_grid: np.ndarray,
    max6_p75_grid: np.ndarray,
    train_prob_pct: np.ndarray,
    land: np.ndarray,
    eff_ffg24: np.ndarray,
    eff_ffg6: np.ndarray,
    urb_pct: np.ndarray,
    aifs_ens_24: Optional[np.ndarray],
    aigefs_24: Optional[np.ndarray],
    ec_det_24: Optional[np.ndarray],
    ai_det_24: Optional[np.ndarray],
    cal_p1: np.ndarray,
    cal_p2: np.ndarray,
    cal_p4: np.ndarray,
    ari5_grid: Optional[np.ndarray] = None,
    ari5_prob_pct: Optional[np.ndarray] = None,
    slope_grid: Optional[np.ndarray] = None,
    syn_day: Optional[Dict[str, np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    conn8 = np.ones((3, 3), dtype=int)
    # Surface corridors with either ERO >= 5%, FFW Proxy >= 8%, or MPD Need >= 24
    mask = land & ((prob_pct >= 5.0) | (ffw_prob_pct >= 8.0) | (mpd_grid >= 24.0))
    labeled, nfeat = ndimage.label(mask, structure=conn8)
    areas: List[Dict[str, Any]] = []

    for fid in range(1, nfeat + 1):
        ys, xs = np.where(labeled == fid)
        if len(ys) < 2:
            continue
        peak_prob = float(np.max(prob_pct[ys, xs]))
        peak_ffw = float(np.max(ffw_prob_pct[ys, xs]))
        peak_mpd = float(np.max(mpd_grid[ys, xs]))
        pk_local = int(np.argmax(np.maximum(prob_pct[ys, xs], ffw_prob_pct[ys, xs])))
        py, px = int(ys[pk_local]), int(xs[pk_local])

        if peak_prob >= 70.0:
            tier = "HIGH"
        elif peak_prob >= 40.0:
            tier = "MDT"
        elif peak_prob >= 15.0:
            tier = "SLGT"
        elif peak_prob >= 5.0:
            tier = "MRGL"
        else:
            tier = "SUB"

        def _ens_box_stats(cube: Optional[np.ndarray]) -> Dict[str, Any]:
            if cube is None:
                return {"available": False}
            mem_max = np.max(cube[:, ys, xs], axis=1)
            return {
                "available": True,
                "n_members": int(cube.shape[0]),
                "p50_in": round(float(np.percentile(mem_max, 50)), 2),
                "p75_in": round(float(np.percentile(mem_max, 75)), 2),
                "p90_in": round(float(np.percentile(mem_max, 90)), 2),
                "p95_in": round(float(np.percentile(mem_max, 95)), 2),
                "spread_in": round(float(np.percentile(mem_max, 90) - np.percentile(mem_max, 10)), 2),
                "max_in": round(float(np.max(mem_max)), 2),
            }

        aifs_st = _ens_box_stats(aifs_ens_24)
        aigefs_st = _ens_box_stats(aigefs_24)
        ec_det_pk = round(float(np.max(ec_det_24[ys, xs])), 2) if ec_det_24 is not None else None
        ai_det_pk = round(float(np.max(ai_det_24[ys, xs])), 2) if ai_det_24 is not None else None
        pk_6h = round(float(np.max(max6_p75_grid[ys, xs])), 2)
        pk_train = round(float(np.max(train_prob_pct[ys, xs])), 0)

        flags: List[str] = []
        disp_km = None
        if float(np.max(urb_pct[ys, xs])) >= 35.0:
            flags.append(f"URBAN RUNOFF ({int(round(float(np.max(urb_pct[ys, xs]))))}% IMP)")
        if pk_train >= 25.0:
            flags.append(f"MULTI-6H TRAINING ({int(pk_train)}%)")

        syn_summary: Dict[str, Any] = {}
        if ari5_grid is not None:
            syn_summary["ari5_min_in"] = round(float(np.nanmin(ari5_grid[ys, xs])), 2)
        if ari5_prob_pct is not None:
            pk_ari5 = round(float(np.max(ari5_prob_pct[ys, xs])), 1)
            syn_summary["ari5_prob_pct"] = pk_ari5
            if pk_ari5 >= 20.0:
                flags.append(f"5-YR ARI SIGNAL ({int(round(pk_ari5))}%)")
        if slope_grid is not None:
            syn_summary["slope_max_m_km"] = round(float(np.max(slope_grid[ys, xs])), 1)
        if syn_day is not None:
            pk_pwat = round(float(np.max(syn_day["pwat_in"][ys, xs])), 2)
            pk_ivt = round(float(np.max(syn_day["ivt850"][ys, xs])), 0)
            pk_ups = round(float(np.max(syn_day["upslope_flux"][ys, xs])), 0)
            md_lap = round(float(np.median(syn_day["lapse_850_500_c"][ys, xs])), 1)
            md_flw = round(float(np.median(syn_day["flow_700_500_kt"][ys, xs])), 1)
            syn_summary.update({
                "pwat_max_in": pk_pwat,
                "ivt850_max": pk_ivt,
                "upslope_flux_max": pk_ups,
                "lapse_850_500_c": md_lap,
                "flow_700_500_kt": md_flw,
            })
            if "pwat_pct_norm" in syn_day:
                pk_pwat_pct = round(float(np.max(syn_day["pwat_pct_norm"][ys, xs])), 0)
                pk_pwat_anom = round(float(np.max(syn_day["pwat_anom_in"][ys, xs])), 2)
                pk_pw_lap = round(float(np.max(syn_day["pwat_anom_x_lapse"][ys, xs])), 2)
                pk_pw_ivt = round(float(np.max(syn_day["pwat_anom_x_ivt"][ys, xs])), 2)
                syn_summary.update({
                    "pwat_pct_norm_max": pk_pwat_pct,
                    "pwat_anom_in_max": pk_pwat_anom,
                    "pwat_anom_x_lapse": pk_pw_lap,
                    "pwat_anom_x_ivt": pk_pw_ivt,
                })
                if pk_pwat_pct >= 150.0 and pk_pwat >= 0.80:
                    flags.append(f'ANOMALOUS PWAT ({int(pk_pwat_pct)}% NORM ? {pk_pwat:.2f}")')
                elif pk_pwat >= 1.80:
                    flags.append(f'HIGH PWAT ({pk_pwat:.2f}")')
            elif pk_pwat >= 1.80:
                flags.append(f'HIGH PWAT ({pk_pwat:.2f}")')
            if pk_ups >= 1500.0:
                flags.append("UPSLOPE MOISTURE FLUX")
        if aifs_st.get("available") and aigefs_st.get("available"):
            if aigefs_st["p90_in"] >= 2.5 and aigefs_st["p90_in"] >= aifs_st["p90_in"] * 1.30:
                flags.append("HIGH-END QPF UPSIDE")
            y0, y1 = max(0, int(ys.min()) - 10), min(NY, int(ys.max()) + 11)
            x0, x1 = max(0, int(xs.min()) - 10), min(NX, int(xs.max()) + 11)
            sub_land = land[y0:y1, x0:x1]
            m_aifs = np.where(sub_land, np.mean(aifs_ens_24[:, y0:y1, x0:x1], axis=0), -1.0)
            m_aig = np.where(sub_land, np.mean(aigefs_24[:, y0:y1, x0:x1], axis=0), -1.0)
            ay, ax = np.unravel_index(int(np.argmax(m_aifs)), m_aifs.shape)
            gy, gx = np.unravel_index(int(np.argmax(m_aig)), m_aig.shape)
            dlat = (GRID_LATS[y0 + ay] - GRID_LATS[y0 + gy]) * 111.0
            dlon = (GRID_LONS[x0 + ax] - GRID_LONS[x0 + gx]) * 111.0 * np.cos(np.radians(GRID_LATS[py]))
            disp_km = round(float(np.hypot(dlat, dlon)), 0)
            if disp_km >= 150.0 and float(m_aig[gy, gx]) >= 1.0:
                flags.append(f"SPATIAL DISPLACEMENT ({int(disp_km)} km)")

        areas.append({
            "tier": tier,
            "peak_score": round(peak_prob, 1),
            "ffw_proxy_prob_pct": round(peak_ffw, 1),
            "mpd_need_score": round(peak_mpd, 0),
            "mpd_need_tier": _mpd_need_tier(peak_mpd, len(ys)),
            "peak_6h_p75_in": pk_6h,
            "train_prob_pct": pk_train,
            "center": [round(float(GRID_LATS[py]), 2), round(float(GRID_LONS[px]), 2)],
            "area_cells": int(len(ys)),
            "eff_ffg24_min_in": round(float(np.nanmin(eff_ffg24[ys, xs])), 2),
            "eff_ffg6_min_in": round(float(np.nanmin(eff_ffg6[ys, xs])), 2),
            "peak_urban_pct": round(float(np.max(urb_pct[ys, xs])), 0),
            "cal_prob_1in_pct": round(100.0 * float(np.max(cal_p1[ys, xs])), 0),
            "cal_prob_2in_pct": round(100.0 * float(np.max(cal_p2[ys, xs])), 0),
            "cal_prob_4in_pct": round(100.0 * float(np.max(cal_p4[ys, xs])), 0),
            "prob_ffg_pct": round(peak_prob, 1),
            "aifs_ens": aifs_st,
            "aigefs": aigefs_st,
            "ec_aifs_det_in": ec_det_pk,
            "noaa_aigfs_det_in": ai_det_pk,
            "displacement_km": disp_km,
            "synoptics": syn_summary,
            "flags": flags,
        })

    areas.sort(key=lambda x: (x["mpd_need_score"], x["peak_score"]), reverse=True)
    return areas[:5]


def run_ai_ero_scan(use_wn3: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    now_utc = datetime.now(timezone.utc)
    shift_phase, shift_note, lead_cyc, ero_days = _determine_wpc_shift_and_days(now_utc)
    d1_start = ero_days[0]["start_dt"]
    d5_end = ero_days[-1]["end_dt"]

    print(f"=== WPC Days 1-5 AI ERO + FFW Proxy + MPD Need (v4) @ {now_utc.strftime('%Y-%m-%d %H:%MZ')} ===")
    print(f"  Shift Phase       : {shift_phase} (lead cycle {lead_cyc.strftime('%Y-%m-%d %HZ')})")
    land, eff_ffg24, eff_ffg6, urb_pct, ffg_src = _load_conus_hydrology(now_utc)
    land_clip = _build_conus_clip_geom(land)
    print(f"  CONUS hydrology: {int(land.sum())} cells ({ffg_src})")

    # 1. Discover latest complete cycles
    ec_ens_cyc = None
    for c in _recent_cycles(now_utc, hours=(0, 12), count=4):
        if c > d1_start:
            continue
        need_end = int((d5_end - c).total_seconds() // 3600)
        if need_end <= 144:
            ymd, hh, stp = c.strftime("%Y%m%d"), c.strftime("%H"), c.strftime("%Y%m%d%H0000")
            try:
                if _SESSION.head(f"{ECMWF_MIRRORS[0]}/{ymd}/{hh}z/aifs-ens/0p25/enfo/{stp}-{need_end}h-enfo-cf.index", timeout=10).status_code == 200:
                    ec_ens_cyc = c
                    break
            except Exception:
                continue

    ec_det_cyc = None
    for c in _recent_cycles(now_utc, hours=(0, 6, 12, 18), count=5):
        if c > d1_start:
            continue
        need_end = int((d5_end - c).total_seconds() // 3600)
        if need_end <= 144:
            ymd, hh, stp = c.strftime("%Y%m%d"), c.strftime("%H"), c.strftime("%Y%m%d%H0000")
            try:
                if _SESSION.head(f"{ECMWF_MIRRORS[0]}/{ymd}/{hh}z/aifs-single/0p25/oper/{stp}-{need_end}h-oper-fc.index", timeout=10).status_code == 200:
                    ec_det_cyc = c
                    break
            except Exception:
                continue

    aigefs_cyc = None
    aigefs_base = None
    cand_cycles = [c for c in _recent_cycles(now_utc, hours=(0, 6, 12, 18), count=8) if c <= d1_start]
    for base in AIGEFS_BASES:
        for c in cand_cycles:
            need_end = int((d5_end - c).total_seconds() // 3600)
            ymd, hh = c.strftime("%Y%m%d"), c.strftime("%H")
            u = f"{base}/aigefs.{ymd}/{hh}/mem000/model/atmos/grib2/aigefs.t{hh}z.sfc.f{need_end:03d}.grib2.idx"
            try:
                r = _SESSION.get(u, timeout=10)
                if r.status_code == 200 and "APCP" in r.text:
                    aigefs_cyc, aigefs_base = c, base
                    break
            except Exception:
                continue
        if aigefs_cyc is not None:
            break

    aigfs_cyc = None
    for c in cand_cycles:
        need_end = int((d5_end - c).total_seconds() // 3600)
        ymd, hh = c.strftime("%Y%m%d"), c.strftime("%H")
        for b in AIGFS_BASES:
            try:
                if _SESSION.get(f"{b}/aigfs.{ymd}/{hh}/model/atmos/grib2/aigfs.t{hh}z.sfc.f{need_end:03d}.grib2.idx", timeout=10).status_code == 200:
                    aigfs_cyc = c
                    break
            except Exception:
                continue
        if aigfs_cyc is not None:
            break

    print(f"  EC-AIFS-ENS (51m) : {ec_ens_cyc.strftime('%Y-%m-%d %HZ') if ec_ens_cyc else 'NONE'}")
    print(f"  EC-AIFS Det (1m)  : {ec_det_cyc.strftime('%Y-%m-%d %HZ') if ec_det_cyc else 'NONE'}")
    print(f"  NOAA AIGEFS (31m) : {aigefs_cyc.strftime('%Y-%m-%d %HZ') if aigefs_cyc else 'NONE'}")
    print(f"  NOAA AIGFS  (1m)  : {aigfs_cyc.strftime('%Y-%m-%d %HZ') if aigfs_cyc else 'NONE'}")

    boundaries = [d["start_dt"] for d in ero_days] + [d5_end]

    ec_ens_cum: Dict[datetime, np.ndarray] = {}
    if ec_ens_cyc is not None:
        for dt in boundaries:
            arr = fetch_ec_aifs_ens_step(ec_ens_cyc, int((dt - ec_ens_cyc).total_seconds() // 3600))
            if arr is not None:
                ec_ens_cum[dt] = arr

    ec_det_cum: Dict[datetime, np.ndarray] = {}
    if ec_det_cyc is not None:
        for dt in boundaries:
            arr = fetch_ec_aifs_det_step(ec_det_cyc, int((dt - ec_det_cyc).total_seconds() // 3600))
            if arr is not None:
                ec_det_cum[dt] = arr

    aigefs_6h: Dict[datetime, np.ndarray] = {}
    if aigefs_cyc is not None and aigefs_base is not None:
        steps_6h = [d["start_dt"] + timedelta(hours=6 * k) for d in ero_days for k in range(1, max(1, int(d.get("window_hours", 24) // 6)) + 1)]
        for dt in steps_6h:
            arr = fetch_aigefs_step(aigefs_cyc, int((dt - aigefs_cyc).total_seconds() // 3600), aigefs_base)
            if arr is not None:
                aigefs_6h[dt] = arr

    aigfs_cum: Dict[datetime, np.ndarray] = {}
    if aigfs_cyc is not None:
        for dt in boundaries:
            arr = fetch_aigfs_det_step(aigfs_cyc, int((dt - aigfs_cyc).total_seconds() // 3600))
            if arr is not None:
                aigfs_cum[dt] = arr

    wn3_ero = {"active": False, "days": {}}
    if use_wn3:
        try:
            import wn3_engine as _w3e
            wn3_ero = _w3e.fetch_wn3_synoptic_ero_5day(ero_days, verbose=True)
        except Exception as _w3_exc:
            print(f"  WeatherNext 3 Synoptic: skipped ({str(_w3_exc)[:90]})")

    # 2. Compute ERO First-Guess, FFW Proxy Prob, and MPD Need Score per Day
    ari5_grid, slope_grid, dz_dx, dz_dy = _load_static_ari_slope()
    ari5_thr_grid = np.where(land, ari5_grid, 999.0)[None, :, :] if ari5_grid is not None else None
    if ari5_grid is not None:
        print(f'  CONUS 5-yr ARI+Slope: loaded ({float(np.nanmedian(ari5_grid[land])):.2f}" median 5yr-24h ARI)')

    # Mid-day AIFS-Single synoptic ingredients + shared NARR daily PWAT anomaly bridge
    ec_syn_by_day: Dict[datetime, Optional[Dict[str, np.ndarray]]] = {}
    if ec_det_cyc is not None:
        def _grab_syn(day_obj):
            s_dt_k = day_obj["start_dt"]
            mid_dt = s_dt_k + timedelta(hours=max(6, int(day_obj.get("window_hours", 24) // 2)))
            stp = max(6, int(round((mid_dt - ec_det_cyc).total_seconds() / 3600.0 / 6.0) * 6))
            sdict = fetch_ec_aifs_synoptics(ec_det_cyc, stp, dz_dx, dz_dy)
            return s_dt_k, _enrich_syn_with_pwat_climo(sdict, mid_dt)
        with ThreadPoolExecutor(max_workers=5) as ex:
            for s_dt_k, sdict in ex.map(_grab_syn, ero_days):
                ec_syn_by_day[s_dt_k] = sdict

    days_out: List[Dict[str, Any]] = []
    thr24_grid = np.where(land, eff_ffg24, 999.0)[None, :, :]
    thr6_grid = np.where(land, eff_ffg6, 999.0)[None, :, :]

    # Soil + urban flashiness factor (damps slow stratiform over rural sandy soils; boosts urban/low-FFG basins)
    ffg6_safe = np.where(land, eff_ffg6, 4.0)
    flash_factor = np.clip(
        0.58
        + 0.34 * np.clip((3.8 - ffg6_safe) / 2.2, 0.0, 1.0)
        + 0.32 * np.clip(urb_pct / 70.0, 0.0, 1.0),
        0.55,
        1.18,
    ).astype(np.float32)

    print("\n=== Days 1-5 Operational Summary (ERO First-Guess | FFW Proxy | MPD Need) ===")
    for _d_idx, d in enumerate(ero_days, 1):
        s_dt, e_dt = d["start_dt"], d["end_dt"]
        aifs_24 = np.where(land[None, :, :], np.maximum(0.0, ec_ens_cum[e_dt] - ec_ens_cum[s_dt]), 0.0) if (s_dt in ec_ens_cum and e_dt in ec_ens_cum) else None
        ec_det_24 = np.where(land, np.maximum(0.0, ec_det_cum[e_dt] - ec_det_cum[s_dt]), 0.0) if (s_dt in ec_det_cum and e_dt in ec_det_cum) else None
        ai_det_24 = np.where(land, np.maximum(0.0, aigfs_cum[e_dt] - aigfs_cum[s_dt]), 0.0) if (s_dt in aigfs_cum and e_dt in aigfs_cum) else None

        n_6h_blocks = max(1, int(d.get("window_hours", 24) // 6))
        day_6h_dts = [s_dt + timedelta(hours=6 * k) for k in range(1, n_6h_blocks + 1)]
        if all(t in aigefs_6h for t in day_6h_dts):
            n_min = min(aigefs_6h[t].shape[0] for t in day_6h_dts)
            slices_6h = np.stack([np.where(land[None, :, :], aigefs_6h[t][:n_min], 0.0) for t in day_6h_dts], axis=0).astype(np.float32)
            aigefs_24 = np.sum(slices_6h, axis=0).astype(np.float32)
            aigefs_max6 = np.max(slices_6h, axis=0).astype(np.float32)
            aigefs_persist = np.sum(slices_6h >= 0.75, axis=0)  # 0..4 six-hour heavy periods per member
            train_prob = np.mean(aigefs_persist >= 2, axis=0).astype(np.float32)
            max6_p75_grid = np.percentile(aigefs_max6, 75, axis=0).astype(np.float32)
        else:
            aigefs_24 = None
            aigefs_max6 = None
            train_prob = np.zeros((NY, NX), dtype=np.float32)
            max6_p75_grid = np.zeros((NY, NX), dtype=np.float32)

        win_hr = int(d.get("window_hours", 24))
        win_thr_grid = np.maximum(thr6_grid, thr24_grid * 0.92) if win_hr < 24 else thr24_grid
        win_deluge = 4.25 if win_hr < 24 else 4.75

        def _nb_ffg24_prob(cube: Optional[np.ndarray]) -> np.ndarray:
            if cube is None:
                return np.zeros((NY, NX), dtype=np.float32)
            ex = land[None, :, :] & (((cube * 1.18) >= win_thr_grid) | (cube >= win_deluge))
            if ari5_thr_grid is not None:
                # Pair FFG with 5-yr 24h ARI (guards against RFC FFG regional seams)
                ex = ex | (land[None, :, :] & (cube >= 1.75) & ((cube * 1.15) >= ari5_thr_grid))
            nb = ndimage.maximum_filter(ex.astype(np.uint8), size=(1, 3, 3))
            return np.mean(nb, axis=0).astype(np.float32)

        def _nb_ari5_prob(cube: Optional[np.ndarray]) -> np.ndarray:
            if cube is None or ari5_thr_grid is None:
                return np.zeros((NY, NX), dtype=np.float32)
            ex = land[None, :, :] & (cube >= 1.50) & ((cube * 1.15) >= ari5_thr_grid)
            return np.mean(ndimage.maximum_filter(ex.astype(np.uint8), size=(1, 3, 3)), axis=0).astype(np.float32)

        wn3_d = (wn3_ero.get("days") or {}).get(s_dt) if wn3_ero.get("active") else None
        # Apply WN3 T2m liquid-rain phase mask (floor 0.15 for mixed/melt uncertainty) to prevent pure snow EROs
        rain_gate = None
        if wn3_d is not None and "rain_frac" in wn3_d:
            rf = np.clip(wn3_d["rain_frac"], 0.0, 1.0).astype(np.float32)
            rain_gate = np.where(rf >= 0.70, 1.0, np.clip(0.15 + 0.85 * (rf / 0.70), 0.15, 1.0)).astype(np.float32)

        def _wn3_quantile_nb_prob(q50: np.ndarray, q75: np.ndarray, q90: np.ndarray, thr_2d: np.ndarray, scale: float = 1.15, deluge: float = 4.75) -> np.ndarray:
            n50 = ndimage.maximum_filter(np.where(land, q50, 0.0), size=3)
            n75 = ndimage.maximum_filter(np.where(land, q75, 0.0), size=3)
            n90 = ndimage.maximum_filter(np.where(land, q90, 0.0), size=3)
            t_eff = np.minimum(thr_2d / scale, deluge)
            p = np.zeros((NY, NX), dtype=np.float32)
            # Continuous exceedance probability across p50 / p75 / p90
            m_hi = land & (n50 >= t_eff)
            p = np.where(m_hi, np.clip(0.50 + 0.45 * np.clip((n50 - t_eff) / np.maximum(t_eff, 0.5), 0.0, 1.0), 0.50, 0.95), p)
            m_mid = land & (~m_hi) & (n75 >= t_eff)
            p = np.where(m_mid, 0.25 + 0.25 * np.clip((n75 - t_eff) / np.maximum(n75 - n50, 0.10), 0.0, 1.0), p)
            m_lo = land & (~m_hi) & (~m_mid) & (n90 >= t_eff)
            p = np.where(m_lo, 0.10 + 0.15 * np.clip((n90 - t_eff) / np.maximum(n90 - n75, 0.10), 0.0, 1.0), p)
            m_tail = land & (~m_hi) & (~m_mid) & (~m_lo) & (n90 >= 0.80 * t_eff) & (n90 >= 0.75)
            p = np.where(m_tail, 0.10 * np.clip((n90 - 0.80 * t_eff) / np.maximum(0.20 * t_eff, 0.10), 0.0, 1.0), p)
            return np.where(land, p, 0.0).astype(np.float32)

        pa_nb = _nb_ffg24_prob(aifs_24)
        pg_nb = _nb_ffg24_prob(aigefs_24)
        if rain_gate is not None:
            pa_nb = (pa_nb * rain_gate).astype(np.float32)
            pg_nb = (pg_nb * rain_gate).astype(np.float32)
        pw_nb = None
        pw_ffg6_nb = None
        if wn3_d is not None:
            thr_2d = win_thr_grid[0]
            if ari5_thr_grid is not None:
                thr_2d = np.minimum(thr_2d, np.maximum(1.75, ari5_thr_grid[0]))
            pw_nb = _wn3_quantile_nb_prob(wn3_d["q24_p50_liq"], wn3_d["q24_p75_liq"], wn3_d["q24_p90_liq"], thr_2d, scale=1.15, deluge=win_deluge)
            q6_p50_est = np.maximum(0.0, wn3_d["max6_p75_liq"] * 0.75)
            pw_ffg6_nb = _wn3_quantile_nb_prob(q6_p50_est, wn3_d["max6_p75_liq"], wn3_d["max6_p90_liq"], thr6_grid[0], scale=1.22, deluge=3.25)
        pa_ari5 = _nb_ari5_prob(aifs_24)
        pg_ari5 = _nb_ari5_prob(aigefs_24)
        ari5_prob_pct = (100.0 * (0.50 * pa_ari5 + 0.50 * pg_ari5 if (aifs_24 is not None and aigefs_24 is not None) else np.maximum(pa_ari5, pg_ari5))).astype(np.float32)

        # 6-hr burst exceedance vs WPC 6h FFG + NLCD urban cap (1.25x sub-grid convective rate factor)
        if aigefs_max6 is not None:
            ex6 = land[None, :, :] & (((aigefs_max6 * 1.25) >= thr6_grid) | (aigefs_max6 >= 3.25))
            p_ffg6_nb = np.mean(ndimage.maximum_filter(ex6.astype(np.uint8), size=(1, 3, 3)), axis=0).astype(np.float32)
        else:
            p_ffg6_nb = np.zeros((NY, NX), dtype=np.float32)

        def _qpf_probs(cube: Optional[np.ndarray]):
            if cube is None:
                z = np.zeros((NY, NX), dtype=np.float32)
                return z, z, z
            return (
                np.mean(cube >= 1.0, axis=0).astype(np.float32),
                np.mean(cube >= 2.0, axis=0).astype(np.float32),
                np.mean(cube >= 4.0, axis=0).astype(np.float32),
            )

        a1, a2, a4 = _qpf_probs(aifs_24)
        g1, g2, g4 = _qpf_probs(aigefs_24)

        if aifs_24 is not None and aigefs_24 is not None:
            aifs_sig = np.maximum(
                np.mean(aifs_24 >= 0.75, axis=0),
                np.clip(np.percentile(aifs_24, 75, axis=0) / 1.25, 0.0, 1.0),
            ).astype(np.float32)
            anchor_w = np.clip(0.15 + 0.85 * np.clip(ndimage.gaussian_filter(aifs_sig, sigma=0.8) / 0.30, 0.0, 1.0), 0.15, 1.0)
            if pw_nb is not None and pw_ffg6_nb is not None:
                cal_ero_raw = 100.0 * (0.40 * pa_nb + 0.35 * (pg_nb * anchor_w) + 0.25 * pw_nb)
                p6_combo = 0.65 * (p_ffg6_nb * anchor_w) + 0.35 * pw_ffg6_nb
                ffw_raw = 100.0 * (0.58 * p6_combo + 0.42 * (cal_ero_raw / 100.0) * flash_factor)
            else:
                cal_ero_raw = 100.0 * (0.50 * pa_nb + 0.50 * (pg_nb * anchor_w))
                ffw_raw = 100.0 * (0.58 * (p_ffg6_nb * anchor_w) + 0.42 * (cal_ero_raw / 100.0) * flash_factor)
            train_gated = train_prob * anchor_w
            cal_p1 = 0.65 * a1 + 0.35 * g1
            cal_p2 = 0.55 * a2 + 0.45 * (g2 * anchor_w)
            cal_p4 = 0.40 * a4 + 0.60 * (g4 * anchor_w)
        elif aifs_24 is not None:
            cal_ero_raw = 100.0 * pa_nb
            ffw_raw = cal_ero_raw * flash_factor * 0.90
            train_gated = np.zeros((NY, NX), dtype=np.float32)
            cal_p1, cal_p2, cal_p4 = a1, a2, a4
        else:
            cal_ero_raw = 100.0 * pg_nb
            ffw_raw = 100.0 * (0.58 * p_ffg6_nb + 0.42 * pg_nb * flash_factor)
            train_gated = train_prob
            cal_p1, cal_p2, cal_p4 = g1, g2, g4

        prob_sm = np.where(land, np.clip(ndimage.gaussian_filter(cal_ero_raw, sigma=0.75), 0.0, 100.0), 0.0).astype(np.float32)
        ffw_prob_sm = np.where(land, np.clip(ndimage.gaussian_filter(ffw_raw, sigma=0.65), 0.0, 95.0), 0.0).astype(np.float32)
        train_prob_pct = np.where(land, np.clip(ndimage.gaussian_filter(100.0 * train_gated, sigma=0.7), 0.0, 100.0), 0.0).astype(np.float32)

        # MPD Need Score (0-100): rate/FFW proxy + ERO prob + multi-6hr persistence + mesoscale footprint coherence
        coherence = ndimage.uniform_filter(((prob_sm >= 5.0) | (ffw_prob_sm >= 8.0)).astype(np.float32), size=5)
        active_gate = np.clip(np.maximum(prob_sm, ffw_prob_sm) / 8.0, 0.0, 1.0)
        mpd_raw = (
            0.45 * np.clip(ffw_prob_sm * 1.55, 0.0, 100.0)
            + 0.25 * np.clip(prob_sm * 1.45, 0.0, 100.0)
            + 0.15 * train_prob_pct
            + 0.15 * (100.0 * coherence)
        ) * active_gate
        mpd_grid = np.where(land, np.clip(ndimage.gaussian_filter(mpd_raw, sigma=0.8), 0.0, 100.0), 0.0).astype(np.float32)

        ero_polys = _extract_ero_polygons(prob_sm, land, land_clip)
        aifs_p75_2d = np.percentile(aifs_24, 75, axis=0).astype(np.float32) if aifs_24 is not None else np.zeros((NY, NX), dtype=np.float32)
        aigefs_p75_2d = np.percentile(aigefs_24, 75, axis=0).astype(np.float32) if aigefs_24 is not None else np.zeros((NY, NX), dtype=np.float32)
        qpf_tiers = [
            ('0.5"', 0.50, "#388bfd", '0.50-0.74"'),
            ('0.75"', 0.75, "#2ea043", '0.75-1.49"'),
            ('1.5"', 1.50, "#e3b341", '1.50-2.49"'),
            ('2.5"', 2.50, "#f85149", '2.50-3.99"'),
            ('4.0"+', 4.00, "#ff4dff", '4.00"+'),
        ]
        smooth_layers = {
            "score": ero_polys,
            "ffw_prob": _extract_smooth_nested_tiers(
                ffw_prob_sm, land, land_clip,
                [("LOW", 2.5, "#388bfd", "2.5-9%"), ("MOD", 10.0, "#2ea043", "10-24%"), ("ELEV", 25.0, "#e3b341", "25-44%"), ("HIGH", 45.0, "#f85149", "45-69%"), ("EXT", 70.0, "#ff4dff", "70%+")],
                halo_deg=0.065, min_area=0.045,
            ),
            "mpd_need": _extract_smooth_nested_tiers(
                mpd_grid, land, land_clip,
                [("WATCH", 18.0, "#388bfd", "18-23"), ("MONITOR", 24.0, "#2ea043", "24-47"), ("LIKELY", 48.0, "#f0883e", "48-71"), ("MULTI", 72.0, "#f85149", "72-84"), ("EXTREME", 85.0, "#ff4dff", "85+")],
                halo_deg=0.065, min_area=0.05,
            ),
            "p2": _extract_smooth_nested_tiers(
                100.0 * cal_p2, land, land_clip,
                [("5%", 5.0, "#388bfd", "5-9%"), ("10%", 10.0, "#2ea043", "10-24%"), ("25%", 25.0, "#e3b341", "25-44%"), ("45%", 45.0, "#f85149", "45-69%"), ("70%", 70.0, "#ff4dff", "70%+")],
                halo_deg=0.06, min_area=0.06,
            ),
            "aifs_p75": _extract_smooth_nested_tiers(aifs_p75_2d, land, land_clip, qpf_tiers, halo_deg=0.055, min_area=0.08),
            "aigefs_p75": _extract_smooth_nested_tiers(aigefs_p75_2d, land, land_clip, qpf_tiers, halo_deg=0.055, min_area=0.08),
            "wn3_p75": _extract_smooth_nested_tiers(np.where(land, wn3_d["q24_p75_liq"], 0.0).astype(np.float32) if wn3_d is not None else np.zeros((NY, NX), dtype=np.float32), land, land_clip, qpf_tiers, halo_deg=0.055, min_area=0.08),
        }
        corridors = _extract_focus_corridors(
            prob_sm, ffw_prob_sm, mpd_grid, max6_p75_grid, train_prob_pct,
            land, eff_ffg24, eff_ffg6, urb_pct,
            aifs_24, aigefs_24, ec_det_24, ai_det_24, cal_p1, cal_p2, cal_p4,
            ari5_grid=ari5_grid,
            ari5_prob_pct=ari5_prob_pct,
            slope_grid=slope_grid,
            syn_day=ec_syn_by_day.get(s_dt),
        )
        _ero_cal_path = ROOT / "models" / "ai_ero_calibrator_v1.joblib"
        if _ero_cal_path.exists() and corridors:
            try:
                import joblib as _jl
                from train_ai_ero_ml import predict_corridor_prob as _pred_ero_ml
                _ero_bundle = _jl.load(_ero_cal_path)
                if _ero_bundle.get("production_ready"):
                    for _cor in corridors:
                        _cor["ml_cal_ero_prob_pct"] = _pred_ero_ml(_ero_bundle, _cor, _d_idx, s_dt.strftime("%Y-%m-%dT%H:%MZ"))
            except Exception:
                pass

        # Compact heatmap cells: widens blue tier to 2.5% for both ERO and FFW Proxy, >=18 for MPD Need
        hy, hx = np.where(land & ((prob_sm >= 2.5) | (ffw_prob_sm >= 2.5) | (mpd_grid >= 18.0) | (cal_p2 >= 0.15)))
        heatmap = [
            [
                round(float(GRID_LATS[y]), 2),
                round(float(GRID_LONS[x]), 2),
                round(float(prob_sm[y, x]), 1),
                round(100.0 * float(cal_p2[y, x]), 0),
                round(float(np.percentile(aifs_24[:, y, x], 75)), 2) if aifs_24 is not None else 0.0,
                round(float(np.percentile(aigefs_24[:, y, x], 75)), 2) if aigefs_24 is not None else 0.0,
                round(float(ffw_prob_sm[y, x]), 1),
                round(float(mpd_grid[y, x]), 0),
                round(float(max6_p75_grid[y, x]), 2),
            ]
            for y, x in zip(hy, hx)
        ]

        def _conus_peak(grid2d: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
            if grid2d is None:
                return None
            iy, ix = np.unravel_index(int(np.argmax(grid2d)), grid2d.shape)
            return {"max_in": round(float(grid2d[iy, ix]), 2), "lat": round(float(GRID_LATS[iy]), 2), "lon": round(float(GRID_LONS[ix]), 2)}

        pk_aifs_p75 = _conus_peak(np.percentile(aifs_24, 75, axis=0) if aifs_24 is not None else None)
        pk_aig_p75 = _conus_peak(np.percentile(aigefs_24, 75, axis=0) if aigefs_24 is not None else None)
        pk_ec_det = _conus_peak(ec_det_24)
        pk_ai_det = _conus_peak(ai_det_24)
        pk_wn3_p75 = _conus_peak(np.where(land, wn3_d["q24_p75_liq"], 0.0) if wn3_d is not None else None)

        top_prob = round(float(np.max(prob_sm)), 1)
        top_ffw = round(float(np.max(ffw_prob_sm)), 1)
        top_mpd = round(float(np.max(mpd_grid)), 0)
        mpd_active_cells = int(np.sum(land & (mpd_grid >= 35.0)))
        day_mpd_tier = _mpd_need_tier(top_mpd, mpd_active_cells)
        top_6h = round(float(np.max(max6_p75_grid)), 2)

        # Official ERO tier requires >=5% polygon
        poly_tiers = [p["tier"] for p in ero_polys]
        top_tier = "HIGH" if "HIGH" in poly_tiers else ("MDT" if "MDT" in poly_tiers else ("SLGT" if "SLGT" in poly_tiers else ("MRGL" if "MRGL" in poly_tiers else "NONE")))

        days_out.append({
            "day": d["day"],
            "label": d["label"],
            "window_hours": win_hr,
            "valid_start_utc": d["valid_start_utc"],
            "valid_end_utc": d["valid_end_utc"],
            "max_ero_tier": top_tier,
            "max_ero_prob_pct": top_prob,
            "max_ffw_prob_pct": top_ffw,
            "mpd_need_score": top_mpd,
            "mpd_need_tier": day_mpd_tier,
            "max_6h_p75_in": top_6h,
            "n_aifs_ens": int(aifs_24.shape[0]) if aifs_24 is not None else 0,
            "n_aigefs": int(aigefs_24.shape[0]) if aigefs_24 is not None else 0,
            "conus_peaks": {
                "aifs_ens_p75": pk_aifs_p75,
                "aigefs_p75": pk_aig_p75,
                "ec_aifs_det": pk_ec_det,
                "noaa_aigfs_det": pk_ai_det,
                "wn3_p75": pk_wn3_p75,
            },
            "focus_corridors": corridors,
            "ero_polygons": ero_polys,
            "smooth_layers": smooth_layers,
            "heatmap_cells": heatmap,
        })

        n_mrgl_plus = sum(1 for p in ero_polys if p["tier"] != "SUB")
        print(
            f"  {d['label']} ({d['valid_start_utc'][5:13]}->{d['valid_end_utc'][5:13]}) | "
            f"ERO={top_tier:4s} ({top_prob:4.1f}%, {n_mrgl_plus} MRGL+ / {len(ero_polys)} smooth) | "
            f"FFW Proxy={top_ffw:4.1f}% (6h p75={top_6h:.2f}\") | "
            f"MPD Need={int(top_mpd):2d} ({day_mpd_tier})"
        )

    payload = {
        "generated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.time() - t0, 2),
        "calibration_version": "v4-shift-aware-smooth-ero",
        "shift_phase": shift_phase,
        "shift_note": shift_note,
        "lead_cycle_utc": lead_cyc.strftime("%Y-%m-%dT%H:00Z"),
        "ffg_mask_source": ffg_src,
        "cycles": {
            "ec_aifs_ens": ec_ens_cyc.strftime("%Y-%m-%dT%H:00Z") if ec_ens_cyc else None,
            "ec_aifs_det": ec_det_cyc.strftime("%Y-%m-%dT%H:00Z") if ec_det_cyc else None,
            "noaa_aigefs": aigefs_cyc.strftime("%Y-%m-%dT%H:00Z") if aigefs_cyc else None,
            "noaa_aigfs_det": aigfs_cyc.strftime("%Y-%m-%dT%H:00Z") if aigfs_cyc else None,
            "weathernext3": wn3_ero.get("init_utc") if wn3_ero.get("active") else None,
        },
        "wn3_active": bool(wn3_ero.get("active")),
        "total_members": (days_out[0]["n_aifs_ens"] if days_out else 0) + (days_out[0]["n_aigefs"] if days_out else 0),
        "days": days_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
    if _IS_CI_ENV:
        try:
            import passive_ml_flywheel as _pmf
            _pmf.record_and_verify_ai_ero(payload, verbose=True)
        except Exception as _exc:
            print(f'  [Flywheel] AI ERO ledger hook warning: {_exc}')
    print(f"\n[OK] Saved {OUT_PATH.name} ({OUT_PATH.stat().st_size / 1024:.1f} KB) in {payload['elapsed_sec']}s")
    return payload


if __name__ == "__main__":
    run_ai_ero_scan()
