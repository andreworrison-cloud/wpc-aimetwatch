"""
met_hydro_features.py ? Shared, Train/Serve-Identical Physical Feature Engine

Single source of truth for BOTH historical ML backfill (2020-2026) and live operational
inference (tle_qpf_engine.py / metwatch_web.py / Days 1-5 AI-ERO):
  1. MRMS FLASH 1-km -> 0.1-deg block-max / block-mean hydrology (NCEP live + IEM MTArchive).
  2. HRRR f00 3-km analysis -> 0.1-deg mesoscale environment, NARR PWAT anomalies, MUCAPE,
     Warm-Cloud Depth, 850-hPa MFC, 10-m surface convergence, 700-hPa omega, Corfidi speed,
     and grid-co-located PWAT-anomaly x MUCAPE x forcing overlap indices.
  3. NOAA/CIMSS LightningCast v2 (ABI + MRMS) GOES-East/West GeoJSON convective initiation.
"""
from __future__ import annotations

import gzip
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import eccodes
import numpy as np
import requests
from scipy import ndimage
from shapely.geometry import Polygon, shape

import tle_qpf_engine as tqe

FLASH_PRODUCTS = (
    "CREST_MAXUNITSTREAMFLOW",
    "CREST_MAXSOILSAT",
    "QPE_FFGMAX",
    "QPE_ARIMAX",
)

NCEP_FLASH_BASE = "https://mrms.ncep.noaa.gov/2D/FLASH"
IEM_FLASH_BASE = "https://mtarchive.geol.iastate.edu"
HRRR_S3_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
REALEARTH_SHAPES_URL = "https://realearth.ssec.wisc.edu/api/shapes"
PWAT_CLIMO_PATH = Path(__file__).resolve().parent / "benchmark_results" / "narr_pwat_daily_climo_0p1.npz"

_PWAT_CLIMO_MEM: Optional[np.ndarray] = None
_SESSION_MEM: Optional[requests.Session] = None

# Exact HRRR f00 .idx variable keys (verified across 2020-2026; 17 in wrfsfcf00, 2 in wrfprsf00)
HRRR_SFC_KEYS = {
    "pwat": ":PWAT:entire atmosphere",
    "mucape": ":CAPE:255-0 mb",
    "mucin": ":CIN:255-0 mb",
    "hgt_0c": ":HGT:0C isotherm",
    "hgt_sfc": ":HGT:surface",
    "t2m": ":TMP:2 m above",
    "td2m": ":DPT:2 m above",
    "u10": ":UGRD:10 m above",
    "v10": ":VGRD:10 m above",
    "u850": ":UGRD:850 mb",
    "v850": ":VGRD:850 mb",
    "u700": ":UGRD:700 mb",
    "v700": ":VGRD:700 mb",
    "u500": ":UGRD:500 mb",
    "v500": ":VGRD:500 mb",
    "u300": ":UGRD:300 mb",
    "v300": ":VGRD:300 mb",
}

HRRR_PRS_KEYS = {
    "q850": ":SPFH:850 mb",
    "w700": ":VVEL:700 mb",
}


def _get_session() -> requests.Session:
    global _SESSION_MEM
    if _SESSION_MEM is None:
        from urllib3.util.retry import Retry
        s = requests.Session()
        s.headers["User-Agent"] = "WPC-MetWatch-Pilot/2.0"
        retry = Retry(
            total=3,
            connect=3,
            read=3,
            backoff_factor=0.7,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
            raise_on_status=False,
        )
        adapter = requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24, max_retries=retry)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _SESSION_MEM = s
    return _SESSION_MEM


def load_pwat_daily_climo_0p1() -> Optional[np.ndarray]:
    """Loads (366, NY, NX) NARR daily PWAT climatology mean in mm."""
    global _PWAT_CLIMO_MEM
    if _PWAT_CLIMO_MEM is not None:
        return _PWAT_CLIMO_MEM
    if not PWAT_CLIMO_PATH.exists():
        return None
    try:
        z = np.load(PWAT_CLIMO_PATH)
        arr = z["pwat_mean_mm"].astype(np.float32)
        if arr.shape == (366, tqe.NY, tqe.NX):
            _PWAT_CLIMO_MEM = arr
            return _PWAT_CLIMO_MEM
    except Exception:
        pass
    return None


def get_pwat_climo_grid_for_dt(dt_utc: datetime) -> Optional[np.ndarray]:
    """Returns (NY, NX) daily NARR PWAT climatology (mm) for dt_utc's day-of-year (leap-safe)."""
    climo = load_pwat_daily_climo_0p1()
    if climo is None:
        return None
    # Map non-leap calendar onto 366-day index (index 59 = Feb 29)
    m, d = dt_utc.month, dt_utc.day
    doy = dt_utc.timetuple().tm_yday
    is_leap = (dt_utc.year % 4 == 0 and (dt_utc.year % 100 != 0 or dt_utc.year % 400 == 0))
    idx = doy - 1 if is_leap else (doy - 1 if m <= 2 else doy)
    idx = max(0, min(365, idx))
    return climo[idx]


# ==============================================================================
# 1. MRMS FLASH (1-km Native GRIB2 -> 0.1-deg Block-Max / Block-Mean)
# ==============================================================================
def decode_mrms_flash_grib2_gz(raw_gz: bytes) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """
    Decompresses an MRMS FLASH 0.01-deg .grib2.gz via eccodes in native physical units
    and aggregates onto tle_qpf_engine's exact (NY, NX) 0.1-deg grid using BOTH:
      - block_max (preserves 1-km urban basin unit streamflow / FFG / ARI spikes)
      - block_mean (for basin-average soil saturation)
    """
    try:
        raw = gzip.decompress(raw_gz)
        with tqe._ECCODES_LOCK:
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

        # Mask MRMS sentinels (-999, -9999, -3, >1e5) while preserving valid 0.0+ values
        vals = np.where((vals < 0.0) | (vals > 1e5) | (~np.isfinite(vals)), np.nan, vals)
        if lat0 > 40.0:
            vals = vals[::-1, :]
            lat_south = lat0 - (nj - 1) * 0.01
        else:
            lat_south = lat0

        i0 = int(round((tqe.LAT_MIN - lat_south) / 0.01))
        j0 = int(round((tqe.LON_MIN - lon0) / 0.01))
        sub = vals[i0 : i0 + tqe.NY * 10, j0 : j0 + tqe.NX * 10]
        if sub.shape != (tqe.NY * 10, tqe.NX * 10):
            return None, None, dt_str

        blk = sub.reshape(tqe.NY, 10, tqe.NX, 10)
        valid = np.isfinite(blk)
        any_v = np.any(valid, axis=(1, 3))
        bmax = np.where(any_v, np.max(np.where(valid, blk, -1.0), axis=(1, 3)), np.nan).astype(np.float32)
        cnt = np.sum(valid, axis=(1, 3)).astype(np.float32)
        bsum = np.sum(np.where(valid, blk, 0.0), axis=(1, 3)).astype(np.float32)
        bmean = np.where(cnt > 0, bsum / np.maximum(cnt, 1.0), np.nan).astype(np.float32)
        return bmax, bmean, dt_str
    except Exception:
        return None, None, ""


def _fetch_one_flash_product(
    prod: str,
    target_utc: Optional[datetime],
    sess: requests.Session,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray], str]:
    now_utc = datetime.now(timezone.utc)
    use_live = target_utc is None or (now_utc - target_utc).total_seconds() < 5400
    if use_live:
        try:
            url_dir = f"{NCEP_FLASH_BASE}/{prod}/"
            r = sess.get(url_dir, timeout=12)
            if r.status_code == 200:
                files = sorted(set(re.findall(r'href="([^"]+\.grib2\.gz)"', r.text)))
                if files:
                    chosen = files[-1]
                    if target_utc is not None:
                        t_key = target_utc.strftime("%Y%m%d-%H%M00")
                        cands = [f for f in files if f.split("_")[-1].split(".")[0] <= t_key]
                        if cands:
                            chosen = cands[-1]
                    rg = sess.get(f"{url_dir}{chosen}", timeout=18)
                    if rg.status_code == 200:
                        bmax, bmean, dts = decode_mrms_flash_grib2_gz(rg.content)
                        if bmax is not None:
                            return prod, bmax, bmean, dts
        except Exception:
            pass

    # Historical / fallback causal lookup on IEM MTArchive (floored to 10-min mark, up to -30 min fallback)
    ref_dt = target_utc if target_utc is not None else now_utc
    base_min = (ref_dt.minute // 10) * 10
    t_floor = ref_dt.replace(minute=base_min, second=0, microsecond=0)
    for back_m in (0, 10, 20, 30):
        td = t_floor - timedelta(minutes=back_m)
        ymd_path = td.strftime("%Y/%m/%d")
        ts_file = td.strftime("%Y%m%d-%H%M00")
        for prefix in (prod, f"MRMS_FLASH_{prod}"):
            u = f"{IEM_FLASH_BASE}/{ymd_path}/mrms/ncep/FLASH/{prod}/{prefix}_00.00_{ts_file}.grib2.gz"
            try:
                rg = sess.get(u, timeout=18)
                if rg.status_code == 200 and len(rg.content) > 1000:
                    bmax, bmean, dts = decode_mrms_flash_grib2_gz(rg.content)
                    if bmax is not None:
                        return prod, bmax, bmean, dts
            except Exception:
                continue
    return prod, None, None, ""


def fetch_mrms_flash_0p1(target_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Fetches all 4 core MRMS FLASH products concurrently onto the exact 0.1-deg CONUS grid.
    Strictly causal (T <= target_utc). Identical code path for historical backfill and live ops.
    """
    sess = _get_session()
    out: Dict[str, Any] = {"ok": False, "timestamps": {}, "grids_max": {}, "grids_mean": {}}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_one_flash_product, p, target_utc, sess) for p in FLASH_PRODUCTS]
        for f in futs:
            prod, bmax, bmean, dts = f.result()
            if bmax is not None:
                out["grids_max"][prod] = bmax
                out["grids_mean"][prod] = bmean
                out["timestamps"][prod] = dts
    out["ok"] = len(out["grids_max"]) > 0
    return out


# ==============================================================================
# 2. HRRR f00 3-km Analysis -> 0.1-deg Environment, PWAT Anomalies & Forcing
# ==============================================================================
def _parse_idx_ranges(idx_lines: List[str], key_map: Dict[str, str]) -> Dict[str, Tuple[int, str]]:
    """Matches exact variable keys in a HRRR .idx file and returns {name: (start_byte, end_byte_str)}."""
    starts: List[int] = []
    for ln in idx_lines:
        parts = ln.split(":")
        starts.append(int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1)

    matched: Dict[str, Tuple[int, str]] = {}
    for kname, needle in key_map.items():
        for i, ln in enumerate(idx_lines):
            if needle in ln and starts[i] >= 0:
                b0 = starts[i]
                b1 = str(starts[i + 1] - 1) if (i + 1 < len(idx_lines) and starts[i + 1] > b0) else ""
                matched[kname] = (b0, b1)
                break
    return matched


def _decode_hrrr_grib2_unclamped(raw_grib: bytes) -> Optional[np.ndarray]:
    """
    Thread-safe GRIB2 decoder for signed/high-magnitude physical fields (winds, omega,
    CAPE, CIN, geopotential heights). Masks ONLY native GRIB2 missingValue, never <0 or >2000.
    """
    luts = tqe._load_luts()
    lut = luts.get("lut_hrrr_3km")
    with tqe._ECCODES_LOCK:
        gid = eccodes.codes_new_from_message(raw_grib)
        try:
            try:
                miss_val = float(eccodes.codes_get(gid, "missingValue"))
            except Exception:
                miss_val = 9999.0
            vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32)
            if lut is None or lut.shape[0] != vals.shape[0]:
                lats = np.asarray(eccodes.codes_get_array(gid, "latitudes"), dtype=np.float64)
                lons = np.asarray(eccodes.codes_get_array(gid, "longitudes"), dtype=np.float64)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                lut = tqe._build_bin_lut(lats, lons)
                luts["lut_hrrr_3km"] = lut
                tqe._save_luts(luts)
        finally:
            eccodes.codes_release(gid)

    bad = (~np.isfinite(vals)) | (np.abs(vals) > 1e15) | (np.isclose(vals, miss_val, rtol=0.0, atol=1e-3))
    vals = np.where(bad, np.nan, vals).astype(np.float32)
    return tqe._regrid_to_0p1(vals, lut, scale=1.0).astype(np.float32)


def _fetch_hrrr_fields_from_file(
    grib_url: str,
    idx_url: str,
    key_map: Dict[str, str],
    sess: requests.Session,
) -> Dict[str, np.ndarray]:
    r_idx = sess.get(idx_url, timeout=12)
    if r_idx.status_code != 200:
        return {}
    ranges = _parse_idx_ranges(r_idx.text.splitlines(), key_map)
    if not ranges:
        return {}

    def _pull_one(item: Tuple[str, Tuple[int, str]]) -> Tuple[str, Optional[np.ndarray]]:
        kname, (b0, b1) = item
        try:
            hdr = {"Range": f"bytes={b0}-{b1}"}
            rg = sess.get(grib_url, headers=hdr, timeout=20)
            if rg.status_code not in (200, 206):
                return kname, None
            grid = _decode_hrrr_grib2_unclamped(rg.content)
            return kname, grid
        except Exception:
            return kname, None

    out: Dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for kname, g in ex.map(_pull_one, ranges.items()):
            if g is not None:
                out[kname] = g
    return out


def _grad_xy_0p1(field: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes physical dF/dx and dF/dy (per meter) on the 0.1-deg lat/lon grid with light 10-km smoothing."""
    f = np.nan_to_num(field.astype(np.float64), nan=0.0)
    f = ndimage.gaussian_filter(f, sigma=1.0)
    dy_m = float(tqe.DDEG) * 111320.0
    dx_m = (float(tqe.DDEG) * 111320.0 * np.cos(np.radians(tqe.LAT_CENTERS)))[:, None]
    df_dy, df_dx_idx = np.gradient(f)
    return (df_dx_idx / dx_m).astype(np.float32), (df_dy / dy_m).astype(np.float32)


def fetch_hrrr_f00_env_0p1(target_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Fetches causal HRRR f00 analysis fields (wrfsfcf00 + wrfprsf00) from NOAA AWS S3 and derives
    the complete mesoscale flash-flood environment on the exact (260, 600) 0.1-deg CONUS grid.
    Falls back up to 2 hours prior if the latest live hour is still publishing.
    """
    sess = _get_session()
    ref_dt = target_utc if target_utc is not None else datetime.now(timezone.utc)
    t_hr = ref_dt.replace(minute=0, second=0, microsecond=0)

    chosen_dt = None
    sfc: Dict[str, np.ndarray] = {}
    prs: Dict[str, np.ndarray] = {}
    for back_h in (0, 1, 2):
        td = t_hr - timedelta(hours=back_h)
        ymd = td.strftime("%Y%m%d")
        hh = td.strftime("%H")
        sfc_g = f"{HRRR_S3_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf00.grib2"
        prs_g = f"{HRRR_S3_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfprsf00.grib2"
        s_res = _fetch_hrrr_fields_from_file(sfc_g, sfc_g + ".idx", HRRR_SFC_KEYS, sess)
        if "pwat" in s_res and "mucape" in s_res:
            p_res = _fetch_hrrr_fields_from_file(prs_g, prs_g + ".idx", HRRR_PRS_KEYS, sess)
            chosen_dt = td
            sfc = s_res
            prs = dict(s_res)
            prs.update(p_res)
            break

    if chosen_dt is None:
        return {"ok": False, "cycle_utc": None, "grids": {}}

    grids: Dict[str, np.ndarray] = {}
    pwat = np.clip(np.nan_to_num(sfc["pwat"], nan=0.0), 0.0, 120.0).astype(np.float32)
    mucape = np.clip(np.nan_to_num(sfc["mucape"], nan=0.0), 0.0, 8000.0).astype(np.float32)
    mucin = np.clip(np.nan_to_num(sfc.get("mucin", np.zeros_like(pwat)), nan=0.0), -1000.0, 0.0).astype(np.float32)

    grids["pwat_mm"] = pwat
    grids["mucape_jkg"] = mucape
    grids["mucin_jkg"] = mucin

    # Physical PWAT anomalies vs NARR 32-km daily LTM climatology (4.0 mm floor prevents winter mountain ratio blow-ups)
    climo = get_pwat_climo_grid_for_dt(chosen_dt)
    if climo is not None:
        c_safe = np.where(np.isfinite(climo) & (climo > 1.0), climo, np.nan)
        pwat_anom = np.where(np.isfinite(c_safe), pwat - c_safe, 0.0).astype(np.float32)
        pwat_pct = np.where(np.isfinite(c_safe), 100.0 * pwat / np.maximum(c_safe, 4.0), 100.0).astype(np.float32)
    else:
        pwat_anom = np.zeros_like(pwat)
        pwat_pct = np.full_like(pwat, 100.0)
    grids["pwat_anom_mm"] = pwat_anom
    grids["pwat_pct_norm"] = np.clip(pwat_pct, 0.0, 400.0).astype(np.float32)

    hsfc = np.clip(np.nan_to_num(sfc.get("hgt_sfc", np.zeros_like(pwat)), nan=0.0), 0.0, 5000.0).astype(np.float32)
    high_terr = hsfc >= 1250.0  # Above ~1250 m MSL (Intermountain West/Rockies), 850 hPa is underground

    # Elevation-corrected Warm-Cloud Depth: max(0, HGT_0C_MSL - (HGT_sfc_MSL + LCL_AGL))
    if all(k in sfc for k in ("hgt_0c", "t2m", "td2m")):
        h0c = np.nan_to_num(sfc["hgt_0c"], nan=0.0)
        dew_dep = np.maximum(0.0, np.nan_to_num(sfc["t2m"] - sfc["td2m"], nan=0.0))
        lcl_agl = 125.0 * dew_dep
        wcd = np.clip(h0c - (hsfc + lcl_agl), 0.0, 7000.0).astype(np.float32)
    else:
        wcd = np.zeros_like(pwat)
    grids["wcd_m"] = wcd

    # Terrain-following 10-m convergence (-div V10) & Surface Moisture Flux Convergence (2m q * 10m V)
    if "u10" in sfc and "v10" in sfc:
        u10 = np.nan_to_num(sfc["u10"], nan=0.0)
        v10 = np.nan_to_num(sfc["v10"], nan=0.0)
        du10_dx, _ = _grad_xy_0p1(u10)
        _, dv10_dy = _grad_xy_0p1(v10)
        sfc_conv = np.clip(-(du10_dx + dv10_dy) * 1e5, -100.0, 100.0).astype(np.float32)
        if "td2m" in sfc:
            td_c = np.clip(np.nan_to_num(sfc["td2m"], nan=273.15) - 273.15, -60.0, 40.0)
            e_hpa = 6.112 * np.exp(17.67 * td_c / np.maximum(td_c + 243.5, 1.0))
            p_sfc = 1013.25 * np.power(np.maximum(1.0 - 2.25577e-5 * hsfc, 0.1), 5.25588)
            q2m_gkg = np.clip(1000.0 * 0.622 * e_hpa / np.maximum(p_sfc - 0.378 * e_hpa, 100.0), 0.0, 35.0)
            dqu10_dx, _ = _grad_xy_0p1(q2m_gkg * u10)
            _, dqv10_dy = _grad_xy_0p1(q2m_gkg * v10)
            sfc_mfc = np.clip(-(dqu10_dx + dqv10_dy) * 3600.0, -50.0, 50.0).astype(np.float32)
        else:
            sfc_mfc = np.zeros_like(pwat)
    else:
        sfc_conv = np.zeros_like(pwat)
        sfc_mfc = np.zeros_like(pwat)
    grids["sfc_conv_10m"] = sfc_conv
    grids["sfc_mfc_gkghr"] = sfc_mfc

    # Terrain-aware Low-Level MFC, LLJ, 700-hPa omega, Steering & Corfidi (switches 850 -> 700/sfc above 1250 m)
    MS_TO_KT = 1.943844
    if all(k in prs for k in ("u850", "v850", "q850")):
        q_gkg = np.clip(np.nan_to_num(prs["q850"], nan=0.0) * 1000.0, 0.0, 35.0)
        u8 = np.nan_to_num(prs["u850"], nan=0.0)
        v8 = np.nan_to_num(prs["v850"], nan=0.0)
        dq_u_dx, _ = _grad_xy_0p1(q_gkg * u8)
        _, dq_v_dy = _grad_xy_0p1(q_gkg * v8)
        mfc_850_raw = np.clip(-(dq_u_dx + dq_v_dy) * 3600.0, -50.0, 50.0).astype(np.float32)
        mfc_ll = np.where(high_terr, sfc_mfc, mfc_850_raw).astype(np.float32)
        llj_850_raw = (np.hypot(u8, v8) * MS_TO_KT).astype(np.float32)
        if "u700" in prs and "v700" in prs:
            llj_700 = (np.hypot(np.nan_to_num(prs["u700"], nan=0.0), np.nan_to_num(prs["v700"], nan=0.0)) * MS_TO_KT).astype(np.float32)
            llj_eff = np.where(high_terr, llj_700, llj_850_raw).astype(np.float32)
        else:
            llj_eff = llj_850_raw
    else:
        mfc_ll = sfc_mfc
        llj_eff = np.zeros_like(pwat)
    grids["mfc_850_gkghr"] = mfc_ll
    grids["llj_850_kt"] = llj_eff

    w700 = np.clip(np.nan_to_num(prs.get("w700", np.zeros_like(pwat)), nan=0.0), -10.0, 10.0).astype(np.float32)
    grids["omega_700_pas"] = w700

    if all(k in prs for k in ("u850", "v850", "u700", "v700", "u500", "v500", "u300", "v300")):
        u_mean_lo = 0.25 * (prs["u850"] + prs["u700"] + prs["u500"] + prs["u300"])
        v_mean_lo = 0.25 * (prs["v850"] + prs["v700"] + prs["v500"] + prs["v300"])
        u_mean_hi = (prs["u700"] + prs["u500"] + prs["u300"]) / 3.0
        v_mean_hi = (prs["v700"] + prs["v500"] + prs["v300"]) / 3.0
        u_mean = np.where(high_terr, u_mean_hi, u_mean_lo)
        v_mean = np.where(high_terr, v_mean_hi, v_mean_lo)
        mean_spd = (np.hypot(u_mean, v_mean) * MS_TO_KT).astype(np.float32)
        u_in = np.where(high_terr, prs["u700"], prs["u850"])
        v_in = np.where(high_terr, prs["v700"], prs["v850"])
        corf_spd = (np.hypot(u_mean - u_in, v_mean - v_in) * MS_TO_KT).astype(np.float32)
    else:
        mean_spd = np.full_like(pwat, np.nan)
        corf_spd = np.full_like(pwat, np.nan)
    grids["mean_wind_850_300_kt"] = mean_spd
    grids["corfidi_upshear_kt"] = corf_spd

    # Grid-cell-co-located PWAT-anomaly x MUCAPE x Forcing interaction grids (terrain-agnostic)
    pwat_exc = np.maximum(0.0, grids["pwat_pct_norm"] - 100.0) / 100.0
    cape_log = np.log1p(mucape / 100.0)
    pwat_x_cape = (pwat_exc * cape_log).astype(np.float32)
    ascent_pos = np.maximum(0.0, -w700 * 10.0)
    forcing_idx = (
        np.maximum(0.0, mfc_ll)
        + 0.5 * np.maximum(0.0, sfc_mfc)
        + 0.5 * ascent_pos
        + 0.25 * np.maximum(0.0, sfc_conv)
    ).astype(np.float32)
    pwat_cape_forcing = (pwat_x_cape * np.log1p(forcing_idx)).astype(np.float32)

    grids["pwat_anom_x_mucape"] = pwat_x_cape
    grids["forcing_composite"] = forcing_idx
    grids["pwat_cape_forcing"] = pwat_cape_forcing

    return {
        "ok": True,
        "cycle_utc": chosen_dt.strftime("%Y-%m-%dT%H:00Z"),
        "grids": grids,
    }


# ==============================================================================
# 3. Shared Polygon Feature Extractor (100% Identical in Backfill & Live Ops)
# ==============================================================================
def _polygon_0p1_mask(poly: Polygon) -> np.ndarray:
    """Fast rasterized boolean mask on the (260, 600) 0.1-deg grid matching tle_qpf_engine."""
    from shapely import contains_xy
    bx0, by0, bx1, by1 = poly.bounds
    y0 = max(0, int(math.floor((by0 - tqe.LAT_MIN) / tqe.DDEG)) - 1)
    y1 = min(tqe.NY, int(math.ceil((by1 - tqe.LAT_MIN) / tqe.DDEG)) + 1)
    x0 = max(0, int(math.floor((bx0 - tqe.LON_MIN) / tqe.DDEG)) - 1)
    x1 = min(tqe.NX, int(math.ceil((bx1 - tqe.LON_MIN) / tqe.DDEG)) + 1)
    mask = np.zeros((tqe.NY, tqe.NX), dtype=bool)
    if y1 > y0 and x1 > x0:
        lon2, lat2 = np.meshgrid(tqe.LON_CENTERS[x0:x1], tqe.LAT_CENTERS[y0:y1])
        mask[y0:y1, x0:x1] = contains_xy(poly, lon2, lat2)
    if not np.any(mask):
        cx, cy = float(poly.centroid.x), float(poly.centroid.y)
        yi = int(np.argmin(np.abs(tqe.LAT_CENTERS - cy)))
        xi = int(np.argmin(np.abs(tqe.LON_CENTERS - cx)))
        mask[yi, xi] = True
    return mask


def _stat_vals(grid: Optional[np.ndarray], mask: np.ndarray) -> np.ndarray:
    if grid is None:
        return np.array([], dtype=np.float32)
    v = grid[mask]
    return v[np.isfinite(v)]


def extract_polygon_flash_hrrr_features(
    poly: Polygon,
    flash_res: Optional[Dict[str, Any]],
    hrrr_res: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Computes the exact flat feature dictionary for a polygon from fetched MRMS FLASH and HRRR f00
    0.1-deg grids. Used identically in backfill_stage2_flash_hrrr.py and live inference.
    """
    mask = _polygon_0p1_mask(poly)
    out: Dict[str, float] = {}

    # --- MRMS FLASH hydrology ---
    fg_max = (flash_res or {}).get("grids_max") or {}
    fg_mean = (flash_res or {}).get("grids_mean") or {}

    n_poly_cells = max(1, int(np.sum(mask)))
    v_crest = _stat_vals(fg_max.get("CREST_MAXUNITSTREAMFLOW"), mask)
    out["flash_valid_frac"] = round(float(100.0 * v_crest.size / n_poly_cells), 1)
    out["flash_crest_max"] = round(float(np.max(v_crest)), 3) if v_crest.size else np.nan
    out["flash_crest_p90"] = round(float(np.percentile(v_crest, 90)), 3) if v_crest.size else np.nan
    out["flash_crest_frac_ge2"] = round(float(100.0 * np.mean(v_crest >= 2.0)), 2) if v_crest.size else np.nan

    v_soil_m = _stat_vals(fg_mean.get("CREST_MAXSOILSAT"), mask)
    v_soil_x = _stat_vals(fg_max.get("CREST_MAXSOILSAT"), mask)
    out["flash_soil_mean"] = round(float(np.mean(v_soil_m)), 2) if v_soil_m.size else np.nan
    out["flash_soil_p90"] = round(float(np.percentile(v_soil_x, 90)), 2) if v_soil_x.size else np.nan
    out["flash_soil_max"] = round(float(np.max(v_soil_x)), 2) if v_soil_x.size else np.nan

    v_ffg = _stat_vals(fg_max.get("QPE_FFGMAX"), mask)
    out["flash_ffgmax_max"] = round(float(np.max(v_ffg)), 2) if v_ffg.size else np.nan
    out["flash_ffgmax_p90"] = round(float(np.percentile(v_ffg, 90)), 2) if v_ffg.size else np.nan
    out["flash_ffgmax_frac_ge50"] = round(float(100.0 * np.mean(v_ffg >= 50.0)), 2) if v_ffg.size else np.nan
    out["flash_ffgmax_frac_ge100"] = round(float(100.0 * np.mean(v_ffg >= 100.0)), 2) if v_ffg.size else np.nan

    v_ari = _stat_vals(fg_max.get("QPE_ARIMAX"), mask)
    out["flash_arimax_max"] = round(float(np.max(v_ari)), 3) if v_ari.size else np.nan
    out["flash_arimax_p90"] = round(float(np.percentile(v_ari, 90)), 3) if v_ari.size else np.nan

    # --- HRRR f00 mesoscale environment & forcing ---
    hg = (hrrr_res or {}).get("grids") or {}

    def _add_stats(gkey: str, prefix: str, stats: Tuple[str, ...]) -> None:
        v = _stat_vals(hg.get(gkey), mask)
        for st in stats:
            col = f"{prefix}_{st}"
            if not v.size:
                out[col] = np.nan
            elif st == "mean":
                out[col] = round(float(np.mean(v)), 3)
            elif st == "max":
                out[col] = round(float(np.max(v)), 3)
            elif st == "min":
                out[col] = round(float(np.min(v)), 3)
            elif st == "p90":
                out[col] = round(float(np.percentile(v, 90)), 3)
            elif st == "p10":
                out[col] = round(float(np.percentile(v, 10)), 3)

    _add_stats("pwat_mm", "hrrr_pwat_mm", ("mean", "p90", "max"))
    _add_stats("pwat_anom_mm", "hrrr_pwat_anom_mm", ("mean", "p90", "max"))
    _add_stats("pwat_pct_norm", "hrrr_pwat_pct", ("mean", "p90", "max"))
    _add_stats("mucape_jkg", "hrrr_mucape", ("mean", "p90", "max"))
    _add_stats("mucin_jkg", "hrrr_mucin", ("mean", "p10"))
    _add_stats("wcd_m", "hrrr_wcd_m", ("mean", "p90"))
    _add_stats("mfc_850_gkghr", "hrrr_mfc850", ("mean", "p90", "max"))
    _add_stats("sfc_mfc_gkghr", "hrrr_sfc_mfc", ("mean", "p90", "max"))
    _add_stats("sfc_conv_10m", "hrrr_sfc_conv", ("p90", "max"))
    _add_stats("omega_700_pas", "hrrr_omega700", ("mean", "p10", "min"))
    _add_stats("llj_850_kt", "hrrr_llj850_kt", ("mean", "p90", "max"))
    _add_stats("mean_wind_850_300_kt", "hrrr_mean_wind_kt", ("mean", "p10"))
    _add_stats("corfidi_upshear_kt", "hrrr_corfidi_kt", ("mean", "p10", "min"))
    _add_stats("pwat_anom_x_mucape", "hrrr_pwat_x_cape", ("mean", "p90", "max"))
    _add_stats("forcing_composite", "hrrr_forcing_idx", ("mean", "p90", "max"))
    _add_stats("pwat_cape_forcing", "hrrr_pwat_cape_force", ("mean", "p90", "max"))

    return out


# ==============================================================================
# 4. NOAA/CIMSS LightningCast v2 (ABI + MRMS) GOES-East + GOES-West Contours
# ==============================================================================
def _round_geom_coords(obj: Any, ndigits: int = 3) -> Any:
    if isinstance(obj, (list, tuple)):
        return [_round_geom_coords(x, ndigits) for x in obj]
    if isinstance(obj, (int, float)):
        return round(float(obj), ndigits)
    return obj


def fetch_lightningcast_v2(target_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Fetches GOES-East and GOES-West LightningCast v2 (ABI + MRMS) GeoJSON probability contours
    from CIMSS RealEarth. Clips East (>= -106W) and West (<= -106W) to eliminate limb parallax
    double-plotting over the Southwest, dissolves polygons per tier, and preserves edge LineStrings.
    """
    from shapely.geometry import box as _sbox, mapping as _smapping
    from shapely.ops import unary_union as _sunion

    sess = _get_session()
    prods = ("PLTG-abi-mrms-GOESEastRadC", "PLTG-abi-mrms-GOESWestRadC")
    raw_by_prod: Dict[str, List[Dict[str, Any]]] = {}
    ok_by_prod: Dict[str, bool] = {}
    timestamps: Dict[str, str] = {}

    def _pull(prod: str):
        params: Dict[str, str] = {"products": prod}
        if target_utc is not None:
            params["time"] = target_utc.strftime("%Y-%m-%d %H:%M:%S")
        r = sess.get(REALEARTH_SHAPES_URL, params=params, timeout=15)
        if r.status_code != 200:
            return prod, False, []
        gj = r.json()
        return prod, True, gj.get("features") or []

    with ThreadPoolExecutor(max_workers=2) as ex:
        for prod, ok_http, feats in ex.map(_pull, prods):
            ok_by_prod[prod] = ok_http
            raw_by_prod[prod] = feats
            if feats:
                p0 = feats[0].get("properties") or {}
                timestamps[prod] = f"{p0.get('RE_PRODUCT_DATE', '')} {p0.get('RE_PRODUCT_TIME', '')}".strip()

    has_east = bool(ok_by_prod.get("PLTG-abi-mrms-GOESEastRadC"))
    has_west = bool(ok_by_prod.get("PLTG-abi-mrms-GOESWestRadC"))
    # Always clip at -106W when both feeds respond HTTP 200 (even if one sector is storm-free)
    clip_east = _sbox(-106.0, 15.0, -50.0, 60.0) if (has_east and has_west) else None
    clip_west = _sbox(-145.0, 15.0, -106.0, 60.0) if (has_east and has_west) else None

    polys_by_prob: Dict[int, List[Any]] = {}
    lines_by_prob: Dict[int, List[Any]] = {}

    def _collect(g: Any, prob: int) -> None:
        if g.is_empty:
            return
        gt = g.geom_type
        if gt == "Polygon":
            polys_by_prob.setdefault(prob, []).append(g)
        elif gt == "MultiPolygon":
            for sub in g.geoms:
                if not sub.is_empty:
                    polys_by_prob.setdefault(prob, []).append(sub)
        elif gt == "LineString":
            lines_by_prob.setdefault(prob, []).append(g)
        elif gt == "MultiLineString":
            for sub in g.geoms:
                if not sub.is_empty:
                    lines_by_prob.setdefault(prob, []).append(sub)
        elif gt == "GeometryCollection":
            for sub in g.geoms:
                _collect(sub, prob)

    for prod, feats in raw_by_prod.items():
        clip_box = clip_east if "GOESEast" in prod else clip_west
        for ft in feats:
            try:
                prob = int(float((ft.get("properties") or {}).get("PROBABILITY", 0)))
                if prob < 10:
                    continue
                g = shape(ft["geometry"])
                if g.is_empty:
                    continue
                if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_valid:
                    g = g.buffer(0)
                if clip_box is not None:
                    g = g.intersection(clip_box)
                _collect(g, prob)
            except Exception:
                continue

    features: List[Dict[str, Any]] = []
    geoms_probs: List[Tuple[Any, int]] = []
    valid_ts = max(timestamps.values()) if timestamps else ""
    all_probs = sorted(set(polys_by_prob.keys()) | set(lines_by_prob.keys()))

    for prob in all_probs:
        # 1. Dissolve polygons cleanly across the -106W seam
        plist = polys_by_prob.get(prob) or []
        if plist:
            try:
                merged = _sunion(plist)
                if not merged.is_empty:
                    merged = merged.simplify(0.012, preserve_topology=True)
                    parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
                    for g in parts:
                        if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon") or g.area < 0.003:
                            continue
                        gm = _smapping(g)
                        gm["coordinates"] = _round_geom_coords(gm["coordinates"], 3)
                        geoms_probs.append((g, prob))
                        features.append({
                            "type": "Feature",
                            "properties": {"PROBABILITY": prob, "VALID_UTC": valid_ts},
                            "geometry": gm,
                        })
            except Exception:
                pass
        # 2. Preserve open sector-edge LineStrings (already seam-clipped)
        llist = lines_by_prob.get(prob) or []
        for g in llist:
            try:
                gs = g.simplify(0.012, preserve_topology=True)
                if gs.is_empty or gs.length < 0.05:
                    continue
                gm = _smapping(gs)
                gm["coordinates"] = _round_geom_coords(gm["coordinates"], 3)
                geoms_probs.append((gs, prob))
                features.append({
                    "type": "Feature",
                    "properties": {"PROBABILITY": prob, "VALID_UTC": valid_ts},
                    "geometry": gm,
                })
            except Exception:
                pass

    return {
        "ok": len(timestamps) > 0,
        "valid_utc": valid_ts,
        "timestamps": timestamps,
        "seam_lon": -106.0 if (has_east and has_west) else None,
        "feature_count": len(features),
        "geoms_probs": geoms_probs,
        "geojson": {"type": "FeatureCollection", "features": features},
    }


def score_polygon_lightningcast_v2(poly: Polygon, lc_res: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not lc_res or not lc_res.get("ok"):
        return {"lc_max_prob_pct": 0, "lc_hits": 0, "lc_status": "UNAVAILABLE"}
    hits = [prob for g, prob in lc_res.get("geoms_probs") or [] if poly.intersects(g)]
    mx = max(hits) if hits else 0
    st = "HIGH_CI" if mx >= 50 else ("ACTIVE_CI" if mx >= 25 else ("LOW_CI" if mx >= 10 else "QUIET"))
    return {
        "lc_max_prob_pct": int(mx),
        "lc_hits": len(hits),
        "lc_status": st,
    }


def get_pwat_climo_0p25_in(dt: datetime) -> Optional[np.ndarray]:
    """
    Bilinearly interpolates the cached 0.1-deg NARR daily PWAT climatology onto the
    0.25-deg Days 1-5 AI-ERO CONUS grid (105 x 241, 24..50N, -126..-66E) in inches.
    """
    g01 = get_pwat_climo_grid_for_dt(dt)
    if g01 is None:
        return None
    lats = np.arange(24.0, 50.001, 0.25, dtype=np.float64)
    lons = np.arange(-126.0, -65.999, 0.25, dtype=np.float64)
    fy = np.clip((lats - 24.05) / 0.1, 0.0, float(g01.shape[0] - 1))
    fx = np.clip((lons - (-125.95)) / 0.1, 0.0, float(g01.shape[1] - 1))
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    y1 = np.minimum(y0 + 1, g01.shape[0] - 1)
    x1 = np.minimum(x0 + 1, g01.shape[1] - 1)
    wy = (fy - y0)[:, None]
    wx = (fx - x0)[None, :]
    g_safe = np.nan_to_num(g01.astype(np.float64), nan=np.nanmedian(g01))
    interp_mm = (
        (1.0 - wy) * (1.0 - wx) * g_safe[y0[:, None], x0[None, :]]
        + (1.0 - wy) * wx * g_safe[y0[:, None], x1[None, :]]
        + wy * (1.0 - wx) * g_safe[y1[:, None], x0[None, :]]
        + wy * wx * g_safe[y1[:, None], x1[None, :]]
    )
    return (interp_mm / 25.4).astype(np.float32)
