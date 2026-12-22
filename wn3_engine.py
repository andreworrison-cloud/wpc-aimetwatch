"""
wn3_engine.py -- Unified WeatherNext 3 Production Engine (Zero-GCP, Zarr v3)
Provides fast, disk-cached CONUS grids for:
  1. 0-12h TLE MPD Recommender (0.1-deg 260x600 liquid-masked PARDIG p50/p75/p90 members)
  2. Days 1-5 AI-ERO Engine (0.25-deg 105x241 360-hr synoptic 24h/6h QPF + T2m liquid mask)
  3. 2024-2026 Historical Archive Access (for Stage 2 + WN3 ML stacker training)
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "grib_cache" / "wn3"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BUCKET = "weathernext3_statistics_spatial"
ROOT_PREFIX = "weathernext_3_0_0_statistics/zarr"
M2IN = 39.3700787

# TLE 0.1-deg grid: 24.05..49.95 (NY=260), -125.95..-66.05 (NX=600)
TLE_LAT_MIN, TLE_LAT_MAX = 24.0, 50.0
TLE_LON_MIN_360, TLE_LON_MAX_360 = 234.0, 294.0
TLE_NY, TLE_NX = 260, 600

# AI-ERO 0.25-deg grid: 24.00..50.00 (NY=105), -126.00..-66.00 (NX=241)
ERO_NY, ERO_NX = 105, 241

_LOCK = threading.Lock()
_PROBE_STATE: Dict[str, Any] = {"checked_at": 0.0, "active": False, "note": "Unchecked"}


def wn3_available(force: bool = False) -> bool:
    """Fast cached allowlist check; returns False safely on hosts without OAuth (e.g. GitHub Actions)."""
    now_ts = time.time()
    with _LOCK:
        if not force and (now_ts - float(_PROBE_STATE["checked_at"]) < 600.0):
            return bool(_PROBE_STATE["active"])
    active = False
    note = "Unavailable"
    try:
        import obstore
        st = obstore.store.GCSStore(bucket=BUCKET, prefix=ROOT_PREFIX)
        st.list_with_delimiter()
        active = True
        note = "Allowlist active"
    except Exception as exc:
        msg = str(exc)
        note = "HTTP 403 / No OAuth" if ("403" in msg or "Forbidden" in msg or "credential" in msg.lower()) else msg[:120]
    with _LOCK:
        _PROBE_STATE.update({"checked_at": now_ts, "active": active, "note": note})
    return active


def _liquid_fraction_from_t2m_k(t2m_k: np.ndarray) -> np.ndarray:
    """Smooth rain-fraction ramp: <=0.0C -> 0.0 (snow), >=+1.5C -> 1.0 (rain); NaN -> 1.0."""
    t_safe = np.nan_to_num(np.asarray(t2m_k, dtype=np.float32), nan=285.0)
    t_c = t_safe - 273.15
    return np.clip(t_c / 1.5, 0.0, 1.0).astype(np.float32)


def _finite_precip_comp(sub: Any, stat: str, lat_asc: bool, scale: float = M2IN) -> np.ndarray:
    """Composites PARDIG (experimental_tp_1hr) over total_precipitation_1hr where PARDIG is NaN."""
    exp_v = f"experimental_tp_1hr_{stat}"
    tot_v = f"total_precipitation_1hr_{stat}"
    if exp_v in sub and tot_v in sub:
        a_exp = np.asarray(sub[exp_v].values, dtype=np.float32)
        a_tot = np.asarray(sub[tot_v].values, dtype=np.float32)
        arr = np.where(np.isfinite(a_exp), a_exp, a_tot)
    elif exp_v in sub:
        arr = np.asarray(sub[exp_v].values, dtype=np.float32)
    else:
        arr = np.asarray(sub[tot_v].values, dtype=np.float32)
    if not lat_asc:
        arr = arr[:, ::-1, :]
    return np.maximum(0.0, np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)) * scale


def _cell_center_0p1_to_tle(arr_261x601: np.ndarray) -> np.ndarray:
    """Exact 2x2 cell-center average from 0.1-deg nodes (261x601) onto TLE centers (260x600)."""
    a = np.asarray(arr_261x601, dtype=np.float32)
    return (0.25 * (a[..., :-1, :-1] + a[..., :-1, 1:] + a[..., 1:, :-1] + a[..., 1:, 1:])).astype(np.float32)


def _regrid_0p1_to_ero_0p25(arr_261x601: np.ndarray) -> np.ndarray:
    """Vectorized bilinear regrid from 0.1-deg CONUS (..., 261, 601) to 0.25-deg AI-ERO (..., 105, 241)."""
    a = np.asarray(arr_261x601, dtype=np.float32)
    fy = np.arange(ERO_NY, dtype=np.float32) * 2.5
    fx = np.arange(ERO_NX, dtype=np.float32) * 2.5
    iy0 = np.minimum(np.floor(fy).astype(np.int32), 259)
    ix0 = np.minimum(np.floor(fx).astype(np.int32), 599)
    wy = (fy - iy0).astype(np.float32)
    wx = (fx - ix0).astype(np.float32)
    iy1 = iy0 + 1
    ix1 = ix0 + 1

    # Broadcast weights to leading dimensions
    wy_b = wy.reshape((1,) * (a.ndim - 2) + (ERO_NY, 1))
    wx_b = wx.reshape((1,) * (a.ndim - 2) + (1, ERO_NX))

    v00 = a[..., iy0[:, None], ix0[None, :]]
    v01 = a[..., iy0[:, None], ix1[None, :]]
    v10 = a[..., iy1[:, None], ix0[None, :]]
    v11 = a[..., iy1[:, None], ix1[None, :]]
    return (
        (1.0 - wy_b) * ((1.0 - wx_b) * v00 + wx_b * v01)
        + wy_b * ((1.0 - wx_b) * v10 + wx_b * v11)
    ).astype(np.float32)


def _conus_node_slices(ds: Any) -> Tuple[str, str, slice, slice, bool]:
    """Returns exact index/coord slices producing (261, 601) ascending lat/lon over 24..50N, 234..294E."""
    lat_c = "lat_0p1" if "lat_0p1" in ds.coords else "lat"
    lon_c = "lon_0p1" if "lon_0p1" in ds.coords else "lon"
    lats = np.asarray(ds[lat_c].values, dtype=float)
    lons = np.asarray(ds[lon_c].values, dtype=float)
    lat_asc = bool(lats[0] < lats[-1])
    use_360 = bool(lons.max() > 180.0)
    if lat_asc:
        i0 = int(np.argmin(np.abs(lats - TLE_LAT_MIN)))
        lat_sl = slice(i0, i0 + 261)
    else:
        i0 = int(np.argmin(np.abs(lats - TLE_LAT_MAX)))
        lat_sl = slice(i0, i0 + 261)
    lon_target = TLE_LON_MIN_360 if use_360 else -126.0
    j0 = int(np.argmin(np.abs(lons - lon_target)))
    lon_sl = slice(j0, j0 + 601)
    return lat_c, lon_c, lat_sl, lon_sl, lat_asc


def discover_latest_hourly_run(target_utc: Optional[datetime] = None, min_lag_h: int = 4, max_lag_h: int = 24) -> Optional[Tuple[datetime, str]]:
    """Finds newest available WeatherNext 3 hourly run (48h+ lead)."""
    import obstore

    ref_utc = (target_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    for lag_h in range(min_lag_h, max_lag_h + 1):
        cand = ref_utc - timedelta(hours=lag_h)
        yr_dir = f"{cand.year}_to_present" if cand.year >= 2026 else str(cand.year)
        pref = f"{ROOT_PREFIX}/{yr_dir}/{cand.strftime('%Y%m%d_%H')}hr_01_preds/predictions.zarr"
        try:
            st = obstore.store.GCSStore(bucket=BUCKET, prefix=pref)
            obstore.head(st, "zarr.json")
            return cand, pref
        except Exception:
            continue
    return None


def discover_latest_synoptic_run(target_utc: Optional[datetime] = None, max_lookback_h: int = 36) -> Optional[Tuple[datetime, str]]:
    """Finds newest 00/06/12/18Z 15-day (360h) synoptic WeatherNext 3 run."""
    import obstore
    import xarray as xr
    import zarr

    ref_utc = (target_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    base_h = (ref_utc.hour // 6) * 6
    syn_start = ref_utc.replace(hour=base_h)
    for step_back in range(0, max_lookback_h // 6 + 2):
        cand = syn_start - timedelta(hours=6 * step_back)
        if cand > ref_utc - timedelta(hours=4):
            continue
        yr_dir = f"{cand.year}_to_present" if cand.year >= 2026 else str(cand.year)
        pref = f"{ROOT_PREFIX}/{yr_dir}/{cand.strftime('%Y%m%d_%H')}hr_01_preds/predictions.zarr"
        try:
            st = obstore.store.GCSStore(bucket=BUCKET, prefix=pref)
            obstore.head(st, "zarr.json")
            ds = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
            if int(ds.sizes.get("lead_time", 0)) >= 120:
                return cand, pref
        except Exception:
            continue
    return None


def _prune_cache(pattern: str, keep: int = 3) -> None:
    files = sorted(CACHE_DIR.glob(pattern), reverse=True)
    for f in files[keep:]:
        try:
            f.unlink(missing_ok=True)
        except Exception:
            pass


def fetch_wn3_tle_members(
    t0_utc: datetime,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Returns 3 liquid-masked 0.1-deg WeatherNext 3 TLE members (p50, p75, p90) for
    both 0-6h and 6-12h windows on tle_qpf_engine's exact (260, 600) CONUS grid.
    """
    if not wn3_available():
        return {"active": False, "members_0_6": [], "members_6_12": [], "note": _PROBE_STATE.get("note", "Inactive")}

    import obstore
    import xarray as xr
    import zarr

    t0 = t0_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    found = discover_latest_hourly_run(t0)
    if found is None:
        return {"active": False, "members_0_6": [], "members_6_12": [], "note": "No recent WN3 run found"}
    init_dt, pref = found
    init_tag = init_dt.strftime("%Y%m%d_%H")
    lag_h = max(0, int(round((t0 - init_dt).total_seconds() / 3600.0)))
    idx0 = lag_h
    idx1 = lag_h + 12

    npz_path = CACHE_DIR / f"wn3_tle_0p1_{init_tag}Z_L{idx0:02d}_{idx1:02d}.npz"
    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                p50_12 = z["p50_12"].astype(np.float32)
                p75_12 = z["p75_12"].astype(np.float32)
                p90_12 = z["p90_12"].astype(np.float32)
                liq_12 = z["liq_12"].astype(np.float32)
                mean_12 = z["mean_12"].astype(np.float32)
            cache_hit = True
        except Exception:
            npz_path.unlink(missing_ok=True)
            cache_hit = False
    else:
        cache_hit = False

    if not cache_hit:
        t_dl = time.perf_counter()
        st = obstore.store.GCSStore(bucket=BUCKET, prefix=pref)
        ds = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
        n_lt = int(ds.sizes.get("lead_time", 48))
        if idx1 > n_lt:
            return {"active": False, "members_0_6": [], "members_6_12": [], "note": f"Requested +{idx1}h > +{n_lt}h"}
        lat_c, lon_c, lat_sl, lon_sl, lat_asc = _conus_node_slices(ds)
        want = [
            v for v in (
                "experimental_tp_1hr_mean", "experimental_tp_1hr_p50", "experimental_tp_1hr_p75", "experimental_tp_1hr_p90",
                "total_precipitation_1hr_mean", "total_precipitation_1hr_p50", "total_precipitation_1hr_p75", "total_precipitation_1hr_p90",
                "temperature_2m_p50",
            )
            if v in ds.data_vars
        ]
        sub = ds[want].isel({"lead_time": slice(idx0, idx1), lat_c: lat_sl, lon_c: lon_sl}).load()

        mean_raw = _cell_center_0p1_to_tle(_finite_precip_comp(sub, "mean", lat_asc, M2IN))
        p50_raw = _cell_center_0p1_to_tle(_finite_precip_comp(sub, "p50", lat_asc, M2IN))
        p75_raw = _cell_center_0p1_to_tle(_finite_precip_comp(sub, "p75", lat_asc, M2IN))
        p90_raw = _cell_center_0p1_to_tle(_finite_precip_comp(sub, "p90", lat_asc, M2IN))

        if "temperature_2m_p50" in sub:
            t_arr = np.asarray(sub["temperature_2m_p50"].values, dtype=np.float32)
            if not lat_asc:
                t_arr = t_arr[:, ::-1, :]
            t2m = _cell_center_0p1_to_tle(np.nan_to_num(t_arr, nan=285.0))
            liq_12 = _liquid_fraction_from_t2m_k(t2m)
        else:
            liq_12 = np.ones_like(p75_raw, dtype=np.float32)

        # Apply T2m liquid-rain fraction so sub-freezing snow bands never trigger flash-flood alerts
        mean_12 = (mean_raw * liq_12).astype(np.float32)
        p50_12 = (p50_raw * liq_12).astype(np.float32)
        p75_12 = (p75_raw * liq_12).astype(np.float32)
        p90_12 = (p90_raw * liq_12).astype(np.float32)

        tmp = CACHE_DIR / f".tmp_tle_{init_tag}_{int(time.time()*1000)}.npz"
        try:
            np.savez(tmp, mean_12=mean_12, p50_12=p50_12, p75_12=p75_12, p90_12=p90_12, liq_12=liq_12)
            tmp.replace(npz_path)
            _prune_cache("wn3_tle_0p1_*.npz", keep=4)
        except Exception:
            tmp.unlink(missing_ok=True)
        if verbose:
            print(f"  WeatherNext 3 TLE ({init_tag}Z, +{idx0}..+{idx1}h): downloaded 0.1-deg CONUS in {time.perf_counter() - t_dl:.1f}s")
    elif verbose:
        print(f"  WeatherNext 3 TLE ({init_tag}Z, +{idx0}..+{idx1}h): loaded from local cache")

    cyc_id = init_dt.strftime("%Y%m%d%H")
    members_0_6 = [
        {"model": "WN3", "cycle_id": f"{cyc_id}_p50", "lag_h": lag_h, "hourly": p50_12[:6]},
        {"model": "WN3", "cycle_id": f"{cyc_id}_p75", "lag_h": lag_h, "hourly": p75_12[:6]},
        {"model": "WN3", "cycle_id": f"{cyc_id}_p90", "lag_h": lag_h, "hourly": p90_12[:6]},
    ]
    members_6_12 = [
        {"model": "WN3", "cycle_id": f"{cyc_id}_p50", "lag_h": lag_h, "hourly": p50_12[6:12]},
        {"model": "WN3", "cycle_id": f"{cyc_id}_p75", "lag_h": lag_h, "hourly": p75_12[6:12]},
        {"model": "WN3", "cycle_id": f"{cyc_id}_p90", "lag_h": lag_h, "hourly": p90_12[6:12]},
    ]
    return {
        "active": True,
        "init_utc": init_dt.strftime("%Y-%m-%d %HZ"),
        "init_tag": init_tag,
        "lag_h": lag_h,
        "cache_hit": cache_hit,
        "members_0_6": members_0_6,
        "members_6_12": members_6_12,
        "liq_0_6": liq_12[:6],
        "liq_6_12": liq_12[6:12],
        "mean_0_6": mean_12[:6],
        "mean_6_12": mean_12[6:12],
    }


def fetch_wn3_synoptic_ero_5day(
    ero_days: List[Dict[str, Any]],
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Fetches latest 00/06/12/18Z 15-day WeatherNext 3 run and returns CONUS 0.25-deg (105x241)
    daily 24h liquid-masked p50/p75/p90 QPF, 6h burst p75/p90, training proxy, and rain fraction.
    """
    if not wn3_available():
        return {"active": False, "days": {}, "note": _PROBE_STATE.get("note", "Inactive")}

    import obstore
    import xarray as xr
    import zarr

    found = discover_latest_synoptic_run()
    if found is None:
        return {"active": False, "days": {}, "note": "No 15-day synoptic WN3 run available"}
    init_dt, pref = found
    init_tag = init_dt.strftime("%Y%m%d_%H")

    d_start = ero_days[0]["start_dt"]
    d_end = ero_days[-1]["end_dt"]
    h_start = max(0, int((d_start - init_dt).total_seconds() // 3600))
    h_end = int((d_end - init_dt).total_seconds() // 3600)
    win_sig = f"{d_start.strftime('%m%d%H')}_{d_end.strftime('%m%d%H')}"
    npz_path = CACHE_DIR / f"wn3_ero_0p25_{init_tag}Z_{win_sig}.npz"

    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                days_out = {}
                for idx, d in enumerate(ero_days):
                    k = d["start_dt"].strftime("%Y%m%d%H")
                    days_out[d["start_dt"]] = {
                        "q24_p50_liq": z[f"d{idx}_p50_liq"],
                        "q24_p75_liq": z[f"d{idx}_p75_liq"],
                        "q24_p90_liq": z[f"d{idx}_p90_liq"],
                        "q24_p75_tot": z[f"d{idx}_p75_tot"],
                        "max6_p75_liq": z[f"d{idx}_m6_p75"],
                        "max6_p90_liq": z[f"d{idx}_m6_p90"],
                        "train_frac": z[f"d{idx}_train"],
                        "rain_frac": z[f"d{idx}_rfrac"],
                    }
            if verbose:
                print(f"  WeatherNext 3 Synoptic ({init_tag}Z, Days 1-5): loaded 0.25-deg cache")
            return {"active": True, "init_dt": init_dt, "init_utc": init_dt.strftime("%Y-%m-%d %HZ"), "days": days_out}
        except Exception:
            npz_path.unlink(missing_ok=True)

    t_dl = time.perf_counter()
    st = obstore.store.GCSStore(bucket=BUCKET, prefix=pref)
    ds = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
    n_lt = int(ds.sizes.get("lead_time", 0))
    if h_end > n_lt:
        return {"active": False, "days": {}, "note": f"Synoptic lead +{h_end}h > +{n_lt}h"}

    lat_c, lon_c, lat_sl, lon_sl, lat_asc = _conus_node_slices(ds)
    base = "experimental_tp_1hr" if "experimental_tp_1hr_p90" in ds.data_vars else "total_precipitation_1hr"
    days_out: Dict[datetime, Dict[str, np.ndarray]] = {}
    save_map: Dict[str, np.ndarray] = {}

    for idx, d in enumerate(ero_days):
        s_dt, e_dt = d["start_dt"], d["end_dt"]
        hs = max(0, int((s_dt - init_dt).total_seconds() // 3600))
        he = int((e_dt - init_dt).total_seconds() // 3600)
        if he <= hs or he > n_lt:
            continue
        want_ep = [
            v for v in (
                "experimental_tp_1hr_p50", "experimental_tp_1hr_p75", "experimental_tp_1hr_p90",
                "total_precipitation_1hr_p50", "total_precipitation_1hr_p75", "total_precipitation_1hr_p90",
            )
            if v in ds.data_vars
        ]
        sub_p = ds[want_ep].isel(
            {"lead_time": slice(hs, he), lat_c: lat_sl, lon_c: lon_sl}
        ).load()
        # Sample T2m every 3h to cut GCS transfer 3x while preserving diurnal rain/snow line
        t_indices = list(range(hs, he, 3))
        if (he - 1) not in t_indices:
            t_indices.append(he - 1)
        sub_t = ds["temperature_2m_p50"].isel({"lead_time": t_indices, lat_c: lat_sl, lon_c: lon_sl}).load()
        t_vals = np.asarray(sub_t.values, dtype=np.float32)
        if not lat_asc:
            t_vals = t_vals[:, ::-1, :]
        # Broadcast 3-hr T2m to each hour in [hs, he)
        n_h = he - hs
        t_hr = np.empty((n_h, t_vals.shape[1], t_vals.shape[2]), dtype=np.float32)
        for h_rel in range(n_h):
            t_idx = min(len(t_indices) - 1, h_rel // 3)
            t_hr[h_rel] = t_vals[t_idx]
        liq_hr = _liquid_fraction_from_t2m_k(t_hr)

        p50_h = _finite_precip_comp(sub_p, "p50", lat_asc, M2IN)
        p75_h = _finite_precip_comp(sub_p, "p75", lat_asc, M2IN)
        p90_h = _finite_precip_comp(sub_p, "p90", lat_asc, M2IN)

        p50_liq_24 = _regrid_0p1_to_ero_0p25(np.sum(p50_h * liq_hr, axis=0))
        p75_liq_24 = _regrid_0p1_to_ero_0p25(np.sum(p75_h * liq_hr, axis=0))
        p90_liq_24 = _regrid_0p1_to_ero_0p25(np.sum(p90_h * liq_hr, axis=0))
        p75_tot_24 = _regrid_0p1_to_ero_0p25(np.sum(p75_h, axis=0))

        # Rain-weighted fraction (0..1) on 0.25-deg grid
        rain_frac = np.where(p75_tot_24 >= 0.05, np.clip(p75_liq_24 / np.maximum(p75_tot_24, 1e-4), 0.0, 1.0), _regrid_0p1_to_ero_0p25(np.mean(liq_hr, axis=0))).astype(np.float32)

        # Rolling 6-hr max liquid burst & multi-6hr persistence
        if n_h >= 6:
            p75_l = p75_h * liq_hr
            p90_l = p90_h * liq_hr
            r6_p75 = np.max(np.stack([np.sum(p75_l[k:k+6], axis=0) for k in range(n_h - 5)], axis=0), axis=0)
            r6_p90 = np.max(np.stack([np.sum(p90_l[k:k+6], axis=0) for k in range(n_h - 5)], axis=0), axis=0)
            n_blk = max(1, n_h // 6)
            blk_ge = np.sum(np.stack([np.sum(p75_l[6*b:6*(b+1)], axis=0) >= 0.75 for b in range(n_blk)], axis=0), axis=0)
            train_f = _regrid_0p1_to_ero_0p25((blk_ge >= 2).astype(np.float32))
            max6_p75 = _regrid_0p1_to_ero_0p25(r6_p75)
            max6_p90 = _regrid_0p1_to_ero_0p25(r6_p90)
        else:
            max6_p75 = p75_liq_24
            max6_p90 = p90_liq_24
            train_f = np.zeros((ERO_NY, ERO_NX), dtype=np.float32)

        days_out[s_dt] = {
            "q24_p50_liq": p50_liq_24,
            "q24_p75_liq": p75_liq_24,
            "q24_p90_liq": p90_liq_24,
            "q24_p75_tot": p75_tot_24,
            "max6_p75_liq": max6_p75,
            "max6_p90_liq": max6_p90,
            "train_frac": train_f,
            "rain_frac": rain_frac,
        }
        save_map[f"d{idx}_p50_liq"] = p50_liq_24
        save_map[f"d{idx}_p75_liq"] = p75_liq_24
        save_map[f"d{idx}_p90_liq"] = p90_liq_24
        save_map[f"d{idx}_p75_tot"] = p75_tot_24
        save_map[f"d{idx}_m6_p75"] = max6_p75
        save_map[f"d{idx}_m6_p90"] = max6_p90
        save_map[f"d{idx}_train"] = train_f
        save_map[f"d{idx}_rfrac"] = rain_frac

    tmp = CACHE_DIR / f".tmp_ero_{init_tag}_{int(time.time()*1000)}.npz"
    try:
        np.savez(tmp, **save_map)
        tmp.replace(npz_path)
        _prune_cache("wn3_ero_0p25_*.npz", keep=3)
    except Exception:
        tmp.unlink(missing_ok=True)

    if verbose:
        print(f"  WeatherNext 3 Synoptic ({init_tag}Z, Days 1-5): built 0.25-deg CONUS grids in {time.perf_counter() - t_dl:.1f}s")
    return {"active": True, "init_dt": init_dt, "init_utc": init_dt.strftime("%Y-%m-%d %HZ"), "days": days_out}


_STATUS_SUMMARY_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def get_wn3_status_summary(force: bool = False) -> Dict[str, Any]:
    """Fast cached readiness & latest-cycle summary for UI status pill (/api/wn3_status)."""
    now_ts = time.time()
    if not force and _STATUS_SUMMARY_CACHE["data"] is not None and (now_ts - _STATUS_SUMMARY_CACHE["ts"] < 300.0):
        return _STATUS_SUMMARY_CACHE["data"]
    avail = wn3_available(force=force)
    cal_path = ROOT / "models" / "stage2_wn3_calibrator_v1.joblib"
    cal_ok = False
    cal_n = 0
    if cal_path.exists():
        try:
            import joblib as _jb
            b = _jb.load(cal_path)
            if isinstance(b, dict) and b.get("production_ready"):
                cal_ok = True
                cal_n = int(b.get("n_cases", 0))
        except Exception:
            pass
    latest_init = None
    if avail:
        try:
            disc = discover_latest_hourly_run()
            if disc is not None:
                latest_init = disc[0].strftime("%Y-%m-%dT%H:00Z")
        except Exception:
            pass
    out = {
        "active": bool(avail),
        "note": _PROBE_STATE.get("note", "Active" if avail else "Inactive"),
        "latest_init_utc": latest_init,
        "calibrator_active": cal_ok,
        "calibrator_n": cal_n,
    }
    _STATUS_SUMMARY_CACHE.update({"ts": now_ts, "data": out})
    return out
