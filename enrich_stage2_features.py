"""
enrich_stage2_features.py
Extracts strictly pre-issue Stage 2 Hydrologic, Topographic, Geometric, and Basin-Memory
features for all 12,428 MPDs (2016-2026) and saves them to:
  benchmark_results/stage2_features_2016_2026.csv

Anti-leakage guarantee on CPC US Unified Daily Precip (12Z-to-12Z gauge day):
  - issue_utc.hour >= 12 -> latest complete CPC day is issue_utc.date()
  - issue_utc.hour <  12 -> latest complete CPC day is issue_utc.date() - 1 day
"""
from __future__ import annotations

import json
import math
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import xarray as xr
from shapely.geometry import shape
from shapely.ops import transform as shp_transform
from shapely.prepared import prep

BENCH_DIR = Path("benchmark_results")
CACHE_DIR = Path("stage2_cache")
OUT_CSV = BENCH_DIR / "stage2_features_2016_2026.csv"

CPC_URL_TMPL = "https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/RT/precip.V1.0.{yr}.nc"
ETOPO5_URL = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO5/TOPO/ETOPO5/ETOPO5.DOS"


def download_if_missing(url: str, dest: Path, label: str) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        return
    print(f"  Downloading {label} -> {dest.name} ...", flush=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)


def load_cpc_stack() -> Tuple[np.ndarray, Dict[date, int], np.ndarray, np.ndarray]:
    """Loads 2015-2026 CPC CONUS daily precip (inches, float32) into a unified (T, lat, lon) array."""
    CACHE_DIR.mkdir(exist_ok=True)
    arrays: List[np.ndarray] = []
    dates: List[date] = []
    lats = lons = None

    for yr in range(2015, 2027):
        nc_path = CACHE_DIR / f"cpc_us_{yr}.nc"
        download_if_missing(CPC_URL_TMPL.format(yr=yr), nc_path, f"CPC US {yr}")
        with xr.open_dataset(nc_path) as ds:
            if lats is None:
                lats = ds["lat"].values.astype(np.float64)
                lons_360 = ds["lon"].values.astype(np.float64)
                lons = np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)
            p_mm = ds["precip"].values.astype(np.float32)
            p_mm = np.where((p_mm >= 0.0) & (p_mm <= 700.0), p_mm, np.nan)
            arrays.append(p_mm / np.float32(25.4))
            ts = pd.to_datetime(ds["time"].values)
            dates.extend(t.date() for t in ts)

    stack = np.concatenate(arrays, axis=0)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    print(f"Loaded CPC stack: shape={stack.shape} | span={dates[0]} to {dates[-1]}")
    return stack, date_to_idx, lats, lons


def load_etopo5_conus() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads ETOPO5 5-arcmin elevation (meters) cropped to CONUS with orientation verification."""
    CACHE_DIR.mkdir(exist_ok=True)
    bin_path = CACHE_DIR / "ETOPO5.DOS"
    download_if_missing(ETOPO5_URL, bin_path, "ETOPO5 Global Elevation")

    raw = np.fromfile(bin_path, dtype="<i2")
    if raw.size != 2160 * 4320:
        raise RuntimeError(f"Unexpected ETOPO5 size: {raw.size}")
    grid = raw.reshape((2160, 4320))

    lats_all = 90.0 - np.arange(2160, dtype=np.float64) / 12.0
    lons_360 = np.arange(4320, dtype=np.float64) / 12.0

    # Orientation sanity check: Denver (39.74, -104.99) & New Orleans (29.95, -90.07)
    def _sample(lat: float, lon: float) -> int:
        r = int(round((90.0 - lat) * 12.0))
        c = int(round((lon % 360.0) * 12.0)) % 4320
        return int(grid[r, c])

    den_m = _sample(39.74, -104.99)
    nola_m = _sample(29.95, -90.07)
    print(f"ETOPO5 orientation check: Denver={den_m}m | New Orleans={nola_m}m")
    assert 1200 <= den_m <= 2300 and -50 <= nola_m <= 100, f"ETOPO5 check failed: {den_m}, {nola_m}"

    lat_mask = (lats_all >= 18.0) & (lats_all <= 55.0)
    lon_mask = (lons_360 >= 225.0) & (lons_360 <= 305.0)
    sub = grid[np.ix_(lat_mask, lon_mask)].astype(np.float32)
    lats = lats_all[lat_mask]
    lons = lons_360[lon_mask] - 360.0
    return sub, lats, lons


def _grid_mask(geom, lats: np.ndarray, lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (row_idx, col_idx, mask_2d_bool) for sub-grid inside geom bounding box."""
    minx, miny, maxx, maxy = geom.bounds
    pad_lat = abs(float(lats[1] - lats[0])) * 1.1
    pad_lon = abs(float(lons[1] - lons[0])) * 1.1
    r_idx = np.where((lats >= miny - pad_lat) & (lats <= maxy + pad_lat))[0]
    c_idx = np.where((lons >= minx - pad_lon) & (lons <= maxx + pad_lon))[0]
    if r_idx.size == 0 or c_idx.size == 0:
        return r_idx, c_idx, np.zeros((0, 0), dtype=bool)

    sub_lats = lats[r_idx]
    sub_lons = lons[c_idx]
    lon2d, lat2d = np.meshgrid(sub_lons, sub_lats)

    try:
        from shapely import contains_xy
        m = contains_xy(geom, lon2d, lat2d)
    except Exception:
        from shapely.geometry import Point
        pg = prep(geom)
        m = np.zeros(lon2d.shape, dtype=bool)
        for i in range(sub_lats.size):
            for j in range(sub_lons.size):
                if pg.contains(Point(float(sub_lons[j]), float(sub_lats[i]))):
                    m[i, j] = True
    return r_idx, c_idx, m


def compute_geom_features(geom) -> Dict[str, Any]:
    cy = float(geom.centroid.y)
    kx = 111.320 * math.cos(math.radians(cy))
    ky = 110.574
    g_km = shp_transform(lambda x, y, z=None: (x * kx, y * ky), geom)
    area_km2 = float(g_km.area)
    perim_km = float(g_km.length)
    compact = (4.0 * math.pi * area_km2 / (perim_km * perim_km)) if perim_km > 0 else 0.0

    minx, miny, maxx, maxy = g_km.bounds
    w_km = max(1e-3, float(maxx - minx))
    h_km = max(1e-3, float(maxy - miny))
    aspect = w_km / h_km

    if geom.geom_type == "Polygon":
        n_v = max(0, len(geom.exterior.coords) - 1)
    elif geom.geom_type == "MultiPolygon":
        n_v = sum(max(0, len(g.exterior.coords) - 1) for g in geom.geoms)
    else:
        n_v = 0

    return {
        "poly_area_km2": round(area_km2, 1),
        "poly_perim_km": round(perim_km, 1),
        "poly_compactness": round(compact, 4),
        "poly_bbox_aspect": round(aspect, 3),
        "poly_n_vertices": int(n_v),
    }


def main() -> None:
    cpc_stack, date_to_idx, cpc_lats, cpc_lons = load_cpc_stack()
    etopo_sub, et_lats, et_lons = load_etopo5_conus()

    # Precompute 30-day exponential decay weights for API (k=0.85, newest day first/last aligned)
    api_w = np.array([0.85 ** (29 - i) for i in range(30)], dtype=np.float32)[:, None]

    # Load all 11 years of GeoJSON features chronologically
    records: List[Dict[str, Any]] = []
    for fp in sorted(BENCH_DIR.glob("mpd_benchmark_full_*.geojson")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        for feat in data.get("features", []):
            p = feat.get("properties") or {}
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            issue_str = str(p.get("issue_utc") or "")
            issue_dt = datetime.fromisoformat(issue_str.replace("Z", "+00:00"))
            records.append({
                "year": int(p["year"]),
                "mpd_num": int(p["mpd_num"]),
                "issue_dt": issue_dt,
                "geom": geom,
            })

    records.sort(key=lambda r: (r["issue_dt"], r["year"], r["mpd_num"]))
    print(f"Processing Stage 2 features for {len(records)} MPDs (2016-2026)...", flush=True)

    # Sliding 72-hr window for strictly pre-issue overlapping MPD memory
    prior_win: deque = deque()
    rows_out: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records, 1):
        dt = rec["issue_dt"]
        geom = rec["geom"]
        cx, cy = float(geom.centroid.x), float(geom.centroid.y)

        # 1. Prior overlapping MPDs strictly before issue_dt (24h & 72h)
        cut72 = dt - timedelta(hours=72)
        cut24 = dt - timedelta(hours=24)
        while prior_win and prior_win[0]["issue_dt"] < cut72:
            prior_win.popleft()

        p24 = p72 = 0
        for prev in prior_win:
            if prev["issue_dt"] >= dt:
                continue
            if geom.intersects(prev["geom"]) and geom.intersection(prev["geom"]).area > 0.0:
                p72 += 1
                if prev["issue_dt"] >= cut24:
                    p24 += 1
        prior_win.append({"issue_dt": dt, "geom": geom})

        # 2. Polygon geometry + cyclic day-of-year
        gf = compute_geom_features(geom)
        doy = dt.timetuple().tm_yday
        doy_sin = round(math.sin(2.0 * math.pi * doy / 365.25), 4)
        doy_cos = round(math.cos(2.0 * math.pi * doy / 365.25), 4)

        # 3. ETOPO5 Topography (clamp underwater <0 to 0m for land relief)
        er, ec, em = _grid_mask(geom, et_lats, et_lons)
        if er.size > 0 and ec.size > 0 and np.any(em):
            ev = np.maximum(etopo_sub[np.ix_(er, ec)][em], 0.0)
        else:
            ri = int(np.argmin(np.abs(et_lats - cy)))
            ci = int(np.argmin(np.abs(et_lons - cx)))
            ev = np.array([max(0.0, float(etopo_sub[ri, ci]))], dtype=np.float32)

        elev_mean = round(float(np.mean(ev)), 1)
        elev_max = round(float(np.max(ev)), 1)
        elev_min = round(float(np.min(ev)), 1)
        elev_relief = round(elev_max - elev_min, 1)
        elev_std = round(float(np.std(ev)), 1)

        # 4. Strict pre-issue CPC Antecedent Precip (12Z gauge-day boundary)
        last_cpc_day = dt.date() if dt.hour >= 12 else (dt.date() - timedelta(days=1))
        end_i = date_to_idx.get(last_cpc_day)
        # If latest day slightly lags RT feed, step back up to 2 days max
        if end_i is None:
            for back in (1, 2):
                end_i = date_to_idx.get(last_cpc_day - timedelta(days=back))
                if end_i is not None:
                    break

        ant: Dict[str, Optional[float]] = {
            "ant_1d_mean_in": None, "ant_1d_max_in": None,
            "ant_3d_mean_in": None, "ant_3d_max_in": None,
            "ant_7d_mean_in": None, "ant_7d_max_in": None,
            "ant_14d_mean_in": None, "ant_14d_max_in": None,
            "ant_30d_mean_in": None, "ant_30d_max_in": None,
            "ant_api_in": None,
        }

        if end_i is not None and end_i >= 29:
            sl = slice(end_i - 29, end_i + 1)  # 30 days inclusive
            cr, cc, cm = _grid_mask(geom, cpc_lats, cpc_lons)
            vals_30 = None  # shape (30, n_valid_cells)
            if cr.size > 0 and cc.size > 0 and np.any(cm):
                blk = cpc_stack[sl][:, cr, :][:, :, cc][:, cm]  # (30, n_cells)
                good_cols = np.any(~np.isnan(blk), axis=0)
                if np.any(good_cols):
                    vals_30 = np.nan_to_num(blk[:, good_cols], nan=0.0)

            # Fallback to nearest CONUS land cell within ~0.75 deg for tiny/coastal MPDs
            if vals_30 is None:
                ri = int(np.argmin(np.abs(cpc_lats - cy)))
                ci = int(np.argmin(np.abs(cpc_lons - cx)))
                r0, r1 = max(0, ri - 3), min(cpc_lats.size, ri + 4)
                c0, c1 = max(0, ci - 3), min(cpc_lons.size, ci + 4)
                sub_blk = cpc_stack[sl, r0:r1, c0:c1]  # (30, dr, dc)
                valid_2d = np.any(~np.isnan(sub_blk), axis=0)
                if np.any(valid_2d):
                    vr, vc = np.where(valid_2d)
                    d2 = (cpc_lats[r0 + vr] - cy) ** 2 + (cpc_lons[c0 + vc] - cx) ** 2
                    k = int(np.argmin(d2))
                    vals_30 = np.nan_to_num(sub_blk[:, vr[k], vc[k]], nan=0.0)[:, None]

            if vals_30 is not None:
                for days in (1, 3, 7, 14, 30):
                    s_cells = np.sum(vals_30[-days:, :], axis=0)
                    ant[f"ant_{days}d_mean_in"] = round(float(np.mean(s_cells)), 3)
                    ant[f"ant_{days}d_max_in"] = round(float(np.max(s_cells)), 3)
                api_cells = np.sum(vals_30 * api_w, axis=0)
                ant["ant_api_in"] = round(float(np.mean(api_cells)), 3)

        rows_out.append({
            "year": rec["year"],
            "mpd_num": rec["mpd_num"],
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
            "prior_mpd_24h_count": p24,
            "prior_mpd_72h_count": p72,
            **gf,
            "elev_mean_m": elev_mean,
            "elev_max_m": elev_max,
            "elev_min_m": elev_min,
            "elev_relief_m": elev_relief,
            "elev_std_m": elev_std,
            **ant,
        })

        if idx % 2500 == 0 or idx == len(records):
            print(f"  Enriched {idx:5d}/{len(records)} MPDs...", flush=True)

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved Stage 2 feature table: {OUT_CSV} ({len(df_out)} rows, {len(df_out.columns)} cols)")

    # Quick coverage & sanity audit
    ant_ok = int(df_out["ant_7d_mean_in"].notna().sum())
    print(f"Coverage audit : Antecedent CPC={ant_ok}/{len(df_out)} ({100.0*ant_ok/len(df_out):.2f}%) | ETOPO5=100%")
    print(f"Medians (11y)  : Area={df_out['poly_area_km2'].median():,.0f} km2 | Relief={df_out['elev_relief_m'].median():.0f}m | "
          f"Ant1d={df_out['ant_1d_mean_in'].median():.2f}\" | Ant7d={df_out['ant_7d_mean_in'].median():.2f}\" | "
          f"Ant30d={df_out['ant_30d_mean_in'].median():.2f}\" | API={df_out['ant_api_in'].median():.2f}\"")
    print(f"Prior MPDs     : >=1 in 24h={(df_out['prior_mpd_24h_count']>0).mean()*100:.1f}% | >=1 in 72h={(df_out['prior_mpd_72h_count']>0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
