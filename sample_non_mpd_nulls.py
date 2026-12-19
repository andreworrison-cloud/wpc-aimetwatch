"""
sample_non_mpd_nulls.py ? Causal Non-MPD Heavy-Rain Null & Unwarned-FFW Sampler (2020-2026)

Addresses WPC MPD selection bias by sampling heavy-rain corridors where NO MPD was issued:
  - Mode 1 (`--mode local-harvest`): Zero-network harvest of verified non-MPD candidates from
    benchmark_results/tle_recommender_history.jsonl + tle_verification_summary.json.
  - Mode 2 (`--mode historical-hrrr`): Resumable 2020-2026 causal HRRR f02-f07 heavy-rain
    clustering (strictly excluding active MPD overlap in [-3h, +6h]), verified via IEM SVS
    lifecycles (rescore_ffw_v5.score_mpd_v5), and enriched with identical Stage 2 v3 features
    (ETOPO5, 12Z CPC API, 0.1-deg NLCD, MRMS FLASH, HRRR f00).

Run `--mode historical-hrrr` ONLY after Tab 1's MPD backfill completes so workers never compete
for IEM MTArchive / AWS S3 bandwidth.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage
from shapely.geometry import MultiPoint, Polygon, shape

import enrich_stage2_features as esf
import met_hydro_features as mhf
import mpd_benchmark as mb
import rescore_ffw_v5 as rf5
import tle_qpf_engine as tqe
from train_stage2_flash_hrrr import extract_polygon_nlcd_0p1_features

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
LOCAL_OUT_CSV = BENCH_DIR / "stage2_non_mpd_local_harvest.csv"
HIST_OUT_CSV = BENCH_DIR / "stage2_non_mpd_nulls_2020_2026.csv"

_STOP_REQUESTED = False


def _handle_sigint(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[PAUSE] Ctrl+C received ? finishing current hour and saving checkpoint...", flush=True)


def _classify_domain(poly: Polygon) -> str:
    try:
        import metwatch_web as mw
        ctx = mw.get_ufvs_calibration_context(poly)
        if ctx and ctx.get("domain"):
            return str(ctx["domain"])
    except Exception:
        pass
    lat, lon = float(poly.centroid.y), float(poly.centroid.x)
    if lon <= -118.0:
        return "West Coast"
    if lon <= -103.0 and lat < 37.5:
        return "Southwest"
    if lon <= -103.0:
        return "Interior Mountain West"
    if lon <= -94.0 and lat >= 37.5:
        return "Northern Plains"
    if lon <= -90.0 and lat < 37.5:
        return "Southern Plains"
    if lat < 36.5:
        return "Southeast"
    return "Northeast"


def _extract_etopo_cpc_geom(
    poly: Polygon,
    dt: datetime,
    etopo_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cpc_tuple: Optional[Tuple[np.ndarray, Dict[Any, int], np.ndarray, np.ndarray]],
    api_w: np.ndarray,
) -> Dict[str, Any]:
    cx, cy = float(poly.centroid.x), float(poly.centroid.y)
    gf = esf.compute_geom_features(poly)
    doy = dt.timetuple().tm_yday
    out: Dict[str, Any] = {
        "doy_sin": round(math.sin(2.0 * math.pi * doy / 365.25), 4),
        "doy_cos": round(math.cos(2.0 * math.pi * doy / 365.25), 4),
        **gf,
    }

    if etopo_tuple is not None:
        etopo_sub, et_lats, et_lons = etopo_tuple
        er, ec, em = esf._grid_mask(poly, et_lats, et_lons)
        if er.size > 0 and ec.size > 0 and np.any(em):
            ev = np.maximum(etopo_sub[np.ix_(er, ec)][em], 0.0)
        else:
            ri = int(np.argmin(np.abs(et_lats - cy)))
            ci = int(np.argmin(np.abs(et_lons - cx)))
            ev = np.array([max(0.0, float(etopo_sub[ri, ci]))], dtype=np.float32)
        out.update({
            "elev_mean_m": round(float(np.mean(ev)), 1),
            "elev_max_m": round(float(np.max(ev)), 1),
            "elev_min_m": round(float(np.min(ev)), 1),
            "elev_relief_m": round(float(np.max(ev) - np.min(ev)), 1),
            "elev_std_m": round(float(np.std(ev)), 1),
        })

    ant = {
        "ant_1d_mean_in": np.nan, "ant_1d_max_in": np.nan,
        "ant_3d_mean_in": np.nan, "ant_3d_max_in": np.nan,
        "ant_7d_mean_in": np.nan, "ant_7d_max_in": np.nan,
        "ant_14d_mean_in": np.nan, "ant_14d_max_in": np.nan,
        "ant_30d_mean_in": np.nan, "ant_30d_max_in": np.nan,
        "ant_api_in": np.nan,
    }
    if cpc_tuple is not None:
        cpc_stack, date_to_idx, cpc_lats, cpc_lons = cpc_tuple
        last_cpc_day = dt.date() if dt.hour >= 12 else (dt.date() - timedelta(days=1))
        end_i = date_to_idx.get(last_cpc_day)
        if end_i is None:
            for back in (1, 2):
                end_i = date_to_idx.get(last_cpc_day - timedelta(days=back))
                if end_i is not None:
                    break
        if end_i is not None and end_i >= 29:
            sl = slice(end_i - 29, end_i + 1)
            cr, cc, cm = esf._grid_mask(poly, cpc_lats, cpc_lons)
            vals_30 = None
            if cr.size > 0 and cc.size > 0 and np.any(cm):
                blk = cpc_stack[sl][:, cr, :][:, :, cc][:, cm]
                good_cols = np.any(~np.isnan(blk), axis=0)
                if np.any(good_cols):
                    vals_30 = np.nan_to_num(blk[:, good_cols], nan=0.0)
            if vals_30 is None:
                ri = int(np.argmin(np.abs(cpc_lats - cy)))
                ci = int(np.argmin(np.abs(cpc_lons - cx)))
                r0, r1 = max(0, ri - 3), min(cpc_lats.size, ri + 4)
                c0, c1 = max(0, ci - 3), min(cpc_lons.size, ci + 4)
                sub_blk = cpc_stack[sl, r0:r1, c0:c1]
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
                ant["ant_api_in"] = round(float(np.mean(np.sum(vals_30 * api_w, axis=0))), 3)
    out.update(ant)
    return out


def _load_local_static_grids() -> Tuple[Any, Any, Optional[np.ndarray], np.ndarray]:
    api_w = np.array([0.85 ** (29 - i) for i in range(30)], dtype=np.float32)[:, None]
    urban_grid = tqe.load_or_fetch_nlcd_urban_0p1() if tqe.NLCD_URBAN_PATH.exists() else None
    etopo_tuple = None
    if (esf.CACHE_DIR / "ETOPO5.DOS").exists():
        etopo_tuple = esf.load_etopo5_conus()
    cpc_tuple = None
    if all((esf.CACHE_DIR / f"cpc_us_{yr}.nc").exists() for yr in range(2020, 2027)):
        cpc_tuple = esf.load_cpc_stack()
    return etopo_tuple, cpc_tuple, urban_grid, api_w


def run_local_harvest() -> None:
    """Zero-network harvest of verified non-MPD TLE candidates from local history & verification ledger."""
    hist_p = BENCH_DIR / "tle_recommender_history.jsonl"
    ver_p = BENCH_DIR / "tle_verification_summary.json"
    if not hist_p.exists():
        raise FileNotFoundError(f"Missing {hist_p}")

    ver_idx: Dict[Tuple[str, str, float, float], Dict[str, Any]] = {}
    if ver_p.exists():
        vobj = json.loads(ver_p.read_text(encoding="utf-8"))
        for r in vobj.get("results") or []:
            bh = str(r.get("base_hour_utc") or "")
            wid = str(r.get("window_id") or "")
            ctr = r.get("centroid") or []
            if bh and wid and len(ctr) >= 2:
                ver_idx[(bh, wid, round(float(ctr[0]), 2), round(float(ctr[1]), 2))] = r

    etopo_t, cpc_t, urban_grid, api_w = _load_local_static_grids()

    rows: List[Dict[str, Any]] = []
    n_total_06 = 0
    n_no_mpd = 0
    for ln in hist_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        scan = json.loads(ln)
        bh = str(scan.get("base_hour_utc") or "")
        win = (scan.get("windows") or {}).get("ACT_NOW_0_6H") or {}
        for c in win.get("candidates") or []:
            n_total_06 += 1
            if int(c.get("active_mpd_count", 0)) > 0:
                continue
            n_no_mpd += 1
            cid = str(c.get("id") or "")
            wid = str(c.get("window_id") or "ACT_NOW_0_6H")
            ctr = c.get("centroid") or []
            vr = ver_idx.get((bh, wid, round(float(ctr[0]), 2), round(float(ctr[1]), 2))) if len(ctr) >= 2 else None
            if vr is None:
                continue
            gj = (c.get("geojson") or {}).get("geometry")
            if not gj:
                continue
            poly = shape(gj)
            if not poly.is_valid:
                poly = poly.buffer(0)
            dt = datetime.fromisoformat(str(c.get("valid_start_utc") or bh).replace("Z", "+00:00"))
            qs = c.get("qpf_summary") or {}
            fh = c.get("flash_hydro") or {}
            me = c.get("meso_env") or {}
            st = _extract_etopo_cpc_geom(poly, dt, etopo_t, cpc_t, api_w)
            nl = extract_polygon_nlcd_0p1_features(poly, urban_grid)

            obs_any = int(vr.get("obs_any_ffw") or 0)
            obs_con = int(vr.get("obs_con_ffw") or 0)
            obs_ffe = int(vr.get("obs_ffe") or 0)
            hit_any = 1 if obs_any > 0 else 0
            obs_tier = "EMERGENCY" if obs_ffe > 0 else ("CONSIDERABLE" if obs_con > 0 else ("BASE" if hit_any else "NONE"))
            rows.append({
                "source_type": "NON_MPD_TLE_HARVEST",
                "sample_id": f"tle_{bh}_{cid}",
                "year": dt.year,
                "mpd_num": -1,
                "issue_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_hr": 6.0,
                "ufvs_domain": str(c.get("ufvs_domain") or _classify_domain(poly)),
                "season": "WARM" if 5 <= dt.month <= 9 else "COOL",
                "centroid_lat": round(float(poly.centroid.y), 4),
                "centroid_lon": round(float(poly.centroid.x), 4),
                "pardig_peak_1hr_in": float(qs.get("med_peak_1hr_in") or 0.0),
                "pardig_peak_3hr_in": float(qs.get("med_peak_3hr_in") or 0.0),
                "pardig_total_max_in": float(qs.get("med_total_max_in") or 0.0),
                "pardig_total_mean_in": float(qs.get("med_total_mean_in") or 0.0),
                "pardig_frac_ge_1in_pct": float(qs.get("med_area_ge1_pct") or 0.0),
                "pardig_frac_ge_2in_pct": np.nan,
                "ffw_preexisting_count": int(c.get("active_ffw_count", 0)),
                "ffw_prior_3h_count": int(c.get("prior_3h_ffw_count", 0)),
                "prior_mpd_24h_count": 0,
                "prior_mpd_72h_count": 0,
                "ffw_verified": hit_any,
                "ffw_verified_new_ext": hit_any,
                "ffw_verified_new_only": hit_any,
                "ffw_max_tier": obs_tier,
                "mpd_event_role": "NON_MPD_CANDIDATE",
                **st,
                **nl,
                "flash_crest_max": fh.get("crest_max", np.nan),
                "flash_soil_mean": fh.get("soil_mean_pct", np.nan),
                "flash_ffgmax_max": fh.get("ffgmax_max_pct", np.nan),
                "flash_arimax_max": fh.get("arimax_max_yr", np.nan),
                "hrrr_pwat_mm_max": me.get("pwat_mm_max", np.nan),
                "hrrr_pwat_pct_max": me.get("pwat_pct_max", np.nan),
                "hrrr_mucape_max": me.get("mucape_max", np.nan),
                "hrrr_corfidi_kt_min": me.get("corfidi_kt_min", np.nan),
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(LOCAL_OUT_CSV, index=False)
    n_pos = int(df_out["ffw_verified_new_ext"].sum()) if len(df_out) else 0
    n_null = len(df_out) - n_pos
    print(f"=== Non-MPD Local Harvest Summary (Zero Network) ===")
    print(f"  0-6h archived candidates scanned : {n_total_06} | non-MPD={n_no_mpd} | verified={len(df_out)}")
    print(f"  Breakdown: True Nulls (0 FFW)={n_null} | Unwarned FFW (no MPD)={n_pos}")
    print(f"  Saved -> {LOCAL_OUT_CSV}")


def _load_mpd_index(years: List[int]) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for yr in years:
        gp = BENCH_DIR / f"mpd_benchmark_full_{yr}.geojson"
        if not gp.exists():
            continue
        gj = json.loads(gp.read_text(encoding="utf-8"))
        for ft in gj.get("features") or []:
            p = ft.get("properties") or {}
            geom = ft.get("geometry")
            if not geom:
                continue
            try:
                poly = shape(geom)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                t0 = datetime.fromisoformat(str(p.get("issue_utc") or "").replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(str(p.get("expire_utc") or "").replace("Z", "+00:00"))
                recs.append({"t0": t0, "t1": t1, "poly": poly, "bounds": poly.bounds})
            except Exception:
                continue
    return recs


def _cluster_hrrr_heavy_rain(
    hourly_6: np.ndarray,
    land_mask: np.ndarray,
    min_3h_in: float = 1.25,
    min_6h_in: float = 1.75,
    min_cells: int = 4,
    max_clusters: int = 4,
) -> List[Dict[str, Any]]:
    """Clusters contiguous 0.1-deg CONUS land heavy-rain zones from a causal 6-hr HRRR QPF stack."""
    p1_max = np.max(hourly_6, axis=0)
    p3_rolls = np.stack([np.sum(hourly_6[i:i + 3], axis=0) for i in range(4)], axis=0)
    p3_max = np.max(p3_rolls, axis=0)
    p6_tot = np.sum(hourly_6, axis=0)

    hot = land_mask & ((p3_max >= min_3h_in) | (p6_tot >= min_6h_in))
    hot = ndimage.binary_dilation(hot, iterations=1) & land_mask
    labeled, n_lab = ndimage.label(hot, structure=np.ones((3, 3), dtype=int))
    if n_lab == 0:
        return []

    cands: List[Dict[str, Any]] = []
    for lbl in range(1, n_lab + 1):
        cm = labeled == lbl
        ys, xs = np.where(cm)
        if ys.size < min_cells:
            continue
        pts = [(float(tqe.LON_CENTERS[x]), float(tqe.LAT_CENTERS[y])) for y, x in zip(ys, xs)]
        hull = MultiPoint(pts).convex_hull.buffer(0.15)
        if not isinstance(hull, Polygon) or hull.area <= 0.0:
            continue
        pm = mhf._polygon_0p1_mask(hull) & land_mask
        if int(pm.sum()) < min_cells:
            pm = cm
        v1 = p1_max[pm]
        v3 = p3_max[pm]
        v6 = p6_tot[pm]
        cands.append({
            "poly": hull,
            "peak_1hr_in": round(float(np.max(v1)), 3),
            "peak_3hr_in": round(float(np.max(v3)), 3),
            "total_max_in": round(float(np.max(v6)), 3),
            "total_mean_in": round(float(np.mean(v6)), 3),
            "frac_ge_1in_pct": round(float(100.0 * np.mean(v6 >= 1.0)), 1),
            "frac_ge_2in_pct": round(float(100.0 * np.mean(v6 >= 2.0)), 1),
        })
    cands.sort(key=lambda d: (d["peak_3hr_in"], d["total_max_in"]), reverse=True)
    return cands[:max_clusters]


def _build_stratified_hours(years: List[int], samples_per_year: int, seed: int = 42) -> List[datetime]:
    """Generates seasonally & diurnally stratified synoptic hours (70% warm Apr-Oct, 30% cool Nov-Mar)."""
    rng = np.random.default_rng(seed)
    out: List[datetime] = []
    for yr in sorted(years, reverse=True):
        yr_end = datetime(yr, 12, 16, 18, tzinfo=timezone.utc) if yr == 2026 else datetime(yr, 12, 31, 18, tzinfo=timezone.utc)
        yr_start = datetime(yr, 1, 2, 0, tzinfo=timezone.utc)
        warm_pool, cool_pool = [], []
        cur = yr_start
        while cur <= yr_end:
            if cur.month in (4, 5, 6, 7, 8, 9, 10):
                warm_pool.append(cur)
            else:
                cool_pool.append(cur)
            cur += timedelta(hours=6)
        n_w = min(len(warm_pool), int(round(samples_per_year * 0.70)))
        n_c = min(len(cool_pool), samples_per_year - n_w)
        pick_w = [warm_pool[i] for i in rng.choice(len(warm_pool), size=n_w, replace=False)] if n_w > 0 else []
        pick_c = [cool_pool[i] for i in rng.choice(len(cool_pool), size=n_c, replace=False)] if n_c > 0 else []
        out.extend(sorted(pick_w + pick_c, reverse=True))
    return out


def run_historical_hrrr(years: List[int], samples_per_year: int, max_hours: int, seed: int) -> None:
    signal.signal(signal.SIGINT, _handle_sigint)
    print(f"=== Causal Historical Non-MPD Heavy-Rain Null Sampler ({min(years)}-{max(years)}) ===")
    etopo_t, cpc_t, urban_grid, api_w = _load_local_static_grids()
    land_mask = np.isfinite(urban_grid) if urban_grid is not None else np.ones((tqe.NY, tqe.NX), dtype=bool)
    mpd_recs = _load_mpd_index(years)
    print(f"  Loaded {len(mpd_recs)} historical MPDs for strict [-3h, +6h] exclusion.")

    done_hours = set()
    existing_rows: List[Dict[str, Any]] = []
    if HIST_OUT_CSV.exists() and HIST_OUT_CSV.stat().st_size > 0:
        df_ex = pd.read_csv(HIST_OUT_CSV)
        existing_rows = df_ex.to_dict("records")
        done_hours = set(df_ex["issue_utc"].astype(str).tolist())
        print(f"  Resuming from {HIST_OUT_CSV}: {len(existing_rows)} rows across {len(done_hours)} completed hours.")

    all_hours = _build_stratified_hours(years, samples_per_year, seed=seed)
    todo = [dt for dt in all_hours if dt.strftime("%Y-%m-%dT%H:%M:%SZ") not in done_hours]
    if max_hours > 0:
        todo = todo[:max_hours]
    print(f"  Scheduled synoptic hours: {len(todo)} (checkpoint every 10 hours; Ctrl+C pauses cleanly)")

    # Group by year so IEM SVS FFW lifecycles load once per year from local cache
    cache_dir = getattr(mb, "CACHE_DIR", BENCH_DIR / "cache")
    svs_by_yr: Dict[int, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    new_rows: List[Dict[str, Any]] = []
    t0_wall = time.perf_counter()

    for idx_h, t0_dt in enumerate(todo, 1):
        if _STOP_REQUESTED:
            break
        yr = t0_dt.year
        if yr not in svs_by_yr:
            y_s = datetime(yr, 1, 1, 0, tzinfo=timezone.utc)
            y_e = datetime(yr, 12, 31, 23, 59, tzinfo=timezone.utc)
            svs_by_yr[yr] = rf5.fetch_ffw_lifecycles_svs(y_s, y_e, cache_dir)
        events, actions = svs_by_yr[yr]

        cyc_dt = t0_dt - timedelta(hours=1)
        slices = [tqe._fetch_apcp_0p1("HRRR", cyc_dt, fhr) for fhr in range(2, 8)]
        if any(s is None for s in slices):
            continue
        hourly_6 = np.stack(slices, axis=0)
        clusters = _cluster_hrrr_heavy_rain(hourly_6, land_mask)
        if not clusters:
            continue

        # Filter out clusters overlapping any active/recent MPD in [t0-3h, t0+6h]
        w_lo, w_hi = t0_dt - timedelta(hours=3), t0_dt + timedelta(hours=6)
        act_mpds = [r for r in mpd_recs if r["t1"] >= w_lo and r["t0"] <= w_hi]
        valid_clusters = []
        for cl in clusters:
            poly = cl["poly"]
            b = poly.bounds
            overlaps = False
            for r in act_mpds:
                rb = r["bounds"]
                if rb[2] < b[0] or rb[0] > b[2] or rb[3] < b[1] or rb[1] > b[3]:
                    continue
                if poly.intersects(r["poly"]) and poly.intersection(r["poly"]).area > 0.0:
                    overlaps = True
                    break
            if not overlaps:
                valid_clusters.append(cl)
        if not valid_clusters:
            continue

        flash_res = mhf.fetch_mrms_flash_0p1(t0_dt - timedelta(minutes=10))
        hrrr_env = mhf.fetch_hrrr_f00_env_0p1(cyc_dt)

        t1_dt = t0_dt + timedelta(hours=6)
        p24_cut, p72_cut = t0_dt - timedelta(hours=24), t0_dt - timedelta(hours=72)
        recent_mpds = [r for r in mpd_recs if p72_cut <= r["t0"] < t0_dt]

        for k_cl, cl in enumerate(valid_clusters, 1):
            poly = cl["poly"]
            v5 = rf5.score_mpd_v5(events, actions, poly, t0_dt, t1_dt, min_overlap_pct=0.0)
            p24 = sum(1 for r in recent_mpds if r["t0"] >= p24_cut and poly.intersects(r["poly"]))
            p72 = sum(1 for r in recent_mpds if poly.intersects(r["poly"]))
            st = _extract_etopo_cpc_geom(poly, t0_dt, etopo_t, cpc_t, api_w)
            nl = extract_polygon_nlcd_0p1_features(poly, urban_grid)
            fh_hr = mhf.extract_polygon_flash_hrrr_features(poly, flash_res, hrrr_env)

            new_rows.append({
                "source_type": "NON_MPD_HIST_HRRR",
                "sample_id": f"null_{t0_dt.strftime('%Y%m%d%H')}_{k_cl}",
                "year": yr,
                "mpd_num": -(idx_h * 10 + k_cl),
                "issue_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_hr": 6.0,
                "ufvs_domain": _classify_domain(poly),
                "season": "WARM" if 5 <= t0_dt.month <= 9 else "COOL",
                "centroid_lat": round(float(poly.centroid.y), 4),
                "centroid_lon": round(float(poly.centroid.x), 4),
                "pardig_peak_1hr_in": cl["peak_1hr_in"],
                "pardig_peak_3hr_in": cl["peak_3hr_in"],
                "pardig_total_max_in": cl["total_max_in"],
                "pardig_total_mean_in": cl["total_mean_in"],
                "pardig_frac_ge_1in_pct": cl["frac_ge_1in_pct"],
                "pardig_frac_ge_2in_pct": cl["frac_ge_2in_pct"],
                "ffw_preexisting_count": int(v5.get("ffw_preexisting_count", 0)),
                "ffw_prior_3h_count": int(v5.get("ffw_prior_3h_count", 0)),
                "prior_mpd_24h_count": int(p24),
                "prior_mpd_72h_count": int(p72),
                "ffw_verified": int(v5.get("ffw_verified", 0)),
                "ffw_verified_new_only": int(v5.get("ffw_verified_new_only", 0)),
                "ffw_verified_new_ext": int(v5.get("ffw_verified_new_ext", 0)),
                "ffw_max_tier": str(v5.get("ffw_max_tier") or "NONE"),
                "mpd_event_role": "NON_MPD_NULL_SAMPLE",
                "flash_ok": int(bool(flash_res.get("ok"))),
                "hrrr_ok": int(bool(hrrr_env.get("ok"))),
                **st,
                **nl,
                **fh_hr,
            })

        if idx_h % 10 == 0 or idx_h == len(todo) or _STOP_REQUESTED:
            all_df = pd.DataFrame(existing_rows + new_rows)
            if len(all_df):
                for _att in range(10):
                    try:
                        all_df.to_csv(HIST_OUT_CSV, index=False)
                        break
                    except PermissionError:
                        time.sleep(min(3.0, 0.25 * (1.6 ** _att)))
            rate = idx_h / max((time.perf_counter() - t0_wall) / 60.0, 1e-6)
            print(f"  [{idx_h:4d}/{len(todo)}] rows={len(existing_rows)+len(new_rows)} | rate={rate:.1f} hrs/min", flush=True)

    print(f"[DONE] Saved {len(existing_rows) + len(new_rows)} non-MPD rows -> {HIST_OUT_CSV}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal Non-MPD Heavy-Rain Null & Unwarned-FFW Sampler")
    ap.add_argument("--mode", choices=("local-harvest", "historical-hrrr"), default="local-harvest")
    ap.add_argument("--years", default="2020-2026")
    ap.add_argument("--samples-per-year", type=int, default=120)
    ap.add_argument("--max-hours", type=int, default=0, help="Cap synoptic hours processed (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "local-harvest":
        run_local_harvest()
        return

    if "-" in args.years:
        y0, y1 = [int(x) for x in args.years.split("-", 1)]
        yrs = list(range(y0, y1 + 1))
    else:
        yrs = [int(x) for x in args.years.split(",")]
    run_historical_hrrr(yrs, args.samples_per_year, args.max_hours, args.seed)


if __name__ == "__main__":
    main()
