"""
backfill_wn3_ml.py -- Parallel 2024-2026 WeatherNext 3 MPD Backfill & Leak-Free Stage 2 WN3 Calibrator
- Uses 6 concurrent GCS Zarr workers + lazy total_precipitation_1hr fallback + 2-lead T2m sampling (~8x faster)
- Resumes seamlessly from benchmark_results/wn3_mpd_hindcast_2024_2026.csv
- Trains & time-split validates models/stage2_wn3_calibrator_v1.joblib using PURELY FORECAST WN3 QPF (zero obs leakage)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.prepared import prep
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, roc_auc_score

import wn3_engine as w3

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
DOCS_BENCH_DIR = ROOT / "docs" / "data" / "benchmarks"
OUT_CSV = BENCH_DIR / "wn3_mpd_hindcast_2024_2026.csv"
CAL_OUT = ROOT / "models" / "stage2_wn3_calibrator_v1.joblib"

CSV_COLS = [
    "mpd_key", "year", "mpd_num", "issue_utc", "init_utc", "lag_h", "n_cells",
    "wn3_max_1hr_p90_in", "wn3_max_3hr_mean_in", "wn3_max_3hr_p75_in", "wn3_max_3hr_p90_in",
    "wn3_max_6hr_mean_in", "wn3_max_6hr_p75_in", "wn3_max_6hr_p90_in",
    "wn3_areal_6hr_mean_in", "wn3_spread_3h_in", "wn3_spread_6h_in",
    "wn3_area_ge1_pct", "wn3_area_ge2_pct", "wn3_liquid_frac_pct", "wn3_t2m_mean_c",
]

_CSV_LOCK = threading.Lock()


def _parse_utc(s: str) -> datetime:
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _load_mpds(years: List[int]) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    for yr in years:
        fp = BENCH_DIR / f"mpd_benchmark_full_{yr}.geojson"
        if not fp.exists():
            continue
        gj = json.loads(fp.read_text(encoding="utf-8"))
        for f in gj.get("features", []):
            p = f.get("properties") or {}
            geom = shape(f["geometry"])
            mnum = str(p.get("mpd_num") or "").zfill(4)
            iss = p.get("issue_utc")
            if not iss or geom.is_empty:
                continue
            t0 = _parse_utc(iss)
            recs.append({
                "mpd_key": f"{yr}_{mnum}",
                "year": yr,
                "mpd_num": mnum,
                "issue_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "issue_dt": t0,
                "geom": geom,
                "props": p,
            })
    return recs


def _load_done_keys() -> set[str]:
    if not OUT_CSV.exists():
        return set()
    done = set()
    with OUT_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("mpd_key"):
                done.add(row["mpd_key"])
    return done


def _append_rows(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with _CSV_LOCK:
        new_file = not OUT_CSV.exists() or OUT_CSV.stat().st_size == 0
        with OUT_CSV.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLS)
            if new_file:
                w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in CSV_COLS})


def _process_init_group(
    yr: int,
    init_dt: datetime,
    mpd_list: List[Dict[str, Any]],
    yearly_ds: Dict[int, Any],
) -> Tuple[int, datetime, List[Dict[str, Any]], float, str]:
    import obstore
    import xarray as xr
    import zarr

    t_g = time.perf_counter()
    lead_spans = []
    for r in mpd_list:
        l0 = max(0, int(math.floor((r["issue_dt"] - init_dt).total_seconds() / 3600.0)))
        lead_spans.append((l0, l0 + 6))
    min_l = min(a for a, _ in lead_spans)
    max_l = max(b for _, b in lead_spans)

    minx = max(-129.8, min(r["geom"].bounds[0] for r in mpd_list) - 0.25)
    miny = max(22.2, min(r["geom"].bounds[1] for r in mpd_list) - 0.25)
    maxx = min(-62.2, max(r["geom"].bounds[2] for r in mpd_list) + 0.25)
    maxy = min(51.8, max(r["geom"].bounds[3] for r in mpd_list) + 0.25)

    try:
        if yr in (2024, 2025):
            ds = yearly_ds[yr]
            ds_sel = ds.sel(init_time=np.datetime64(init_dt.replace(tzinfo=None)))
        else:
            ds_sel = None
            for fb_h in (0, 1, 2, 3):
                cand_dt = init_dt - timedelta(hours=fb_h)
                pref = f"{w3.ROOT_PREFIX}/2026_to_present/{cand_dt.strftime('%Y%m%d_%H')}hr_01_preds/predictions.zarr"
                try:
                    st = obstore.store.GCSStore(bucket=w3.BUCKET, prefix=pref)
                    obstore.head(st, "zarr.json")
                    ds_sel = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
                    if fb_h > 0:
                        init_dt = cand_dt
                        lead_spans = [(max(0, int(math.floor((r["issue_dt"] - init_dt).total_seconds() / 3600.0))), max(0, int(math.floor((r["issue_dt"] - init_dt).total_seconds() / 3600.0))) + 6) for r in mpd_list]
                        min_l = min(a for a, _ in lead_spans)
                        max_l = max(b for _, b in lead_spans)
                    break
                except Exception:
                    continue
            if ds_sel is None:
                return yr, init_dt, [], time.perf_counter() - t_g, "missing_2026_init"

        n_lt = int(ds_sel.sizes.get("lead_time", 48))
        if min_l >= n_lt:
            return yr, init_dt, [], time.perf_counter() - t_g, "lead_oob"
        max_l = min(n_lt, max_l)

        lat_c = "lat_0p1" if "lat_0p1" in ds_sel.coords else "lat"
        lon_c = "lon_0p1" if "lon_0p1" in ds_sel.coords else "lon"
        lat_asc = bool(float(ds_sel[lat_c][0]) < float(ds_sel[lat_c][-1]))
        lat_sl = slice(miny, maxy) if lat_asc else slice(maxy, miny)
        lon_sl = slice(minx % 360.0, maxx % 360.0)

        # Fetch PARDIG (3 vars) first; only pull total_precipitation_1hr if NaN encountered
        has_exp = "experimental_tp_1hr_p90" in ds_sel.data_vars
        p_base = "experimental_tp_1hr" if has_exp else "total_precipitation_1hr"
        p_vars = [f"{p_base}_mean", f"{p_base}_p75", f"{p_base}_p90"]
        sub = ds_sel[p_vars].sel({lat_c: lat_sl, lon_c: lon_sl}).isel(lead_time=slice(min_l, max_l)).load()

        lats = np.asarray(sub[lat_c].values, dtype=float)
        lons = ((np.asarray(sub[lon_c].values, dtype=float) + 180.0) % 360.0) - 180.0
        a_mean = np.asarray(sub[f"{p_base}_mean"].values, dtype=np.float32)
        a_p75 = np.asarray(sub[f"{p_base}_p75"].values, dtype=np.float32)
        a_p90 = np.asarray(sub[f"{p_base}_p90"].values, dtype=np.float32)

        # Lazy fallback only if PARDIG has NaNs inside the bounding box
        if has_exp and (not np.all(np.isfinite(a_p90))) and ("total_precipitation_1hr_p90" in ds_sel.data_vars):
            sub_fb = ds_sel[["total_precipitation_1hr_mean", "total_precipitation_1hr_p75", "total_precipitation_1hr_p90"]].sel(
                {lat_c: lat_sl, lon_c: lon_sl}
            ).isel(lead_time=slice(min_l, max_l)).load()
            a_mean = np.where(np.isfinite(a_mean), a_mean, np.asarray(sub_fb["total_precipitation_1hr_mean"].values, dtype=np.float32))
            a_p75 = np.where(np.isfinite(a_p75), a_p75, np.asarray(sub_fb["total_precipitation_1hr_p75"].values, dtype=np.float32))
            a_p90 = np.where(np.isfinite(a_p90), a_p90, np.asarray(sub_fb["total_precipitation_1hr_p90"].values, dtype=np.float32))

        a_mean = np.maximum(0.0, np.nan_to_num(a_mean, nan=0.0)) * w3.M2IN
        a_p75 = np.maximum(0.0, np.nan_to_num(a_p75, nan=0.0)) * w3.M2IN
        a_p90 = np.maximum(0.0, np.nan_to_num(a_p90, nan=0.0)) * w3.M2IN

        # Fast 2-lead T2m sample (start & mid of span) cuts T2m GCS reads 3x
        a_t2c = None
        if "temperature_2m_p50" in ds_sel.data_vars:
            t_leads = sorted(set([min_l, min(max_l - 1, (min_l + max_l - 1) // 2)]))
            sub_t = ds_sel["temperature_2m_p50"].sel({lat_c: lat_sl, lon_c: lon_sl}).isel(lead_time=t_leads).load()
            a_t2c = np.asarray(sub_t.values, dtype=np.float32) - 273.15

        batch_rows: List[Dict[str, Any]] = []
        for r, (l0, l1) in zip(mpd_list, lead_spans):
            s0 = max(0, l0 - min_l)
            s1 = min(a_p90.shape[0], l1 - min_l)
            if s1 <= s0:
                continue
            pb = prep(r["geom"].buffer(0.08))
            mask = np.array([[pb.contains(Point(float(x), float(y))) for x in lons] for y in lats], dtype=bool)
            if not np.any(mask):
                cy, cx = r["geom"].centroid.y, r["geom"].centroid.x
                mask[int(np.argmin(np.abs(lats - cy))), int(np.argmin(np.abs(lons - cx)))] = True
            n_cells = int(np.sum(mask))

            m_sl = np.where(mask[None, :, :], a_mean[s0:s1], np.nan)
            q75_sl = np.where(mask[None, :, :], a_p75[s0:s1], np.nan)
            q90_sl = np.where(mask[None, :, :], a_p90[s0:s1], np.nan)

            def _roll3(arr: np.ndarray) -> float:
                if arr.shape[0] < 3:
                    return round(float(np.nanmax(np.where(mask, np.nansum(arr, axis=0), np.nan))), 3)
                return round(float(np.nanmax([np.where(mask, np.nansum(arr[i:i+3], axis=0), np.nan) for i in range(arr.shape[0] - 2)])), 3)

            tot_m = np.where(mask, np.nansum(m_sl, axis=0), np.nan)
            tot_75 = np.where(mask, np.nansum(q75_sl, axis=0), np.nan)
            tot_90 = np.where(mask, np.nansum(q90_sl, axis=0), np.nan)

            m3 = _roll3(m_sl)
            p75_3 = _roll3(q75_sl)
            p90_3 = _roll3(q90_sl)
            m6 = round(float(np.nanmax(tot_m)), 3)
            p75_6 = round(float(np.nanmax(tot_75)), 3)
            p90_6 = round(float(np.nanmax(tot_90)), 3)

            liq_pct, t2_mean = 100.0, 15.0
            if a_t2c is not None:
                tc = np.where(mask[None, :, :], a_t2c, np.nan)
                vt = np.isfinite(tc)
                if np.any(vt):
                    liq_pct = round(100.0 * float(np.mean(tc[vt] >= 0.5)), 1)
                    t2_mean = round(float(np.nanmean(tc[vt])), 1)

            batch_rows.append({
                "mpd_key": r["mpd_key"],
                "year": r["year"],
                "mpd_num": r["mpd_num"],
                "issue_utc": r["issue_utc"],
                "init_utc": init_dt.strftime("%Y-%m-%dT%H:00Z"),
                "lag_h": round((r["issue_dt"] - init_dt).total_seconds() / 3600.0, 1),
                "n_cells": n_cells,
                "wn3_max_1hr_p90_in": round(float(np.nanmax(q90_sl)), 3),
                "wn3_max_3hr_mean_in": m3,
                "wn3_max_3hr_p75_in": p75_3,
                "wn3_max_3hr_p90_in": p90_3,
                "wn3_max_6hr_mean_in": m6,
                "wn3_max_6hr_p75_in": p75_6,
                "wn3_max_6hr_p90_in": p90_6,
                "wn3_areal_6hr_mean_in": round(float(np.nanmean(tot_m)), 3),
                "wn3_spread_3h_in": round(max(0.0, p90_3 - m3), 3),
                "wn3_spread_6h_in": round(max(0.0, p90_6 - m6), 3),
                "wn3_area_ge1_pct": round(100.0 * float(np.sum(np.isfinite(tot_90) & (tot_90 >= 1.0))) / n_cells, 1),
                "wn3_area_ge2_pct": round(100.0 * float(np.sum(np.isfinite(tot_90) & (tot_90 >= 2.0))) / n_cells, 1),
                "wn3_liquid_frac_pct": liq_pct,
                "wn3_t2m_mean_c": t2_mean,
            })

        return yr, init_dt, batch_rows, time.perf_counter() - t_g, "ok"
    except Exception as exc:
        return yr, init_dt, [], time.perf_counter() - t_g, f"{type(exc).__name__}: {str(exc)[:90]}"


def run_backfill(years: List[int], min_lag_h: int = 6, max_inits: int = 0, workers: int = 6) -> None:
    import obstore
    import xarray as xr
    import zarr

    if not w3.wn3_available(force=True):
        raise RuntimeError("WeatherNext 3 GCS allowlist is not active in this environment.")

    recs = _load_mpds(years)
    done = _load_done_keys()
    todo = [r for r in recs if r["mpd_key"] not in done]
    print(f"=== Parallel WeatherNext 3 ML Archive Backfill ({years}, min_lag={min_lag_h}h, workers={workers}) ===")
    print(f"  Total MPDs: {len(recs)} | Already cached: {len(done)} | Remaining: {len(todo)}")
    if not todo:
        return

    groups: Dict[Tuple[int, datetime], List[Dict[str, Any]]] = defaultdict(list)
    for r in todo:
        t_target = r["issue_dt"] - timedelta(hours=min_lag_h)
        init_dt = t_target.replace(hour=(t_target.hour // 6) * 6, minute=0, second=0, microsecond=0)
        groups[(init_dt.year, init_dt)].append(r)

    grp_items = sorted(groups.items(), key=lambda kv: kv[0], reverse=True)
    if max_inits > 0:
        grp_items = grp_items[:max_inits]
    print(f"  Queued {len(grp_items)} unique 6-hr init cycles ({sum(len(v) for _, v in grp_items)} MPDs)")

    # Pre-open yearly 2024/2025 stores once so worker threads share metadata cleanly
    yearly_ds: Dict[int, Any] = {}
    for yr in sorted(set(y for (y, _), _ in grp_items if y in (2024, 2025))):
        st = obstore.store.GCSStore(bucket=w3.BUCKET, prefix=f"{w3.ROOT_PREFIX}/{yr}/6hr_inits.zarr")
        yearly_ds[yr] = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})

    t_all = time.perf_counter()
    completed = 0
    scored_total = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_process_init_group, yr, idt, mlist, yearly_ds) for (yr, idt), mlist in grp_items]
        for fut in as_completed(futs):
            yr, idt, rows, dt_s, status = fut.result()
            completed += 1
            if status == "ok" and rows:
                _append_rows(rows)
                scored_total += len(rows)
            elif status != "ok":
                skipped += 1
            if completed <= 3 or completed % 15 == 0 or completed == len(grp_items):
                el = time.perf_counter() - t_all
                rate = completed / max(el, 0.1)
                eta_m = (len(grp_items) - completed) / max(rate, 1e-4) / 60.0
                print(f"  [{completed:4d}/{len(grp_items)}] {yr} {idt.strftime('%m-%d %HZ')} -> +{len(rows)} MPDs | added={scored_total} (cached={len(done)+scored_total}, skip={skipped}) | {el/completed:.2f}s/cyc eff | ETA {eta_m:.1f}m")


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def train_wn3_forecast_calibrator() -> None:
    """
    Leak-free forecast-space evaluation & calibration:
    Scores every cached 2024-2026 MPD through Stage 2 v3.0 using ONLY forecast WeatherNext 3 QPF
    (ZERO observed PARDIG rainfall), then time-split cross-validates a WN3 forecast calibrator.
    """
    if not OUT_CSV.exists():
        raise FileNotFoundError(f"Missing {OUT_CSV} -- run backfill first.")
    df_wn = pd.read_csv(OUT_CSV).drop_duplicates(subset=["mpd_key"], keep="last")

    # Load verified FFW ground truth & polygons (NO observed rainfall used as model input)
    geom_map: Dict[str, Any] = {}
    truth_rows = []
    for yr in (2024, 2025, 2026):
        fp = BENCH_DIR / f"mpd_benchmark_full_{yr}.geojson"
        if not fp.exists():
            continue
        gj = json.loads(fp.read_text(encoding="utf-8"))
        for f in gj.get("features", []):
            p = f.get("properties") or {}
            mnum = str(p.get("mpd_num") or "").zfill(4)
            key = f"{yr}_{mnum}"
            tier = str(p.get("ffw_max_tier") or "NONE").upper()
            geom_map[key] = shape(f["geometry"])
            truth_rows.append({
                "mpd_key": key,
                "y_any": 1 if int(p.get("ffw_issued_count") or 0) > 0 else 0,
                "y_con": 1 if tier in ("CONSIDERABLE", "EMERGENCY") else 0,
                "y_ffe": 1 if tier == "EMERGENCY" else 0,
            })
    df = df_wn.merge(pd.DataFrame(truth_rows), on="mpd_key", how="inner")
    print(f"\n=== Leak-Free WeatherNext 3 Forecast Calibration (N={len(df)} verified MPDs) ===")
    if len(df) < 60:
        print("  Need >= 60 merged MPDs to train/validate calibrator.")
        return

    s2_cache_csv = BENCH_DIR / "wn3_s2_scored_2024_2026.csv"
    cached_s2 = None
    if s2_cache_csv.exists():
        try:
            tmp_c = pd.read_csv(s2_cache_csv).drop_duplicates(subset=["mpd_key"], keep="last")
            if set(df["mpd_key"]).issubset(set(tmp_c["mpd_key"])):
                cached_s2 = tmp_c[["mpd_key", "s2_wn3_any", "s2_wn3_con", "s2_wn3_ffe"]]
        except Exception:
            cached_s2 = None

    if cached_s2 is not None:
        df = df.merge(cached_s2, on="mpd_key", how="inner")
        print(f"  Loaded cached raw Stage 2 v3.0 (WN3 forecast-only) scores for {len(df)} MPDs (<0.1s)")
    else:
        import metwatch_web as mw

        t_sc = time.perf_counter()
        s2_any, s2_con, s2_ffe = [], [], []
        for row in df.itertuples(index=False):
            poly = geom_map[row.mpd_key]
            ufvs = mw.get_ufvs_calibration_context(poly)
            wn3_dict = {
                "status": "ACTIVE",
                "init_utc": str(row.init_utc),
                "max_1hr_p90_in": float(row.wn3_max_1hr_p90_in),
                "max_3hr_mean_in": float(row.wn3_max_3hr_mean_in),
                "max_3hr_p75_in": float(row.wn3_max_3hr_p75_in),
                "max_3hr_p90_in": float(row.wn3_max_3hr_p90_in),
                "max_6hr_mean_in": float(row.wn3_max_6hr_mean_in),
                "max_6hr_p75_in": float(row.wn3_max_6hr_p75_in),
                "max_6hr_p90_in": float(row.wn3_max_6hr_p90_in),
                "areal_6hr_mean_in": float(row.wn3_areal_6hr_mean_in),
                "area_ge_1in_pct": float(row.wn3_area_ge1_pct),
                "area_ge_2in_pct": float(row.wn3_area_ge2_pct),
                "active_precip_hrs": 5 if float(row.wn3_max_6hr_p90_in) >= 0.5 else (2 if float(row.wn3_max_6hr_p90_in) >= 0.15 else 0),
            }
            res = getattr(mw, "_score_stage2_prod_ml_raw", mw.score_stage2_prod_ml)(
                poly, ufvs, wn3=wn3_dict,
                compute_shap=False,
                valid_utc=_parse_utc(str(row.issue_utc)),
            )
            s2_any.append(float(res["any_ffw"]["prob_pct"]) / 100.0)
            s2_con.append(float(res["con_ffe"]["prob_pct"]) / 100.0)
            s2_ffe.append(float(res["ffe"]["prob_pct"]) / 100.0)

        print(f"  Scored {len(df)} MPDs through Stage 2 v3.0 (WN3 forecast-only) in {time.perf_counter() - t_sc:.1f}s")
        df["s2_wn3_any"] = np.asarray(s2_any)
        df["s2_wn3_con"] = np.asarray(s2_con)
        df["s2_wn3_ffe"] = np.asarray(s2_ffe)
        df[["mpd_key", "s2_wn3_any", "s2_wn3_con", "s2_wn3_ffe"]].to_csv(s2_cache_csv, index=False)
    df["s2_any_logit"] = _logit(df["s2_wn3_any"].to_numpy())
    df["s2_con_logit"] = _logit(df["s2_wn3_con"].to_numpy())
    df["s2_ffe_logit"] = _logit(df["s2_wn3_ffe"].to_numpy())
    df["wn3_ratio_p90_mean"] = (df["wn3_max_3hr_p90_in"] + 0.10) / (df["wn3_max_3hr_mean_in"] + 0.10)

    feat_cols = [
        "s2_any_logit", "s2_con_logit", "s2_ffe_logit",
        "wn3_max_1hr_p90_in", "wn3_max_3hr_mean_in", "wn3_max_3hr_p90_in", "wn3_max_6hr_p90_in",
        "wn3_spread_3h_in", "wn3_spread_6h_in", "wn3_ratio_p90_mean",
        "wn3_area_ge1_pct", "wn3_area_ge2_pct", "wn3_liquid_frac_pct", "lag_h",
    ]
    X = df[feat_cols].fillna(0.0).astype(float)
    years_arr = df["year"].astype(int).to_numpy()
    uniq_yrs = sorted(np.unique(years_arr))
    if len(uniq_yrs) >= 2:
        cv_mode = f"LOYO ({uniq_yrs})"
        fold_masks = [years_arr == yv for yv in uniq_yrs]
    else:
        dates = df["issue_utc"].str.slice(0, 10).to_numpy()
        uniq_d = sorted(np.unique(dates))
        cv_mode = f"5-fold chronological date split ({uniq_yrs})"
        fold_masks = [np.isin(dates, fd) for fd in np.array_split(uniq_d, min(5, max(2, len(uniq_d))))]
    print(f"  CV Strategy: {cv_mode}")

    metrics = {}
    models = {}
    for tgt, base_col in [("y_any", "s2_wn3_any"), ("y_con", "s2_wn3_con"), ("y_ffe", "s2_wn3_ffe")]:
        y = df[tgt].to_numpy()
        pos_rate = float(np.mean(y))
        if int(np.sum(y)) < 6 or int(np.sum(1 - y)) < 6:
            print(f"  {tgt:<6s}: skipped (pos={int(np.sum(y))}/{len(y)} too sparse for CV)")
            continue
        oof = np.full(len(df), np.nan)
        for va in fold_masks:
            tr = ~va
            if len(np.unique(y[tr])) < 2:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(alpha=4.0, max_iter=2000)).fit(X.loc[tr], y[tr])
            oof[va] = m.predict_proba(X.loc[va])[:, 1]
        vm = ~np.isnan(oof)
        p_raw = np.clip(df.loc[vm, base_col].to_numpy(), 1e-4, 1.0 - 1e-4)
        b_raw, b_cal = brier_score_loss(y[vm], p_raw), brier_score_loss(y[vm], oof[vm])
        a_raw, a_cal = roc_auc_score(y[vm], p_raw), roc_auc_score(y[vm], oof[vm])
        print(f"  {tgt:<6s} (base rate {100*pos_rate:4.1f}%): Raw S2(WN3) Brier={b_raw:.4f} (AUC {a_raw:.4f}) -> Calibrated Brier={b_cal:.4f} (AUC {a_cal:.4f})")
        metrics[tgt] = {"brier_raw": round(float(b_raw), 4), "brier_cal": round(float(b_cal), 4), "auc_raw": round(float(a_raw), 4), "auc_cal": round(float(a_cal), 4)}
        models[tgt] = make_pipeline(StandardScaler(), LogisticRegression(alpha=4.0, max_iter=2000)).fit(X, y)

    if "y_any" in models and metrics["y_any"]["brier_cal"] < metrics["y_any"]["brier_raw"]:
        bundle = {
            "schema_version": "stage2_wn3_calibrator_v1",
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_cases": int(len(df)),
            "feature_cols": feat_cols,
            "models": models,
            "cv_metrics": metrics,
            "production_ready": bool(len(df) >= 200),
        }
        CAL_OUT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, CAL_OUT)
        print(f"  [SAVED] {CAL_OUT} (N={len(df)}, production_ready={bundle['production_ready']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2026, 2025, 2024])
    ap.add_argument("--min-lag-h", type=int, default=6)
    ap.add_argument("--max-inits", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    if not args.train:
        run_backfill(args.years, min_lag_h=args.min_lag_h, max_inits=args.max_inits, workers=args.workers)
    if args.train:
        train_wn3_forecast_calibrator()
