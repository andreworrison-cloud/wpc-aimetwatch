"""
train_stage2_flash_hrrr.py ? Clean-Target, Staged-Ablation & Regime-Stratified Stage 2 v3 Trainer

Key design features:
  1. Trains on clean downstream warning targets (ffw_verified_new_ext / ffw_verified_new_only)
     alongside IBW Con+FFE (2021-2026) and FFE, avoiding preexisting-warning credit bias.
  2. Enforces 0.1-deg grid parity across NLCD urban (tle_nlcd_urban_0p1_v1.npy), MRMS FLASH,
     and HRRR f00 using met_hydro_features._polygon_0p1_mask.
  3. Fold-pure feature normalization & causal OOF calibration: domain medians (dom_stats),
     meta-calibrators, and prior-shift anchors are fit strictly on training/prior folds (< yr)
     when scoring 2025-2026 holdout years.
  4. Preserves NaNs on MRMS FLASH, HRRR f00, and NLCD predictors for native LightGBM routing.
  5. Evaluates 5 staged feature blocks (S0 v2.1 Base -> S1 +NLCD_0p1 -> S2 +FLASH -> S3 +HRRR ->
     S4 De-Biased Pure-Physics Hydro Stream) across physical regimes.
  6. Candidate bundles save to models/stage2_v3_flash_hrrr_*.joblib (leaves stage2_prod_* intact).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, shape
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import met_hydro_features as mhf
import tle_qpf_engine as tqe
from ml_eval_utils import expected_calibration_error
from train_stage1_ml import (
    BENCH_DIR,
    MODEL_DIR,
    best_csi_thresh,
    build_features as build_stage1_features,
)
from train_stage2_ml import load_merged_stage2_df
from train_stage2_opt import (
    SEEDS,
    _fit_seed_ensemble,
    _logit,
    _predict_raw_ensemble,
    _sigmoid,
    build_stage2_v2_features,
    fit_domain_ref_stats,
    predict_v2_bundle,
    solve_prior_shift,
)

NLCD_PARITY_CSV = BENCH_DIR / "stage2_nlcd_0p1_parity_2020_2026.csv"
FLASH_HRRR_CSV = BENCH_DIR / "stage2_flash_hrrr_2020_2026.csv"

NLCD_RAW_COLS = [
    "urban_0p1_mean_pct",
    "urban_0p1_p90_pct",
    "urban_0p1_max_pct",
    "urban_0p1_frac_ge15_pct",
    "urban_0p1_frac_ge30_pct",
]

NLCD_DERIVED_COLS = [
    "p1_x_urban_0p1_max",
    "p3_x_urban_0p1_p90",
]

FLASH_RAW_COLS = [
    "flash_valid_frac",
    "flash_crest_max",
    "flash_crest_p90",
    "flash_crest_frac_ge2",
    "flash_soil_mean",
    "flash_soil_p90",
    "flash_soil_max",
    "flash_ffgmax_max",
    "flash_ffgmax_p90",
    "flash_ffgmax_frac_ge50",
    "flash_ffgmax_frac_ge100",
    "flash_arimax_max",
    "flash_arimax_p90",
]

FLASH_DERIVED_COLS = [
    "log_flash_crest_max",
    "log_flash_arimax_max",
    "p3_x_flash_soil",
    "p1_x_flash_ffgmax",
]

HRRR_RAW_COLS = [
    "hrrr_pwat_mm_mean", "hrrr_pwat_mm_p90", "hrrr_pwat_mm_max",
    "hrrr_pwat_anom_mm_mean", "hrrr_pwat_anom_mm_p90", "hrrr_pwat_anom_mm_max",
    "hrrr_pwat_pct_mean", "hrrr_pwat_pct_p90", "hrrr_pwat_pct_max",
    "hrrr_mucape_mean", "hrrr_mucape_p90", "hrrr_mucape_max",
    "hrrr_mucin_mean", "hrrr_mucin_p10",
    "hrrr_wcd_m_mean", "hrrr_wcd_m_p90",
    "hrrr_mfc850_mean", "hrrr_mfc850_p90", "hrrr_mfc850_max",
    "hrrr_sfc_mfc_mean", "hrrr_sfc_mfc_p90", "hrrr_sfc_mfc_max",
    "hrrr_sfc_conv_p90", "hrrr_sfc_conv_max",
    "hrrr_omega700_mean", "hrrr_omega700_p10", "hrrr_omega700_min",
    "hrrr_llj850_kt_mean", "hrrr_llj850_kt_p90", "hrrr_llj850_kt_max",
    "hrrr_mean_wind_kt_mean", "hrrr_mean_wind_kt_p10",
    "hrrr_corfidi_kt_mean", "hrrr_corfidi_kt_p10", "hrrr_corfidi_kt_min",
    "hrrr_pwat_x_cape_mean", "hrrr_pwat_x_cape_p90", "hrrr_pwat_x_cape_max",
    "hrrr_forcing_idx_mean", "hrrr_forcing_idx_p90", "hrrr_forcing_idx_max",
    "hrrr_pwat_cape_force_mean", "hrrr_pwat_cape_force_p90", "hrrr_pwat_cape_force_max",
]

HRRR_DERIVED_COLS = [
    "log_hrrr_mucape_max",
    "p1_x_pwat_pct",
    "slow_mover_p3_index",
    "warm_rain_eff_index",
]

HYDRO_DEBIASED_DROP_COLS = {
    "centroid_lat",
    "centroid_lon",
    "ffw_preexisting_count",
    "ffw_prior_3h_count",
    "has_preexisting_ffw",
    "has_prior_3h_ffw",
}


def extract_polygon_nlcd_0p1_features(poly: Polygon, urban_0p1: Optional[np.ndarray]) -> Dict[str, float]:
    """Extracts 0.1-deg NLCD imperviousness stats identically for historical MPDs and live TLE polygons."""
    if urban_0p1 is None:
        return {c: np.nan for c in NLCD_RAW_COLS}
    mask = mhf._polygon_0p1_mask(poly)
    vals = urban_0p1[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {c: np.nan for c in NLCD_RAW_COLS}
    return {
        "urban_0p1_mean_pct": round(float(np.mean(vals)), 2),
        "urban_0p1_p90_pct": round(float(np.percentile(vals, 90)), 2),
        "urban_0p1_max_pct": round(float(np.max(vals)), 2),
        "urban_0p1_frac_ge15_pct": round(float(100.0 * np.mean(vals >= 15.0)), 2),
        "urban_0p1_frac_ge30_pct": round(float(100.0 * np.mean(vals >= 30.0)), 2),
    }


def ensure_nlcd_0p1_parity_csv(years: Tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026)) -> Path:
    """Builds benchmark_results/stage2_nlcd_0p1_parity_2020_2026.csv once from cached tle_nlcd_urban_0p1_v1.npy."""
    if NLCD_PARITY_CSV.exists() and NLCD_PARITY_CSV.stat().st_size > 100_000:
        return NLCD_PARITY_CSV
    urban_grid = tqe.load_or_fetch_nlcd_urban_0p1()
    if urban_grid is None:
        raise RuntimeError("tle_nlcd_urban_0p1_v1.npy could not be loaded.")
    rows: List[Dict[str, Any]] = []
    for yr in years:
        gp = BENCH_DIR / f"mpd_benchmark_full_{yr}.geojson"
        if not gp.exists():
            continue
        gj = json.loads(gp.read_text(encoding="utf-8"))
        for ft in gj.get("features") or []:
            props = ft.get("properties") or {}
            geom = ft.get("geometry")
            if not geom:
                continue
            try:
                poly = shape(geom)
                if not poly.is_valid:
                    poly = poly.buffer(0)
            except Exception:
                continue
            r: Dict[str, Any] = {
                "year": int(props.get("year", yr)),
                "mpd_num": int(str(props.get("mpd_num", "0")).strip()),
            }
            r.update(extract_polygon_nlcd_0p1_features(poly, urban_grid))
            rows.append(r)
    df_u = pd.DataFrame(rows).drop_duplicates(subset=["year", "mpd_num"], keep="last")
    df_u.to_csv(NLCD_PARITY_CSV, index=False)
    print(f"[OK] Built 0.1-deg parity NLCD table: {NLCD_PARITY_CSV} ({len(df_u)} rows)")
    return NLCD_PARITY_CSV


def _num_arr(df: pd.DataFrame, col: str, fill_missing: Optional[float] = None) -> np.ndarray:
    if col not in df.columns:
        base = np.full(len(df), np.nan, dtype=float)
    else:
        base = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    if fill_missing is not None:
        base = np.where(np.isfinite(base), base, float(fill_missing))
    return base


def _pos_log1p_nan_safe(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    ok = np.isfinite(arr)
    out[ok] = np.log1p(np.maximum(0.0, arr[ok]))
    return out


def _mul_nan_safe(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(len(a), np.nan, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    out[ok] = a[ok] * b[ok]
    return out


def _div_nan_safe(num: np.ndarray, den: np.ndarray, den_floor: float) -> np.ndarray:
    out = np.full(len(num), np.nan, dtype=float)
    ok = np.isfinite(num) & np.isfinite(den)
    out[ok] = num[ok] / np.maximum(den_floor, den[ok])
    return out


def load_stage2_v3_dataset(
    flash_hrrr_csv: Path = FLASH_HRRR_CSV,
    inner_backfill_only: bool = True,
    null_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Loads 2020-2026 MPD archive joined with v5 clean labels, 0.1-deg parity NLCD, and FLASH+HRRR."""
    df = load_merged_stage2_df().copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    df["mpd_num"] = pd.to_numeric(df["mpd_num"], errors="coerce").astype(int)
    df = df[df["year"] >= 2020].copy().reset_index(drop=True)

    need_v5 = {"ffw_verified_new_only", "ffw_verified_new_ext", "ffw_verified_any_action", "mpd_event_role"}
    if not need_v5.issubset(set(df.columns)):
        v5_parts = []
        for yr in sorted(df["year"].unique()):
            fp = BENCH_DIR / f"mpd_benchmark_full_{int(yr)}.csv"
            if fp.exists():
                sub = pd.read_csv(fp, usecols=lambda c: c in ({"year", "mpd_num"} | need_v5))
                sub["year"] = pd.to_numeric(sub["year"], errors="coerce").astype(int)
                sub["mpd_num"] = pd.to_numeric(sub["mpd_num"], errors="coerce").astype(int)
                v5_parts.append(sub.drop_duplicates(subset=["year", "mpd_num"], keep="last"))
        if v5_parts:
            v5_df = pd.concat(v5_parts, ignore_index=True)
            miss_cols = [c for c in v5_df.columns if c not in ("year", "mpd_num") and c not in df.columns]
            if miss_cols:
                df = df.merge(v5_df[["year", "mpd_num"] + miss_cols], on=["year", "mpd_num"], how="left")

    nlcd_p = ensure_nlcd_0p1_parity_csv()
    nlcd = pd.read_csv(nlcd_p)
    nlcd["year"] = pd.to_numeric(nlcd["year"], errors="coerce").astype(int)
    nlcd["mpd_num"] = pd.to_numeric(nlcd["mpd_num"], errors="coerce").astype(int)
    df = df.merge(nlcd.drop_duplicates(subset=["year", "mpd_num"], keep="last"), on=["year", "mpd_num"], how="left")

    if not flash_hrrr_csv.exists() or flash_hrrr_csv.stat().st_size == 0:
        raise FileNotFoundError(f"Backfill CSV not found or empty: {flash_hrrr_csv}")
    fh = pd.read_csv(flash_hrrr_csv)
    fh["year"] = pd.to_numeric(fh["year"], errors="coerce").astype(int)
    fh["mpd_num"] = pd.to_numeric(fh["mpd_num"], errors="coerce").astype(int)
    fh = fh.drop_duplicates(subset=["year", "mpd_num"], keep="last")
    if "issue_utc" in fh.columns:
        fh = fh.drop(columns=["issue_utc"])

    for _sp in sorted(Path(flash_hrrr_csv).parent.glob(f"{Path(flash_hrrr_csv).name}.*spill")):
        if _sp.exists() and _sp.stat().st_size > 0:
            fh = pd.concat([fh, pd.read_csv(_sp)], ignore_index=True)
    fh = fh.drop_duplicates(subset=["year", "mpd_num"], keep="last").reset_index(drop=True)
    how_mode = "inner" if inner_backfill_only else "left"
    df = df.merge(fh, on=["year", "mpd_num"], how=how_mode)
    df["is_non_mpd_null"] = 0
    if null_csv is not None and Path(null_csv).exists() and Path(null_csv).stat().st_size > 0:
        dn = pd.read_csv(null_csv)
        if len(dn) > 0:
            dn["year"] = pd.to_numeric(dn["year"], errors="coerce").astype(int)
            dn = dn[dn["year"].isin(df["year"].unique())].copy()
            dn["is_non_mpd_null"] = 1
            if "flash_ok" not in dn.columns:
                dn["flash_ok"] = pd.to_numeric(dn.get("flash_crest_max"), errors="coerce").notna().astype(int)
            if "hrrr_ok" not in dn.columns:
                dn["hrrr_ok"] = pd.to_numeric(dn.get("hrrr_pwat_mm_max"), errors="coerce").notna().astype(int)
            df = pd.concat([df, dn], ignore_index=True, sort=False)
    return df.sort_values(["year", "issue_utc", "mpd_num"]).reset_index(drop=True)


def build_stage2_v3_features(
    df: pd.DataFrame,
    dom_stats: Dict[str, Dict[str, float]],
    xfer_logits: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Train/serve-matched feature builder for Stage 2 v3 (works on full archive or 1-row live DataFrame).
    Preserves NaNs on NLCD/FLASH/HRRR columns for native LightGBM missingness routing.
    """
    df_clean = df.reset_index(drop=True)
    d, _ = build_stage2_v2_features(df_clean, dom_stats, xfer_logits=xfer_logits)
    d = d.copy()

    p1 = _num_arr(df_clean, "pardig_peak_1hr_in", fill_missing=0.0)
    p3 = _num_arr(df_clean, "pardig_peak_3hr_in", fill_missing=0.0)

    for c in NLCD_RAW_COLS:
        d[c] = _num_arr(df_clean, c)
    d["p1_x_urban_0p1_max"] = _mul_nan_safe(p1, d["urban_0p1_max_pct"].to_numpy(dtype=float) / 100.0)
    d["p3_x_urban_0p1_p90"] = _mul_nan_safe(p3, d["urban_0p1_p90_pct"].to_numpy(dtype=float) / 100.0)

    for c in FLASH_RAW_COLS:
        d[c] = _num_arr(df_clean, c)
    d["log_flash_crest_max"] = _pos_log1p_nan_safe(d["flash_crest_max"].to_numpy(dtype=float))
    d["log_flash_arimax_max"] = _pos_log1p_nan_safe(d["flash_arimax_max"].to_numpy(dtype=float))
    d["p3_x_flash_soil"] = _mul_nan_safe(p3, d["flash_soil_p90"].to_numpy(dtype=float) / 100.0)
    d["p1_x_flash_ffgmax"] = _mul_nan_safe(p1, d["flash_ffgmax_max"].to_numpy(dtype=float) / 100.0)

    for c in HRRR_RAW_COLS:
        d[c] = _num_arr(df_clean, c)
    d["log_hrrr_mucape_max"] = _pos_log1p_nan_safe(d["hrrr_mucape_max"].to_numpy(dtype=float))
    d["p1_x_pwat_pct"] = _mul_nan_safe(p1, d["hrrr_pwat_pct_max"].to_numpy(dtype=float) / 100.0)
    d["slow_mover_p3_index"] = _div_nan_safe(p3, d["hrrr_corfidi_kt_p10"].to_numpy(dtype=float), den_floor=5.0)
    d["warm_rain_eff_index"] = _mul_nan_safe(
        d["hrrr_wcd_m_p90"].to_numpy(dtype=float) / 1000.0,
        d["hrrr_pwat_pct_p90"].to_numpy(dtype=float) / 100.0,
    )

    return d, list(d.columns)


def get_ablation_col_sets(base_v2_cols: List[str], all_v3_cols: List[str]) -> Dict[str, List[str]]:
    nlcd_add = [c for c in (NLCD_RAW_COLS + NLCD_DERIVED_COLS) if c in all_v3_cols]
    flash_add = [c for c in (FLASH_RAW_COLS + FLASH_DERIVED_COLS) if c in all_v3_cols]
    hrrr_add = [c for c in (HRRR_RAW_COLS + HRRR_DERIVED_COLS) if c in all_v3_cols]

    s0 = list(base_v2_cols)
    s1 = s0 + nlcd_add
    s2 = s1 + flash_add
    s3 = s2 + hrrr_add
    s4 = [c for c in s3 if c not in HYDRO_DEBIASED_DROP_COLS]
    return {
        "S0_v21_Base": s0,
        "S1_NLCD_0p1_Urban": s1,
        "S2_MRMS_FLASH": s2,
        "S3_FLASH_HRRR_Full": s3,
        "S4_DeBiased_PhysStream": s4,
    }


def classify_physical_regimes(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    umean = _num_arr(df, "urban_0p1_mean_pct", fill_missing=0.0)
    uf15 = _num_arr(df, "urban_0p1_frac_ge15_pct", fill_missing=0.0)
    rel = _num_arr(df, "elev_relief_m", fill_missing=0.0)
    emean = _num_arr(df, "elev_mean_m", fill_missing=0.0)
    pre_ffw = _num_arr(df, "ffw_preexisting_count", fill_missing=0.0)
    role = df["mpd_event_role"].fillna("").astype(str).to_numpy() if "mpd_event_role" in df.columns else np.full(len(df), "")
    season = df["season"].fillna("").astype(str).to_numpy() if "season" in df.columns else np.full(len(df), "")

    is_urb = (uf15 >= 10.0) | (umean >= 5.0)
    lo_urb = is_urb & (rel < 200.0)
    hi_urb = is_urb & (rel >= 200.0)
    h_ter = (~is_urb) & ((rel >= 500.0) | (emean >= 1250.0))
    f_rur = ~(lo_urb | hi_urb | h_ter)

    out = {
        "ALL_EVAL": np.ones(len(df), dtype=bool),
        "PRE_ONSET_0FFW": pre_ffw == 0,
        "PROACTIVE_INIT": role == "PROACTIVE_INITIAL",
        "LOW_RELIEF_URBAN": lo_urb,
        "HI_RELIEF_URBAN": hi_urb,
        "HIGH_TERRAIN": h_ter,
        "FLAT_RURAL": f_rur,
        "WARM_SEASON": season == "WARM",
        "COOL_SEASON": season == "COOL",
    }
    is_null = _num_arr(df, "is_non_mpd_null", fill_missing=0.0) > 0.5
    if np.any(is_null):
        out["MPD_ONLY"] = ~is_null
        out["NON_MPD_NULLS"] = is_null
    return out


def make_temporal_folds(df: pd.DataFrame) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], str]:
    yrs = df["year"].astype(int).to_numpy()
    uniq_yrs = sorted(np.unique(yrs).tolist())
    if len(uniq_yrs) >= 3:
        folds: List[Tuple[np.ndarray, np.ndarray, int]] = []
        early_cap = uniq_yrs[min(2, len(uniq_yrs) - 1)]
        for i, yr in enumerate(uniq_yrs):
            va_m = yrs == yr
            tr_m = ((yrs != yr) & (yrs <= early_cap)) if i < 2 else (yrs < yr)
            if int(tr_m.sum()) >= 50 and int(va_m.sum()) >= 10:
                folds.append((tr_m, va_m, int(yr)))
        return folds, "TEMPORAL_EXPANDING_OOF"

    ts = pd.to_datetime(df["issue_utc"], utc=True, errors="coerce")
    ord_idx = np.argsort(ts.to_numpy())
    blocks = np.array_split(ord_idx, 5)
    folds = []
    for k, va_idx in enumerate(blocks):
        va_m = np.zeros(len(df), dtype=bool)
        va_m[va_idx] = True
        folds.append((~va_m, va_m, int(k + 1)))
    return folds, "CHRONO_5BLOCK_SMOKE"


def run_fold_pure_oof(
    df: pd.DataFrame,
    y: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray, int]],
    fold_mode: str,
    hydro_col_subset: List[str],
    core_cfg: Dict[str, Any],
    hydro_cfg: Dict[str, Any],
    seeds_oof: List[int],
    xfer_logits_oof: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    n = len(df)
    raw_c = np.full(n, np.nan, dtype=float)
    raw_h = np.full(n, np.nan, dtype=float)
    X_core_all, _ = build_stage1_features(df)

    for tr_m, va_m, _tag in folds:
        if len(np.unique(y[tr_m])) < 2:
            continue
        dom_f = fit_domain_ref_stats(df.loc[tr_m])
        xf_tr = {k: v[tr_m] for k, v in xfer_logits_oof.items()} if xfer_logits_oof else None
        xf_va = {k: v[va_m] for k, v in xfer_logits_oof.items()} if xfer_logits_oof else None

        Xh_tr, _ = build_stage2_v3_features(df.loc[tr_m], dom_f, xfer_logits=xf_tr)
        Xh_va, _ = build_stage2_v3_features(df.loc[va_m], dom_f, xfer_logits=xf_va)

        mc = _fit_seed_ensemble(X_core_all.loc[tr_m].reset_index(drop=True), y[tr_m], core_cfg, seeds=seeds_oof)
        mh = _fit_seed_ensemble(Xh_tr[hydro_col_subset].reset_index(drop=True), y[tr_m], hydro_cfg, seeds=seeds_oof)

        raw_c[va_m] = _predict_raw_ensemble(mc, X_core_all.loc[va_m].reset_index(drop=True))
        raw_h[va_m] = _predict_raw_ensemble(mh, Xh_va[hydro_col_subset].reset_index(drop=True))

    cal_stack = np.full(n, np.nan, dtype=float)
    cal_phys = np.full(n, np.nan, dtype=float)
    yrs = df["year"].astype(int).to_numpy()

    for tr_m, va_m, tag in folds:
        if fold_mode == "TEMPORAL_EXPANDING_OOF" and tag >= 2023:
            cal_m = (yrs < tag) & np.isfinite(raw_c) & np.isfinite(raw_h)
            anc_m = (yrs == (tag - 1)) & cal_m
        else:
            cal_m = tr_m & np.isfinite(raw_c) & np.isfinite(raw_h)
            anc_m = cal_m

        if int(cal_m.sum()) < 40 or len(np.unique(y[cal_m])) < 2:
            cal_stack[va_m] = 0.5 * (raw_c[va_m] + raw_h[va_m])
            cal_phys[va_m] = raw_h[va_m]
            continue

        meta_lr = LogisticRegression()
        meta_lr.fit(np.column_stack([_logit(raw_c[cal_m]), _logit(raw_h[cal_m])]), y[cal_m])

        phys_lr = LogisticRegression()
        phys_lr.fit(_logit(raw_h[cal_m]).reshape(-1, 1), y[cal_m])

        if int(anc_m.sum()) >= 30:
            p_anc_s = meta_lr.predict_proba(np.column_stack([_logit(raw_c[anc_m]), _logit(raw_h[anc_m])]))[:, 1]
            d_s = solve_prior_shift(_logit(p_anc_s), float(y[anc_m].mean()))
            p_anc_h = phys_lr.predict_proba(_logit(raw_h[anc_m]).reshape(-1, 1))[:, 1]
            d_h = solve_prior_shift(_logit(p_anc_h), float(y[anc_m].mean()))
        else:
            d_s, d_h = 0.0, 0.0

        p_va_s = meta_lr.predict_proba(np.column_stack([_logit(raw_c[va_m]), _logit(raw_h[va_m])]))[:, 1]
        cal_stack[va_m] = np.clip(_sigmoid(_logit(p_va_s) + d_s), 1e-6, 1.0 - 1e-6)

        p_va_h = phys_lr.predict_proba(_logit(raw_h[va_m]).reshape(-1, 1))[:, 1]
        cal_phys[va_m] = np.clip(_sigmoid(_logit(p_va_h) + d_h), 1e-6, 1.0 - 1e-6)

    return {"raw_core": raw_c, "raw_hydro": raw_h, "cal_stack": cal_stack, "cal_phys": cal_phys}


def _slice_metrics(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    m = mask & np.isfinite(p)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "pos": 0, "auc": None, "pr_auc": None, "brier": None, "ece": None}
    ys = y[m]
    ps = np.clip(p[m], 1e-6, 1.0 - 1e-6)
    has_two = len(np.unique(ys)) == 2
    return {
        "n": n,
        "pos": int(ys.sum()),
        "obs_pct": round(100.0 * float(ys.mean()), 1),
        "pred_pct": round(100.0 * float(ps.mean()), 1),
        "auc": round(float(roc_auc_score(ys, ps)), 4) if has_two else None,
        "pr_auc": round(float(average_precision_score(ys, ps)), 4) if has_two else None,
        "brier": round(float(brier_score_loss(ys, ps)), 4),
        "ece": expected_calibration_error(ys, ps, n_bins=10),
    }


def predict_v3_bundle(
    bundle: Dict[str, Any],
    X_core: pd.DataFrame,
    X_hydro: pd.DataFrame,
    pure_phys_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if pure_phys_only and "phys_only_calibrator" in bundle:
        raw_h = _predict_raw_ensemble(bundle["hydro_estimators"], X_hydro[bundle["hydro_cols"]])
        p_h = bundle["phys_only_calibrator"].predict_proba(_logit(raw_h).reshape(-1, 1))[:, 1]
        z_h = _logit(p_h) + float(bundle.get("phys_prior_shift_delta", 0.0))
        cal_h = np.clip(_sigmoid(z_h), 1e-6, 1.0 - 1e-6)
        return cal_h, _logit(cal_h)
    return predict_v2_bundle(bundle, X_core, X_hydro)


def fit_and_save_v3_bundle(
    task_name: str,
    df: pd.DataFrame,
    y: np.ndarray,
    oof_res: Dict[str, np.ndarray],
    hydro_cols: List[str],
    core_cfg: Dict[str, Any],
    hydro_cfg: Dict[str, Any],
    thresh_grid: np.ndarray,
    out_path: Path,
    xfer_logits_full: Optional[Dict[str, np.ndarray]] = None,
    anchor_years: Tuple[int, ...] = (2025, 2026),
) -> Dict[str, Any]:
    yrs = df["year"].astype(int).to_numpy()
    dom_stats = fit_domain_ref_stats(df)
    X_core, core_cols = build_stage1_features(df)
    X_hydro_full, _ = build_stage2_v3_features(df, dom_stats, xfer_logits=xfer_logits_full)
    X_hydro = X_hydro_full[hydro_cols]

    raw_c = oof_res["raw_core"]
    raw_h = oof_res["raw_hydro"]
    vm = np.isfinite(raw_c) & np.isfinite(raw_h)

    meta_cal = LogisticRegression()
    meta_cal.fit(np.column_stack([_logit(raw_c[vm]), _logit(raw_h[vm])]), y[vm])
    meta_p = np.full(len(y), np.nan, dtype=float)
    meta_p[vm] = meta_cal.predict_proba(np.column_stack([_logit(raw_c[vm]), _logit(raw_h[vm])]))[:, 1]

    phys_cal = LogisticRegression()
    phys_cal.fit(_logit(raw_h[vm]).reshape(-1, 1), y[vm])
    phys_p = np.full(len(y), np.nan, dtype=float)
    phys_p[vm] = phys_cal.predict_proba(_logit(raw_h[vm]).reshape(-1, 1))[:, 1]

    m_anc = vm & np.isin(yrs, anchor_years)
    if int(m_anc.sum()) < 30:
        m_anc = vm
    delta = solve_prior_shift(_logit(meta_p[m_anc]), float(y[m_anc].mean()))
    phys_delta = solve_prior_shift(_logit(phys_p[m_anc]), float(y[m_anc].mean()))

    oof_cal = oof_res["cal_stack"]
    m_eval = np.isfinite(oof_cal) & np.isin(yrs, anchor_years)
    if int(m_eval.sum()) < 30:
        m_eval = np.isfinite(oof_cal)
    t_opt, anc_m = best_csi_thresh(oof_cal[m_eval], y[m_eval], thresh_grid)

    core_models = _fit_seed_ensemble(X_core, y, core_cfg, seeds=SEEDS)
    hydro_models = _fit_seed_ensemble(X_hydro, y, hydro_cfg, seeds=SEEDS)

    gains = np.mean([m.booster_.feature_importance(importance_type="gain") for m in hydro_models], axis=0)
    g_tot = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
    imp_pct = pd.Series(100.0 * gains / g_tot, index=hydro_cols).sort_values(ascending=False)
    top_gain = {k: round(float(v), 2) for k, v in imp_pct.head(15).items()}

    w_c, w_h = float(meta_cal.coef_[0, 0]), float(meta_cal.coef_[0, 1])
    w_sum = max(1e-6, abs(w_c) + abs(w_h))
    blend_share = {"core_pct": round(100.0 * w_c / w_sum, 1), "hydro_pct": round(100.0 * w_h / w_sum, 1)}

    bundle = {
        "task": task_name,
        "schema_version": "stage2_flash_hrrr_v3.0",
        "core_estimators": core_models,
        "hydro_estimators": hydro_models,
        "core_cols": list(core_cols),
        "hydro_cols": list(hydro_cols),
        "meta_calibrator": meta_cal,
        "prior_shift_delta": delta,
        "phys_only_calibrator": phys_cal,
        "phys_prior_shift_delta": phys_delta,
        "blend_share": blend_share,
        "dom_stats": dom_stats,
        "prob_thresh": t_opt,
        "core_params": core_cfg,
        "hydro_params": hydro_cfg,
        "train_years": [int(yrs.min()), int(yrs.max())],
        "train_n": int(len(y)),
        "train_pos": int(y.sum()),
        "anchor_years": list(anchor_years),
        "oof_2025_2026_summary": {
            "n": int(m_eval.sum()),
            "auc": round(float(roc_auc_score(y[m_eval], oof_cal[m_eval])), 4),
            "pr_auc": round(float(average_precision_score(y[m_eval], oof_cal[m_eval])), 4),
            "brier": round(float(brier_score_loss(y[m_eval], oof_cal[m_eval])), 4),
            "ece": expected_calibration_error(y[m_eval], oof_cal[m_eval]),
            "mean_pred_pct": round(100.0 * float(oof_cal[m_eval].mean()), 2),
            "obs_pct": round(100.0 * float(y[m_eval].mean()), 2),
            **anc_m,
        },
        "top_gain_pct": top_gain,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    reloaded = joblib.load(out_path)
    pa, _ = predict_v3_bundle(bundle, X_core.iloc[:25], X_hydro_full.iloc[:25])
    pb, _ = predict_v3_bundle(reloaded, X_core.iloc[:25], X_hydro_full.iloc[:25])
    assert float(np.max(np.abs(pa - pb))) < 1e-12, f"Reload parity check failed for {task_name}"
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 v3 Staged-Ablation & Regime-Stratified LightGBM Trainer")
    ap.add_argument("--backfill-csv", default=str(FLASH_HRRR_CSV))
    ap.add_argument("--null-csv", default="", help="Optional non-MPD heavy-rain null CSV from sample_non_mpd_nulls.py")
    ap.add_argument("--target", choices=("new_ext", "new_only", "legacy"), default="new_ext")
    ap.add_argument("--stage", default="S3_FLASH_HRRR_Full", help="Stage to export when --save-candidates is set")
    ap.add_argument("--smoke-check", action="store_true", help="Fast verification on currently available checkpoint rows")
    ap.add_argument("--save-candidates", action="store_true", help="Fit & export models/stage2_v3_flash_hrrr_*.joblib")
    args = ap.parse_args()

    t0 = time.perf_counter()
    null_p = Path(args.null_csv) if args.null_csv else None
    df = load_stage2_v3_dataset(Path(args.backfill_csv), inner_backfill_only=True, null_csv=null_p)
    yrs = df["year"].astype(int).to_numpy()
    uniq_yrs = sorted(np.unique(yrs).tolist())

    if not args.smoke_check and len(df) < 7500:
        raise RuntimeError(
            f"Backfill currently has {len(df)}/8583 rows ({uniq_yrs}). "
            f"Use --smoke-check while Tab 1 is still running, then run full ablation once 2020-2026 completes."
        )

    target_col = {
        "new_ext": "ffw_verified_new_ext",
        "new_only": "ffw_verified_new_only",
        "legacy": "ffw_verified",
    }[args.target]

    y_any = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
    y_con = df["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    y_ffe = (df["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()

    dom_probe = fit_domain_ref_stats(df)
    _, base_v2_cols = build_stage2_v2_features(df.iloc[:20].reset_index(drop=True), dom_probe)
    _, all_v3_cols = build_stage2_v3_features(df.iloc[:20].reset_index(drop=True), dom_probe)
    stage_sets = get_ablation_col_sets(base_v2_cols, all_v3_cols)

    folds, fold_mode = make_temporal_folds(df)
    eval_mask = (yrs >= 2025) if (fold_mode == "TEMPORAL_EXPANDING_OOF" and np.any(yrs >= 2025)) else np.ones(len(df), dtype=bool)
    regimes = classify_physical_regimes(df)

    print(
        f"=== Stage 2 v3 Clean-Target & Staged-Ablation Harness ===\n"
        f"  Rows={len(df)} | Years={uniq_yrs} | Mode={fold_mode} ({len(folds)} folds) | Primary Target={target_col} (pos={100*y_any.mean():.1f}%)\n"
        f"  FLASH ok={100*df['flash_ok'].mean():.1f}% | HRRR ok={100*df['hrrr_ok'].mean():.1f}% | Eval Window N={int(eval_mask.sum())}"
    )

    core_cfg_any = {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.2, "n_jobs": 4}
    hydro_cfg_any = {"n_estimators": 300, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 6, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 3.0, "reg_alpha": 0.5, "n_jobs": 4}
    oof_seeds = [42] if args.smoke_check else [42, 202, 404]

    print("\n--- 5-Stage Any-FFW Ablation (Evaluated on Strictly Out-of-Fold Holdout) ---")
    print(f"  {'Stage':<23s} | {'Cols':>4s} | {'All AUC':>7s} | {'All Brier':>9s} | {'0-FFW AUC':>9s} | {'LowRelUrbAUC':>14s} | {'HighTerr AUC':>14s} | {'PhysOnly 0FFW':>13s}")
    print("  " + "-" * 112)

    ablation_report: Dict[str, Any] = {"meta": {"rows": len(df), "years": uniq_yrs, "mode": fold_mode, "target": target_col}, "stages": {}}
    stage_oofs: Dict[str, Dict[str, np.ndarray]] = {}

    for sname, hcols in stage_sets.items():
        res = run_fold_pure_oof(df, y_any, folds, fold_mode, hcols, core_cfg_any, hydro_cfg_any, seeds_oof=oof_seeds)
        stage_oofs[sname] = res

        m_all = _slice_metrics(y_any, res["cal_stack"], eval_mask & regimes["ALL_EVAL"])
        m_pre = _slice_metrics(y_any, res["cal_stack"], eval_mask & regimes["PRE_ONSET_0FFW"])
        m_cu = _slice_metrics(y_any, res["cal_stack"], eval_mask & regimes["LOW_RELIEF_URBAN"])
        m_ht = _slice_metrics(y_any, res["cal_stack"], eval_mask & regimes["HIGH_TERRAIN"])
        m_ph0 = _slice_metrics(y_any, res["cal_phys"], eval_mask & regimes["PRE_ONSET_0FFW"])

        def _fmt(v: Optional[float]) -> str:
            return f"{v:.4f}" if v is not None else "  --  "

        print(
            f"  {sname:<23s} | {len(hcols):4d} | {_fmt(m_all['auc']):>7s} | {_fmt(m_all['brier']):>9s} | "
            f"{_fmt(m_pre['auc']):>9s} | {_fmt(m_cu['auc']):>8s} ({m_cu['n']:3d}) | "
            f"{_fmt(m_ht['auc']):>8s} ({m_ht['n']:3d}) | {_fmt(m_ph0['auc']):>13s}"
        )

        ablation_report["stages"][sname] = {
            "n_hydro_cols": len(hcols),
            "regimes_stack": {rk: _slice_metrics(y_any, res["cal_stack"], eval_mask & rmask) for rk, rmask in regimes.items()},
            "regimes_phys_only": {rk: _slice_metrics(y_any, res["cal_phys"], eval_mask & rmask) for rk, rmask in regimes.items()},
        }

    chosen_stage = args.stage if args.stage in stage_sets else "S4_DeBiased_PhysStream"
    print(f"\n--- Regime Scorecard for {chosen_stage} (Holdout N={int(eval_mask.sum())}) ---")
    for rk, rmask in regimes.items():
        ms = _slice_metrics(y_any, stage_oofs[chosen_stage]["cal_stack"], eval_mask & rmask)
        mp = _slice_metrics(y_any, stage_oofs[chosen_stage]["cal_phys"], eval_mask & rmask)
        print(
            f"  {rk:<16s}: N={ms['n']:4d} (obs={ms.get('obs_pct', 0):4.1f}%) | "
            f"Stack AUC={str(ms['auc']):<6s} Brier={str(ms['brier']):<6s} | "
            f"PhysOnly AUC={str(mp['auc']):<6s} Brier={str(mp['brier']):<6s}"
        )

    dom_full = fit_domain_ref_stats(df)
    Xh_full, _ = build_stage2_v3_features(df, dom_full)
    probe_m = _fit_seed_ensemble(Xh_full[stage_sets[chosen_stage]], y_any, hydro_cfg_any, seeds=[42])[0]
    g = probe_m.booster_.feature_importance(importance_type="gain")
    imp = pd.Series(100.0 * g / max(float(g.sum()), 1e-9), index=stage_sets[chosen_stage]).sort_values(ascending=False)
    print(f"\n  Top-12 Physical Gain Drivers ({chosen_stage}):")
    print("   ", {k: round(float(v), 2) for k, v in imp.head(12).items()})

    if args.save_candidates and not args.smoke_check:
        print(f"\n--- Exporting Coherent 3-Tier Candidate Suite ({chosen_stage}) to models/stage2_v3_flash_hrrr_*.joblib ---")
        core_cfg_ffe = {"n_estimators": 240, "learning_rate": 0.020, "num_leaves": 11, "max_depth": 4, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "reg_lambda": 5.0, "reg_alpha": 1.0, "n_jobs": 4}
        hydro_cfg_ffe = {"n_estimators": 280, "learning_rate": 0.020, "num_leaves": 15, "max_depth": 5, "min_child_samples": 45, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 6.0, "reg_alpha": 1.0, "n_jobs": 4}
        core_cfg_con = {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 3.0, "reg_alpha": 0.5, "n_jobs": 4}
        hydro_cfg_con = {"n_estimators": 280, "learning_rate": 0.020, "num_leaves": 19, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 4.0, "reg_alpha": 0.8, "n_jobs": 4}

        hcols_sel = stage_sets[chosen_stage]
        oof_any_sel = stage_oofs[chosen_stage]
        b_any = fit_and_save_v3_bundle(
            f"Stage2V3_AnyFFW_{args.target}", df, y_any, oof_any_sel, hcols_sel,
            core_cfg_any, hydro_cfg_any, np.linspace(0.25, 0.65, 41),
            MODEL_DIR / "stage2_v3_flash_hrrr_any_ffw.joblib",
        )

        oof_ffe = run_fold_pure_oof(df, y_ffe, folds, fold_mode, hcols_sel, core_cfg_ffe, hydro_cfg_ffe, seeds_oof=oof_seeds)
        b_ffe = fit_and_save_v3_bundle(
            "Stage2V3_FFE", df, y_ffe, oof_ffe, hcols_sel,
            core_cfg_ffe, hydro_cfg_ffe, np.linspace(0.06, 0.45, 40),
            MODEL_DIR / "stage2_v3_flash_hrrr_ffe.joblib",
        )

        m_ibw = yrs >= 2021
        df_ibw = df.loc[m_ibw].copy().reset_index(drop=True)
        y_con_ibw = y_con[m_ibw]
        l_any_oof = _logit(np.nan_to_num(oof_any_sel["cal_stack"][m_ibw], nan=float(y_any[m_ibw].mean())))
        l_ffe_oof = _logit(np.nan_to_num(oof_ffe["cal_stack"][m_ibw], nan=float(y_ffe[m_ibw].mean())))
        xf_oof = {"xfer_any_logit": l_any_oof, "xfer_ffe_logit": l_ffe_oof}

        folds_ibw, mode_ibw = make_temporal_folds(df_ibw)
        hcols_con = hcols_sel + ["xfer_any_logit", "xfer_ffe_logit"]
        oof_con = run_fold_pure_oof(
            df_ibw, y_con_ibw, folds_ibw, mode_ibw, hcols_con,
            core_cfg_con, hydro_cfg_con, seeds_oof=oof_seeds, xfer_logits_oof=xf_oof,
        )
        b_con = fit_and_save_v3_bundle(
            "Stage2V3_ConFFE_2021_2026", df_ibw, y_con_ibw, oof_con, hcols_con,
            core_cfg_con, hydro_cfg_con, np.linspace(0.20, 0.58, 39),
            MODEL_DIR / "stage2_v3_flash_hrrr_con_ffe.joblib",
            xfer_logits_full=xf_oof,
        )
        ablation_report["exported_candidates"] = {
            "any_ffw": b_any["oof_2025_2026_summary"],
            "con_ffe": b_con["oof_2025_2026_summary"],
            "ffe": b_ffe["oof_2025_2026_summary"],
        }
        print("[OK] Saved candidate bundles to models/stage2_v3_flash_hrrr_{any_ffw,con_ffe,ffe}.joblib")

    out_rep = BENCH_DIR / (
        "stage2_v3_flash_hrrr_smoke.json" if args.smoke_check else f"stage2_v3_flash_hrrr_ablation_{args.target}.json"
    )
    out_rep.write_text(json.dumps(ablation_report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Completed in {time.perf_counter()-t0:.1f}s -> {out_rep}")


if __name__ == "__main__":
    main()
