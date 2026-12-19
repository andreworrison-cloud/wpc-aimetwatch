"""
train_stage2_preonset.py ? Urban-Aware Pre-Onset Stage 2 Suite (v3, 2016-2026)

Balances CONUS spatial/topographic OOF skill with physical coastal-urban sensitivity:
  1. Drops reactive FFW/MPD persistence flags so proactive pre-onset issuances are not penalized.
  2. Retains centroid_lat/lon and urban-adjusted altitude/ruggedness (elev_mean_eff_m, elev_std_eff_m,
     eff_relief_m) in the Hydro stream while removing raw coordinate memorization in the Core stream.
  3. Applies targeted +1 LightGBM monotone constraints strictly to direct short-fuse rainfall and
     urban-runoff intensity terms.
  4. Benchmarks apples-to-apples against stage2_prod OOF on both N=1,489 Pre-Onset MPDs and all
     N=2,906 2025-2026 MPDs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from train_stage1_ml import (
    BENCH_DIR,
    MODEL_DIR,
    best_csi_thresh,
    build_features as build_stage1_features,
)
from train_stage2_ml import STAGE2_RAW_COLS, load_merged_stage2_df
from train_stage2_opt import (
    SEEDS,
    _fit_seed_ensemble,
    _logit,
    _sigmoid,
    _tune_stream_oof,
    build_stage2_v2_features,
    fit_domain_ref_stats,
    predict_v2_bundle,
    reliability_bins,
    solve_prior_shift,
)

ALERT_LEAK_COLS = [
    "ffw_preexisting_count",
    "ffw_prior_3h_count",
    "has_preexisting_ffw",
    "has_prior_3h_ffw",
    "prior_mpd_24h_count",
    "prior_mpd_72h_count",
    "has_prior_mpd_24h",
    "has_prior_mpd_72h",
]

CORE_COORD_DROP_COLS = [
    "centroid_lat",
    "centroid_lon",
]

RAW_ELEV_REPLACE_COLS = [
    "elev_mean_m",
    "elev_max_m",
    "elev_min_m",
    "elev_relief_m",
    "elev_std_m",
    "log_elev_relief",
    "p3_x_log_relief",
    "relief_rel_dom",
]

MONO_POSITIVE_COLS = {
    "pardig_peak_1hr_in",
    "pardig_peak_3hr_in",
    "pardig_total_max_in",
    "log_p1",
    "log_p3",
    "log_tmax",
    "p3_rel_dom",
    "p3_diff_dom",
    "tot_rel_dom",
    "log_urban_mean",
    "urban_p95_eff",
    "p3_x_urban",
    "p1_x_urban",
    "p3_x_urban_p95",
    "p3_x_log_eff_relief",
    "p1_x_log_eff_relief",
    "xfer_any_logit",
    "xfer_ffe_logit",
}

NLCD_CSV_PATH = BENCH_DIR / "stage2_nlcd_urban_2016_2026.csv"
REPLAY_OOF_PATH = BENCH_DIR / "stage2_replay_oof_2016_2026.json"


def _col_arr(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.zeros(len(df), dtype=float)
    return pd.to_numeric(df[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def load_merged_preonset_df() -> pd.DataFrame:
    df = load_merged_stage2_df().copy()
    if NLCD_CSV_PATH.exists():
        udf = pd.read_csv(NLCD_CSV_PATH)
        udf["mpd_num_key"] = udf["mpd_num"].astype(str).str.zfill(4)
        df["mpd_num_key"] = df["mpd_num"].astype(str).str.zfill(4)
        ucols = [
            "year", "mpd_num_key", "urban_mean_pct", "urban_p95_pct",
            "urban_max_pct", "urban_frac_ge20_pct", "urban_frac_ge40_pct",
        ]
        df = df.merge(udf[ucols].drop_duplicates(["year", "mpd_num_key"]), on=["year", "mpd_num_key"], how="left")
        df = df.drop(columns=["mpd_num_key"])
    for c in ("urban_mean_pct", "urban_p95_pct", "urban_max_pct", "urban_frac_ge20_pct", "urban_frac_ge40_pct"):
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


def _compute_urban_equiv_relief(u_mean: np.ndarray, u_p95: np.ndarray) -> np.ndarray:
    return np.clip(4.2 * u_mean + 1.5 * np.maximum(0.0, u_p95 - 28.0), 0.0, 320.0)


def _enrich_stream_features(
    df: pd.DataFrame,
    X: pd.DataFrame,
    dom_stats: Dict[str, Dict[str, float]],
    is_hydro: bool,
) -> pd.DataFrame:
    d = X.copy()
    u_mean = np.clip(_col_arr(df, "urban_mean_pct"), 0.0, 100.0)
    u_p95 = np.clip(_col_arr(df, "urban_p95_pct"), 0.0, 100.0)
    p3 = np.maximum(0.0, d["pardig_peak_3hr_in"].to_numpy(dtype=float)) if "pardig_peak_3hr_in" in d.columns else np.zeros(len(d))
    p1 = np.maximum(0.0, d["pardig_peak_1hr_in"].to_numpy(dtype=float)) if "pardig_peak_1hr_in" in d.columns else np.zeros(len(d))

    raw_relief = np.maximum(0.0, _col_arr(df, "elev_relief_m"))
    urb_equiv = _compute_urban_equiv_relief(u_mean, u_p95)
    eff_relief = np.maximum(raw_relief, urb_equiv)
    log_eff = np.log1p(eff_relief)

    d["log_urban_mean"] = np.log1p(u_mean)
    d["urban_p95_eff"] = np.maximum(0.0, u_p95 - 20.0) / 80.0
    d["p3_x_urban"] = p3 * np.log1p(u_mean)
    d["p1_x_urban"] = p1 * np.log1p(u_mean)
    d["p3_x_urban_p95"] = p3 * (u_p95 / 100.0)
    d["p3_x_log_eff_relief"] = p3 * log_eff
    d["p1_x_log_eff_relief"] = p1 * log_eff

    if is_hydro:
        raw_mean = np.maximum(0.0, _col_arr(df, "elev_mean_m"))
        raw_max = np.maximum(0.0, _col_arr(df, "elev_max_m"))
        raw_std = np.maximum(0.0, _col_arr(df, "elev_std_m"))

        dom_s = (
            df["ufvs_domain"].fillna("Other / OCONUS").astype(str)
            if "ufvs_domain" in df.columns
            else pd.Series("Other / OCONUS", index=df.index)
        )
        g = dom_stats["__global__"]
        rel_ref = dom_s.map(lambda k: dom_stats.get(k, g)["relief_med"]).to_numpy(dtype=float)

        d["elev_mean_eff_m"] = np.maximum(raw_mean, 0.35 * urb_equiv)
        d["elev_max_eff_m"] = np.maximum(raw_max, eff_relief)
        d["elev_std_eff_m"] = np.maximum(raw_std, 0.22 * eff_relief)
        d["eff_relief_m"] = eff_relief
        d["log_eff_relief"] = log_eff
        d["eff_relief_rel_dom"] = eff_relief / np.maximum(rel_ref, 20.0)

        drop_cols = [c for c in (ALERT_LEAK_COLS + RAW_ELEV_REPLACE_COLS) if c in d.columns]
    else:
        d["log_eff_relief"] = log_eff
        drop_cols = [c for c in (ALERT_LEAK_COLS + CORE_COORD_DROP_COLS + RAW_ELEV_REPLACE_COLS) if c in d.columns]

    if drop_cols:
        d = d.drop(columns=drop_cols)
    d = d.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return d


def build_preonset_features(
    df: pd.DataFrame,
    dom_stats: Dict[str, Dict[str, float]],
    xfer_logits: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_in = df.copy()
    for col in STAGE2_RAW_COLS:
        if col not in df_in.columns:
            df_in[col] = 0.0
    X_core_raw, _ = build_stage1_features(df_in)
    X_hydro_raw, _ = build_stage2_v2_features(df_in, dom_stats, xfer_logits=xfer_logits)
    X_core = _enrich_stream_features(df_in, X_core_raw, dom_stats=dom_stats, is_hydro=False)
    X_hydro = _enrich_stream_features(df_in, X_hydro_raw, dom_stats=dom_stats, is_hydro=True)
    return X_core, X_hydro


def predict_preonset_suite(df: pd.DataFrame, bundles: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
    dom_stats = bundles["any_ffw"]["dom_stats"]
    X_core, X_hydro = build_preonset_features(df, dom_stats)
    p_any, l_any = predict_v2_bundle(bundles["any_ffw"], X_core, X_hydro)
    p_ffe, l_ffe = predict_v2_bundle(bundles["ffe"], X_core, X_hydro)
    _, X_hydro_con = build_preonset_features(
        df, dom_stats, xfer_logits={"xfer_any_logit": l_any, "xfer_ffe_logit": l_ffe}
    )
    p_con_raw, _ = predict_v2_bundle(bundles["con_ffe"], X_core, X_hydro_con)
    p_con = np.minimum(p_any, np.maximum(p_con_raw, p_ffe))
    p_ffe_c = np.minimum(p_con, p_ffe)
    return {"any_ffw": p_any, "con_ffe": p_con, "ffe": p_ffe_c}


def _apply_mono_grid(grid: List[Dict[str, Any]], cols: List[str]) -> Tuple[List[Dict[str, Any]], List[int]]:
    mc = [1 if c in MONO_POSITIVE_COLS else 0 for c in cols]
    return [dict(g, monotone_constraints=mc) for g in grid], mc


def train_preonset_stacked(
    task_name: str,
    X_core: pd.DataFrame,
    X_hydro: pd.DataFrame,
    y: np.ndarray,
    yrs: np.ndarray,
    is_preonset: np.ndarray,
    oof_folds: List[Tuple[np.ndarray, np.ndarray, int]],
    core_grid: List[Dict[str, Any]],
    hydro_grid: List[Dict[str, Any]],
    dom_stats: Dict[str, Dict[str, float]],
    thresh_grid: np.ndarray,
    out_path: Path,
    anchor_years: Tuple[int, ...] = (2025, 2026),
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    core_cols = list(X_core.columns)
    hydro_cols = list(X_hydro.columns)
    core_grid_mc, mc_c = _apply_mono_grid(core_grid, core_cols)
    hydro_grid_mc, mc_h = _apply_mono_grid(hydro_grid, hydro_cols)

    cfg_c, oof_c = _tune_stream_oof(X_core, y, oof_folds, core_grid_mc)
    cfg_h, oof_h = _tune_stream_oof(X_hydro, y, oof_folds, hydro_grid_mc)
    cfg_c = dict(cfg_c, monotone_constraints=mc_c)
    cfg_h = dict(cfg_h, monotone_constraints=mc_h)

    vm = (~np.isnan(oof_c)) & (~np.isnan(oof_h))
    vm_pre = vm & is_preonset
    meta_X_pre = np.column_stack([_logit(oof_c[vm_pre]), _logit(oof_h[vm_pre])])

    meta_cal = LogisticRegression(alpha=1.0)
    meta_cal.fit(meta_X_pre, y[vm_pre])

    meta_p_all = np.full(len(y), np.nan, dtype=float)
    meta_p_all[vm] = meta_cal.predict_proba(np.column_stack([_logit(oof_c[vm]), _logit(oof_h[vm])]))[:, 1]

    m_anc = vm_pre & np.isin(yrs, anchor_years)
    delta = solve_prior_shift(_logit(meta_p_all[m_anc]), float(y[m_anc].mean()))

    oof_cal_p = np.full(len(y), np.nan, dtype=float)
    oof_cal_p[vm] = np.clip(_sigmoid(_logit(meta_p_all[vm]) + delta), 1e-6, 1.0 - 1e-6)
    t_opt, anc_m = best_csi_thresh(oof_cal_p[m_anc], y[m_anc], thresh_grid)

    core_models = _fit_seed_ensemble(X_core, y, cfg_c, seeds=SEEDS)
    hydro_models = _fit_seed_ensemble(X_hydro, y, cfg_h, seeds=SEEDS)

    gains = np.mean([m.booster_.feature_importance(importance_type="gain") for m in hydro_models], axis=0)
    g_tot = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
    imp_pct = pd.Series(100.0 * gains / g_tot, index=hydro_cols).sort_values(ascending=False)
    top_gain = {k: round(float(v), 1) for k, v in imp_pct.head(10).items()}

    w_c, w_h = float(meta_cal.coef_[0, 0]), float(meta_cal.coef_[0, 1])
    w_sum = max(1e-6, abs(w_c) + abs(w_h))
    blend_share = {"core_pct": round(100.0 * w_c / w_sum, 1), "hydro_pct": round(100.0 * w_h / w_sum, 1)}

    bundle = {
        "task": task_name,
        "schema_version": "stage2_preonset_urban_v3",
        "core_estimators": core_models,
        "hydro_estimators": hydro_models,
        "core_cols": core_cols,
        "hydro_cols": hydro_cols,
        "meta_calibrator": meta_cal,
        "prior_shift_delta": delta,
        "blend_share": blend_share,
        "dom_stats": dom_stats,
        "prob_thresh": t_opt,
        "core_params": cfg_c,
        "hydro_params": cfg_h,
        "train_years": [int(yrs.min()), int(yrs.max())],
        "train_n": int(len(y)),
        "train_pos": int(y.sum()),
        "anchor_years": list(anchor_years),
        "oof_preonset_2025_2026_summary": {
            "n": int(m_anc.sum()),
            "auc": round(float(roc_auc_score(y[m_anc], oof_cal_p[m_anc])), 3),
            "pr_auc": round(float(average_precision_score(y[m_anc], oof_cal_p[m_anc])), 3),
            "brier": round(float(brier_score_loss(y[m_anc], oof_cal_p[m_anc])), 4),
            "mean_pred_pct": round(100.0 * float(oof_cal_p[m_anc].mean()), 2),
            "obs_pct": round(100.0 * float(y[m_anc].mean()), 2),
            **anc_m,
        },
        "top_gain_pct": top_gain,
    }
    joblib.dump(bundle, out_path)
    reloaded = joblib.load(out_path)
    pa, _ = predict_v2_bundle(bundle, X_core.iloc[:30], X_hydro.iloc[:30])
    pb, _ = predict_v2_bundle(reloaded, X_core.iloc[:30], X_hydro.iloc[:30])
    max_diff = float(np.max(np.abs(pa - pb)))
    assert max_diff < 1e-12, f"Reload parity failed for {task_name}: {max_diff}"

    return bundle, oof_cal_p, _logit(np.nan_to_num(oof_cal_p, nan=float(y.mean()))), {
        "blend_share": blend_share,
        "prior_shift_delta": round(delta, 4),
        "oof_preonset_2025_2026": bundle["oof_preonset_2025_2026_summary"],
        "top_gain_pct": top_gain,
        "parity_diff": max_diff,
    }


def _safe_pct(rec_dict: Any, key: str) -> float:
    if not isinstance(rec_dict, dict):
        return np.nan
    v = rec_dict.get(key)
    return (float(v) / 100.0) if v is not None else np.nan


def main() -> None:
    df = load_merged_preonset_df()
    yrs = df["year"].astype(int).to_numpy()
    pre_cnt = pd.to_numeric(df["ffw_preexisting_count"], errors="coerce").fillna(0).to_numpy()
    is_pre = (pre_cnt == 0)
    dom_stats = fit_domain_ref_stats(df)

    X_core_all, X_hydro_all = build_preonset_features(df, dom_stats)
    n_mono_c = sum(1 for c in X_core_all.columns if c in MONO_POSITIVE_COLS)
    n_mono_h = sum(1 for c in X_hydro_all.columns if c in MONO_POSITIVE_COLS)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Training Pre-Onset v3 Suite: N={len(df)} | "
        f"Core={X_core_all.shape[1]} ({n_mono_c} mono+) | Hydro={X_hydro_all.shape[1]} ({n_mono_h} mono+)"
    )

    exp_folds = [(yrs < yr, yrs == yr, yr) for yr in range(2019, 2027)]
    core_grid_any = [
        {"n_estimators": 280, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.2},
        {"n_estimators": 260, "learning_rate": 0.030, "num_leaves": 23, "max_depth": 6, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.5, "reg_alpha": 0.1},
    ]
    hydro_grid_any = [
        {"n_estimators": 320, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 6, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65, "reg_lambda": 3.0, "reg_alpha": 0.5},
        {"n_estimators": 320, "learning_rate": 0.025, "num_leaves": 23, "max_depth": 6, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65, "reg_lambda": 2.0, "reg_alpha": 0.2},
    ]
    core_grid_ffe = [
        {"n_estimators": 240, "learning_rate": 0.020, "num_leaves": 11, "max_depth": 4, "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "reg_lambda": 5.0, "reg_alpha": 1.0},
    ]
    hydro_grid_ffe = [
        {"n_estimators": 260, "learning_rate": 0.020, "num_leaves": 11, "max_depth": 4, "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 5.0, "reg_alpha": 1.0},
    ]
    core_grid_con = [
        {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 3.0, "reg_alpha": 0.5},
        {"n_estimators": 260, "learning_rate": 0.030, "num_leaves": 23, "max_depth": 6, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.5, "reg_alpha": 0.2},
    ]
    hydro_grid_con = [
        {"n_estimators": 280, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 5, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.60, "reg_lambda": 4.0, "reg_alpha": 0.8},
        {"n_estimators": 300, "learning_rate": 0.020, "num_leaves": 19, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.60, "reg_lambda": 3.0, "reg_alpha": 0.5},
    ]

    y_any = pd.to_numeric(df["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    b_any, oof_any, oof_l_any, m_any = train_preonset_stacked(
        "Stage2PreOnset_AnyFFW_v3", X_core_all, X_hydro_all, y_any, yrs, is_pre,
        exp_folds, core_grid_any, hydro_grid_any, dom_stats,
        np.linspace(0.25, 0.60, 36), MODEL_DIR / "stage2_preonset_any_ffw.joblib",
    )

    y_ffe = (df["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()
    b_ffe, oof_ffe, oof_l_ffe, m_ffe = train_preonset_stacked(
        "Stage2PreOnset_FFE_v3", X_core_all, X_hydro_all, y_ffe, yrs, is_pre,
        exp_folds, core_grid_ffe, hydro_grid_ffe, dom_stats,
        np.linspace(0.06, 0.35, 30), MODEL_DIR / "stage2_preonset_ffe.joblib",
    )

    m_ibw = yrs >= 2021
    df_ibw = df.loc[m_ibw].copy().reset_index(drop=True)
    yrs_ibw = df_ibw["year"].astype(int).to_numpy()
    is_pre_ibw = is_pre[m_ibw]
    y_con = df_ibw["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    X_core_ibw, X_hydro_ibw = build_preonset_features(
        df_ibw, dom_stats, xfer_logits={"xfer_any_logit": oof_l_any[m_ibw], "xfer_ffe_logit": oof_l_ffe[m_ibw]}
    )
    ibw_folds = [(yrs_ibw != yr, yrs_ibw == yr, yr) for yr in range(2021, 2027)]
    b_con, oof_con, _, m_con = train_preonset_stacked(
        "Stage2PreOnset_ConFFE_v3", X_core_ibw, X_hydro_ibw, y_con, yrs_ibw, is_pre_ibw,
        ibw_folds, core_grid_con, hydro_grid_con, dom_stats,
        np.linspace(0.18, 0.52, 35), MODEL_DIR / "stage2_preonset_con_ffe.joblib",
    )

    m_2526 = yrs >= 2025
    m_2526_pre = m_2526 & is_pre
    m_2526_ibw_pre = (yrs_ibw >= 2025) & is_pre_ibw
    rel_any = reliability_bins(oof_any[m_2526_pre], y_any[m_2526_pre], [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)])
    rel_con = reliability_bins(oof_con[m_2526_ibw_pre], y_con[m_2526_ibw_pre], [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)])

    print("\n================ PRE-ONSET v3 SUITE (2025-2026 PRE-ONSET OOF) ================")
    for lbl, b, meta, rel in [
        ("Pre-Onset Any-FFW v3", b_any, m_any, rel_any),
        ("Pre-Onset Con+FFE v3", b_con, m_con, rel_con),
        ("Pre-Onset FFE v3", b_ffe, m_ffe, []),
    ]:
        s = meta["oof_preonset_2025_2026"]
        print(f"\n  [{lbl}] OpThresh={b['prob_thresh']:.2f} | Blend={meta['blend_share']} | Shift={meta['prior_shift_delta']:+.4f} | Parity={meta['parity_diff']:.1e}")
        print(f"    2025-26 Pre-Onset OOF (N={s['n']}): AUC={s['auc']:.3f} | PR-AUC={s['pr_auc']:.3f} | Brier={s['brier']:.4f} | CSI={s['csi']:.3f} (POD={s['pod']:.3f}, FAR={s['far']:.3f}) | Pred={s['mean_pred_pct']}% vs Obs={s['obs_pct']}%")
        if rel:
            print("    Reliability: " + " | ".join(f"{r['bin']}: {r['pred_pct']}%->{r['obs_pct']}% (n={r['n']})" for r in rel))
        print(f"    Top-8 Gain : {dict(list(meta['top_gain_pct'].items())[:8])}")

    if REPLAY_OOF_PATH.exists():
        rep = json.loads(REPLAY_OOF_PATH.read_text(encoding="utf-8")).get("records") or {}
        p_prod_any = np.array([_safe_pct(rep.get(f"{int(r.year)}_{int(r.mpd_num)}"), "any_pct") for r in df.itertuples()])
        p_prod_con = np.array([_safe_pct(rep.get(f"{int(r.year)}_{int(r.mpd_num)}"), "con_pct") for r in df_ibw.itertuples()])
        ok_pre = m_2526_pre & np.isfinite(p_prod_any) & np.isfinite(oof_any)
        ok_all = m_2526 & np.isfinite(p_prod_any) & np.isfinite(oof_any)
        ok_con_pre = m_2526_ibw_pre & np.isfinite(p_prod_con) & np.isfinite(oof_con)
        if int(ok_pre.sum()) > 100:
            print("\n=== APPLES-TO-APPLES 2025-2026 OOF BENCHMARK (stage2_prod vs Pre-Onset v3) ===")
            print(
                f"  [1] Pre-Onset Any-FFW (active_ffw==0, N={int(ok_pre.sum())}, Brier_climo={y_any[ok_pre].mean()*(1-y_any[ok_pre].mean()):.4f}):\n"
                f"      Old stage2_prod (incl. prior_mpd leak) : AUC={roc_auc_score(y_any[ok_pre], p_prod_any[ok_pre]):.3f} | Brier={brier_score_loss(y_any[ok_pre], p_prod_any[ok_pre]):.4f}\n"
                f"      New stage2_preonset v3 (zero alert leak): AUC={roc_auc_score(y_any[ok_pre], oof_any[ok_pre]):.3f} | Brier={brier_score_loss(y_any[ok_pre], oof_any[ok_pre]):.4f}"
            )
            if int(ok_con_pre.sum()) > 100:
                print(
                    f"  [2] Pre-Onset Con+FFE (active_ffw==0, N={int(ok_con_pre.sum())}):\n"
                    f"      Old stage2_prod (incl. prior_mpd leak) : AUC={roc_auc_score(y_con[ok_con_pre], p_prod_con[ok_con_pre]):.3f} | Brier={brier_score_loss(y_con[ok_con_pre], p_prod_con[ok_con_pre]):.4f}\n"
                    f"      New stage2_preonset v3 (zero alert leak): AUC={roc_auc_score(y_con[ok_con_pre], oof_con[ok_con_pre]):.3f} | Brier={brier_score_loss(y_con[ok_con_pre], oof_con[ok_con_pre]):.4f}"
                )
            p_hyb = np.where(is_pre, oof_any, np.maximum(p_prod_any, oof_any))
            print(
                f"  [3] Full 2025-2026 Operational Archive (All MPDs, N={int(ok_all.sum())}):\n"
                f"      Old stage2_prod alone                  : AUC={roc_auc_score(y_any[ok_all], p_prod_any[ok_all]):.3f} | Brier={brier_score_loss(y_any[ok_all], p_prod_any[ok_all]):.4f}\n"
                f"      Hybrid (preonset v3 @ 0 FFW + prod >0) : AUC={roc_auc_score(y_any[ok_all], p_hyb[ok_all]):.3f} | Brier={brier_score_loss(y_any[ok_all], p_hyb[ok_all]):.4f}"
            )

    out_json = BENCH_DIR / "stage2_preonset_2016_2026_summary.json"
    out_json.write_text(json.dumps({"any_ffw": m_any, "con_ffe": m_con, "ffe": m_ffe}, indent=2), encoding="utf-8")

    bundles = {
        "any_ffw": joblib.load(MODEL_DIR / "stage2_preonset_any_ffw.joblib"),
        "con_ffe": joblib.load(MODEL_DIR / "stage2_preonset_con_ffe.joblib"),
        "ffe": joblib.load(MODEL_DIR / "stage2_preonset_ffe.joblib"),
    }

    def synth_row(p3: float, u_mean: float, u_p95: float) -> pd.DataFrame:
        tmax = round(1.06 * p3, 2)
        f1 = 0.0 if tmax < 1.0 else min(85.0, round(18.0 * p3 - 13.0, 1))
        f2 = 0.0 if tmax < 2.0 else min(65.0, round(15.0 * (p3 - 1.8), 1))
        if abs(p3 - 3.81) < 1e-3:
            f1, f2 = 55.0, 30.0
        doy = 351
        return pd.DataFrame([{
            "year": 2026, "month": 12, "season": "COOL", "ufvs_domain": "Southeast",
            "issue_utc": "2026-12-17T15:00:00Z", "duration_hr": 6.0,
            "centroid_lat": 26.05, "centroid_lon": -80.17,
            "pardig_peak_1hr_in": round(0.43 * p3, 2), "pardig_peak_3hr_in": p3,
            "pardig_total_max_in": tmax, "pardig_total_mean_in": round(0.49 * p3, 2),
            "pardig_frac_ge_1in_pct": f1, "pardig_frac_ge_2in_pct": f2,
            "ffw_preexisting_count": 0, "ffw_prior_3h_count": 0,
            "prior_mpd_24h_count": 0, "prior_mpd_72h_count": 0,
            "doy_sin": math.sin(2 * math.pi * doy / 365.25),
            "doy_cos": math.cos(2 * math.pi * doy / 365.25),
            "poly_area_km2": 1935.3, "poly_compactness": 0.78, "poly_bbox_aspect": 1.35,
            "elev_mean_m": 0.5, "elev_max_m": 3.0, "elev_min_m": 0.0,
            "elev_relief_m": 3.0, "elev_std_m": 1.0,
            "ant_1d_mean_in": 1.695, "ant_1d_max_in": 2.05,
            "ant_3d_mean_in": 1.75, "ant_3d_max_in": 2.06,
            "ant_7d_mean_in": 1.80, "ant_7d_max_in": 2.068,
            "ant_30d_mean_in": 2.40, "ant_api_in": 2.171,
            "urban_mean_pct": u_mean, "urban_p95_pct": u_p95, "urban_max_pct": u_p95,
        }])

    print("\n=== v3 Curve: Broward (45% Urb, 26.05N, 3m) vs Everglades (0% Urb, 26.05N, 3m) [0 Active FFW] ===")
    print(f"  {'3h QPF':>7s} | {'Broward Any / Con+ / FFE':>26s} | {'Everglades Any / Con+ / FFE':>28s}")
    for p3 in (1.00, 1.75, 2.50, 3.13, 3.81, 5.00):
        rb = predict_preonset_suite(synth_row(p3, 45.0, 79.0), bundles)
        re = predict_preonset_suite(synth_row(p3, 0.0, 0.0), bundles)
        print(
            f"  {p3:6.2f}\" | "
            f"{100*rb['any_ffw'][0]:5.1f}% / {100*rb['con_ffe'][0]:5.1f}% / {100*rb['ffe'][0]:4.1f}%   | "
            f"{100*re['any_ffw'][0]:5.1f}% / {100*re['con_ffe'][0]:5.1f}% / {100*re['ffe'][0]:4.1f}%"
        )


if __name__ == "__main__":
    main()
