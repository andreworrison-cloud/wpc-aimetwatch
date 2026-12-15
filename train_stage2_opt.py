"""
train_stage2_opt.py (Stage 2 v2.1 — Stacked Core+Hydrology 3-Tier Coherent Suite)
Trains on 100% of pre-2025 history and evaluates strictly out-of-sample on 2025-2026:
  1. Any-FFW  (2016-2024 [N=9,521], expanding OOF 2019-2024)
  2. FFE      (2016-2024 [320 FFEs], expanding OOF 2019-2024)
  3. Con+FFE  (2021-2024 [N=4,793], 4-yr OOF + strictly causal 11-yr transfer logits)

Key v2.1 upgrades:
  - Dual-stream stack: blends 5-seed Convective-Core (31 Stage-1 features) with 5-seed
    Pruned Full-Hydrology (CPC wetness, ETOPO5 relief, geometry, domain anomalies) via
    multi-year OOF logistic stacking (preserves Southern Plains sharpness + regional gains).
  - Exact 1-parameter MLE prior-shift intercept anchor on 2024 OOF (N=1,205) so probabilities
    track modern NWS warning posture without overfitting slopes or touching 2025-2026.
  - Strict 3-tier coherence: P(Any-FFW) >= P(Con+FFE) >= P(FFE).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from train_stage1_ml import (
    BENCH_DIR,
    DOMAINS,
    MODEL_DIR,
    best_csi_thresh,
    build_features as build_stage1_features,
    fit_domain_3h_thresholds,
    predict_bundle_proba as predict_v1_proba,
    score_binary,
)
from train_stage2_ml import (
    build_stage2_features,
    load_merged_stage2_df,
)

SEEDS = [42, 101, 202, 303, 404]

PRUNE_DROP_COLS = [
    "elev_min_m",
    "poly_perim_km",
    "poly_n_vertices",
    "ant_14d_mean_in",
    "ant_14d_max_in",
    "ant_30d_max_in",
]


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -30.0, 30.0)))


def solve_prior_shift(z: np.ndarray, target_rate: float) -> float:
    """Exact 1-parameter MLE intercept shift so mean(sigmoid(z + delta)) == target_rate."""
    target = float(np.clip(target_rate, 1e-4, 1.0 - 1e-4))
    d = 0.0
    for _ in range(30):
        p = _sigmoid(z + d)
        grad = float(np.mean(p) - target)
        hess = float(np.mean(p * (1.0 - p)))
        if hess < 1e-12:
            break
        step = grad / hess
        d -= step
        if abs(step) < 1e-10:
            break
    return float(d)


def fit_domain_ref_stats(df_train: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Computes domain reference medians strictly on <=2024 development data."""
    glob = {
        "p3_med": float(pd.to_numeric(df_train["pardig_peak_3hr_in"], errors="coerce").median()),
        "tot_med": float(pd.to_numeric(df_train["pardig_total_max_in"], errors="coerce").median()),
        "ant7_med": float(pd.to_numeric(df_train["ant_7d_mean_in"], errors="coerce").median()),
        "relief_med": float(pd.to_numeric(df_train["elev_relief_m"], errors="coerce").median()),
    }
    stats: Dict[str, Dict[str, float]] = {"__global__": glob}
    for dom in DOMAINS:
        sub = df_train[df_train["ufvs_domain"] == dom]
        if len(sub) >= 20:
            stats[dom] = {
                "p3_med": max(0.25, float(pd.to_numeric(sub["pardig_peak_3hr_in"], errors="coerce").median())),
                "tot_med": max(0.25, float(pd.to_numeric(sub["pardig_total_max_in"], errors="coerce").median())),
                "ant7_med": max(0.10, float(pd.to_numeric(sub["ant_7d_mean_in"], errors="coerce").median())),
                "relief_med": max(20.0, float(pd.to_numeric(sub["elev_relief_m"], errors="coerce").median())),
            }
        else:
            stats[dom] = dict(glob)
    return stats


def build_stage2_v2_features(
    df: pd.DataFrame,
    dom_stats: Dict[str, Dict[str, float]],
    xfer_logits: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Builds pruned Stage 2 v2.1 Full-Hydrology features (balanced for flat & steep basins)."""
    d, _ = build_stage2_features(df)
    dom_s = df["ufvs_domain"].fillna("Other / OCONUS").astype(str)
    g = dom_stats["__global__"]

    p3_ref = dom_s.map(lambda k: dom_stats.get(k, g)["p3_med"]).to_numpy(dtype=float)
    tot_ref = dom_s.map(lambda k: dom_stats.get(k, g)["tot_med"]).to_numpy(dtype=float)
    a7_ref = dom_s.map(lambda k: dom_stats.get(k, g)["ant7_med"]).to_numpy(dtype=float)
    rel_ref = dom_s.map(lambda k: dom_stats.get(k, g)["relief_med"]).to_numpy(dtype=float)

    p3 = d["pardig_peak_3hr_in"].to_numpy(dtype=float)
    tmax = d["pardig_total_max_in"].to_numpy(dtype=float)
    tmean = d["pardig_total_mean_in"].to_numpy(dtype=float)
    f2 = d["pardig_frac_ge_2in_pct"].to_numpy(dtype=float)
    a7 = d["ant_7d_mean_in"].to_numpy(dtype=float)
    relief = d["elev_relief_m"].to_numpy(dtype=float)
    log_area = d["log_area_km2"].to_numpy(dtype=float)

    d["p3_rel_dom"] = p3 / np.maximum(p3_ref, 0.25)
    d["p3_diff_dom"] = p3 - p3_ref
    d["tot_rel_dom"] = tmax / np.maximum(tot_ref, 0.25)
    d["ant7_rel_dom"] = a7 / np.maximum(a7_ref, 0.10)
    d["relief_rel_dom"] = relief / np.maximum(rel_ref, 20.0)
    d["rain_vol_index"] = tmean * log_area
    d["core2in_vol"] = (f2 / 100.0) * log_area
    d["excess_3h_x_ant3d"] = np.maximum(0.0, p3 - p3_ref) * np.log1p(
        np.maximum(0.0, d["ant_3d_mean_in"].to_numpy(dtype=float))
    )

    drop_now = [c for c in PRUNE_DROP_COLS if c in d.columns]
    if drop_now:
        d = d.drop(columns=drop_now)

    if xfer_logits:
        for col, vals in xfer_logits.items():
            d[col] = np.asarray(vals, dtype=float)

    feat_cols = list(d.columns)
    d[feat_cols] = d[feat_cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return d, feat_cols


def _fit_seed_ensemble(
    X: pd.DataFrame, y: np.ndarray, params: Dict[str, Any], seeds: List[int]
) -> List[lgb.LGBMClassifier]:
    models: List[lgb.LGBMClassifier] = []
    for sd in seeds:
        p = dict(params)
        p["random_state"] = sd
        p["verbose"] = -1
        m = lgb.LGBMClassifier(**p)
        m.fit(X, y)
        models.append(m)
    return models


def _predict_raw_ensemble(models: List[lgb.LGBMClassifier], X: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def predict_v2_bundle(
    bundle: Dict[str, Any], X_core: pd.DataFrame, X_hydro: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs stacked Core + Hydrology bundle with exact 2024 MLE prior-shift calibration."""
    raw_c = _predict_raw_ensemble(bundle["core_estimators"], X_core[bundle["core_cols"]])
    raw_h = _predict_raw_ensemble(bundle["hydro_estimators"], X_hydro[bundle["hydro_cols"]])
    meta_X = np.column_stack([_logit(raw_c), _logit(raw_h)])
    meta_p = bundle["meta_calibrator"].predict_proba(meta_X)[:, 1]
    z_shifted = _logit(meta_p) + float(bundle.get("prior_shift_delta", 0.0))
    cal_p = np.clip(_sigmoid(z_shifted), 1e-6, 1.0 - 1e-6)
    return cal_p, _logit(cal_p)


def predict_stage2_v2_suite(df_base: pd.DataFrame, bundles: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """End-to-end 3-tier coherent inference (used by both benchmark & metwatch_web.py live)."""
    dom_stats = bundles["any_ffw"]["dom_stats"]
    X_core, _ = build_stage1_features(df_base)
    X_hydro, _ = build_stage2_v2_features(df_base, dom_stats)

    p_any, l_any = predict_v2_bundle(bundles["any_ffw"], X_core, X_hydro)
    p_ffe, l_ffe = predict_v2_bundle(bundles["ffe"], X_core, X_hydro)

    X_con_hydro, _ = build_stage2_v2_features(
        df_base,
        dom_stats,
        xfer_logits={"xfer_any_logit": l_any, "xfer_ffe_logit": l_ffe},
    )
    p_con, _ = predict_v2_bundle(bundles["con_ffe"], X_core, X_con_hydro)

    # Strict physical tier coherence: P(Any-FFW) >= P(Con+FFE) >= P(FFE)
    p_con_c = np.minimum(p_con, p_any)
    p_ffe_c = np.minimum(p_ffe, p_con_c)
    return {"any_ffw": p_any, "con_ffe": p_con_c, "ffe": p_ffe_c}


def _tune_stream_oof(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    oof_folds: List[Tuple[np.ndarray, np.ndarray, int]],
    param_grid: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], np.ndarray]:
    best_ll = 1e9
    best_cfg = param_grid[0]
    best_oof = np.full(len(y_dev), np.nan, dtype=float)
    for cfg in param_grid:
        oof = np.full(len(y_dev), np.nan, dtype=float)
        for tr_m, va_m, _yr in oof_folds:
            ms = _fit_seed_ensemble(X_dev.loc[tr_m], y_dev[tr_m], cfg, seeds=[42, 202])
            oof[va_m] = _predict_raw_ensemble(ms, X_dev.loc[va_m])
        vm = ~np.isnan(oof)
        ll = float(log_loss(y_dev[vm], np.clip(oof[vm], 1e-6, 1.0 - 1e-6)))
        if ll < best_ll:
            best_ll = ll
            best_cfg = cfg
            best_oof = oof
    return best_cfg, best_oof


def select_and_train_stacked(
    task_name: str,
    X_core_dev: pd.DataFrame,
    X_hydro_dev: pd.DataFrame,
    y_dev: np.ndarray,
    yrs_dev: np.ndarray,
    oof_folds: List[Tuple[np.ndarray, np.ndarray, int]],
    core_grid: List[Dict[str, Any]],
    hydro_grid: List[Dict[str, Any]],
    dom_stats: Dict[str, Dict[str, float]],
    thresh_grid: np.ndarray,
    out_path: Path,
    anchor_year: int = 2024,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    cfg_c, oof_c = _tune_stream_oof(X_core_dev, y_dev, oof_folds, core_grid)
    cfg_h, oof_h = _tune_stream_oof(X_hydro_dev, y_dev, oof_folds, hydro_grid)

    vm = (~np.isnan(oof_c)) & (~np.isnan(oof_h))
    meta_X_oof = np.column_stack([_logit(oof_c[vm]), _logit(oof_h[vm])])

    # Multi-year OOF logistic meta-calibrator learns stable blend weights & temperature
    meta_cal = LogisticRegression(alpha=1.0)
    meta_cal.fit(meta_X_oof, y_dev[vm])

    meta_p_all = np.full(len(y_dev), np.nan, dtype=float)
    meta_p_all[vm] = meta_cal.predict_proba(meta_X_oof)[:, 1]

    # Exact 1-parameter MLE prior-shift anchor on 2024 OOF (modern NWS posture, zero 2025-2026 peek)
    m_anc = vm & (yrs_dev == anchor_year)
    z_anc = _logit(meta_p_all[m_anc])
    delta = solve_prior_shift(z_anc, float(y_dev[m_anc].mean()))

    oof_cal_p = np.full(len(y_dev), np.nan, dtype=float)
    oof_cal_p[vm] = np.clip(_sigmoid(_logit(meta_p_all[vm]) + delta), 1e-6, 1.0 - 1e-6)

    # Operating threshold chosen on 2024 OOF (matches modern base rate & prior-shift intercept)
    t_opt, anc_m = best_csi_thresh(oof_cal_p[m_anc], y_dev[m_anc], thresh_grid)

    # Train final 5-seed ensembles for both streams on 100% of pre-2025 development data
    core_models = _fit_seed_ensemble(X_core_dev, y_dev, cfg_c, seeds=SEEDS)
    hydro_models = _fit_seed_ensemble(X_hydro_dev, y_dev, cfg_h, seeds=SEEDS)

    hydro_cols = list(X_hydro_dev.columns)
    gains = np.mean([m.booster_.feature_importance(importance_type="gain") for m in hydro_models], axis=0)
    g_tot = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
    imp_pct = pd.Series(100.0 * gains / g_tot, index=hydro_cols).sort_values(ascending=False)
    top_gain = {k: round(float(v), 1) for k, v in imp_pct.head(10).items()}

    w_c, w_h = float(meta_cal.coef_[0, 0]), float(meta_cal.coef_[0, 1])
    w_sum = max(1e-6, abs(w_c) + abs(w_h))
    blend_share = {"core_pct": round(100.0 * w_c / w_sum, 1), "hydro_pct": round(100.0 * w_h / w_sum, 1)}

    bundle = {
        "task": task_name,
        "schema_version": "stage2_v2.1_stacked_core_hydro_mle2024",
        "core_estimators": core_models,
        "hydro_estimators": hydro_models,
        "core_cols": list(X_core_dev.columns),
        "hydro_cols": hydro_cols,
        "meta_calibrator": meta_cal,
        "prior_shift_delta": delta,
        "blend_share": blend_share,
        "dom_stats": dom_stats,
        "prob_thresh": t_opt,
        "core_params": cfg_c,
        "hydro_params": cfg_h,
        "dev_years": [int(yrs_dev.min()), int(yrs_dev.max())],
        "anchor_year": anchor_year,
        "oof_summary": {
            "n_oof": int(vm.sum()),
            "oof_auc": round(float(roc_auc_score(y_dev[vm], oof_cal_p[vm])), 3),
            "anc2024_csi": anc_m["csi"],
        },
        "top_gain_pct": top_gain,
    }
    joblib.dump(bundle, out_path)
    reloaded = joblib.load(out_path)
    pa, _ = predict_v2_bundle(bundle, X_core_dev.iloc[:25], X_hydro_dev.iloc[:25])
    pb, _ = predict_v2_bundle(reloaded, X_core_dev.iloc[:25], X_hydro_dev.iloc[:25])
    assert float(np.max(np.abs(pa - pb))) < 1e-12, f"Reload parity failed for {task_name}"

    return bundle, oof_cal_p, _logit(np.nan_to_num(oof_cal_p, nan=float(y_dev.mean()))), {
        "blend_share": blend_share,
        "prior_shift_delta": round(delta, 4),
        "top_gain_pct": top_gain,
    }


def reliability_bins(p: np.ndarray, y: np.ndarray, edges: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
    out = []
    for lo, hi in edges:
        bm = (p >= lo) & (p < hi)
        if int(bm.sum()) > 0:
            lbl = f"{int(round(lo*100))}-{min(100, int(round(hi*100)))}%"
            out.append({
                "bin": lbl,
                "n": int(bm.sum()),
                "pred_pct": round(100.0 * float(p[bm].mean()), 1),
                "obs_pct": round(100.0 * float(y[bm].mean()), 1),
            })
    return out


def print_domain_3way(
    title: str,
    dom_te: np.ndarray,
    roles_te: np.ndarray,
    y_te: np.ndarray,
    p_s1: np.ndarray,
    t_s1: float,
    p_v1: np.ndarray,
    t_v1: float,
    p_v2: np.ndarray,
    t_v2: float,
) -> Dict[str, Any]:
    print(f"\n  --- Domain Breakdown ({title}: Stage 1 -> S2 v1 -> S2 v2.1) ---")
    print(f"  {'UFVS Domain':23s} | {'N':>4s} | {'AUC v1->2.1':>13s} | {'S1':>5s} | {'S2v1':>5s} | {'S2v21':>5s} | {'21-S1':>6s} | {'21-v1':>6s} | {'FAR v1->21':>11s} | {'Pro 21-v1':>9s}")
    print("  " + "-" * 112)
    res = {}
    m_pro = roles_te == "PROACTIVE_INITIAL"
    for dom in DOMAINS:
        dm = dom_te == dom
        n = int(dm.sum())
        if n == 0:
            continue
        yd = y_te[dm]
        ms1 = score_binary(p_s1[dm] >= t_s1, yd)
        mv1 = score_binary(p_v1[dm] >= t_v1, yd)
        mv2 = score_binary(p_v2[dm] >= t_v2, yd)
        auc_s = f"{roc_auc_score(yd, p_v1[dm]):.3f}->{roc_auc_score(yd, p_v2[dm]):.3f}" if len(np.unique(yd)) == 2 else "     --      "
        pm = dm & m_pro
        if int(pm.sum()) >= 5 and int(y_te[pm].sum()) >= 1:
            pv1 = score_binary(p_v1[pm] >= t_v1, y_te[pm])
            pv2 = score_binary(p_v2[pm] >= t_v2, y_te[pm])
            pro_s = f"{pv2['csi'] - pv1['csi']:+8.3f}"
        else:
            pro_s = "      -- "
        print(
            f"  {dom:23s} | {n:4d} | {auc_s:>13s} | {ms1['csi']:5.3f} | {mv1['csi']:5.3f} | {mv2['csi']:5.3f} | "
            f"{mv2['csi']-ms1['csi']:+6.3f} | {mv2['csi']-mv1['csi']:+6.3f} | "
            f"{100*mv1['far']:4.1f}->{100*mv2['far']:4.1f}% | {pro_s:>9s}"
        )
        res[dom] = {"n": n, "s1_csi": ms1["csi"], "s2v1_csi": mv1["csi"], "s2v21_csi": mv2["csi"]}
    return res


def main() -> None:
    df = load_merged_stage2_df()
    yrs = df["year"].astype(int).to_numpy()
    m_dev11 = yrs <= 2024
    m_te = yrs >= 2025

    df_dev11 = df.loc[m_dev11].copy().reset_index(drop=True)
    df_te = df.loc[m_te].copy().reset_index(drop=True)
    yrs_dev11 = df_dev11["year"].astype(int).to_numpy()

    dom_stats = fit_domain_ref_stats(df_dev11)
    X_core_dev11, core_cols = build_stage1_features(df_dev11)
    X_hydro_dev11, hydro_cols = build_stage2_v2_features(df_dev11, dom_stats)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Stage 2 v2.1 Dataset: 2016-2024 Dev={len(df_dev11)} | 2025-2026 Holdout={len(df_te)} | Core={len(core_cols)} | Pruned Hydro={len(hydro_cols)}")

    exp_folds = [(yrs_dev11 < yr, yrs_dev11 == yr, yr) for yr in range(2019, 2025)]

    core_grid_any = [
        {"n_estimators": 280, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 5, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.2},
        {"n_estimators": 260, "learning_rate": 0.030, "num_leaves": 23, "max_depth": 6, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
    ]
    hydro_grid_any = [
        {"n_estimators": 320, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 6, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65, "reg_lambda": 3.0, "reg_alpha": 0.5},
        {"n_estimators": 320, "learning_rate": 0.025, "num_leaves": 23, "max_depth": 6, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65, "reg_lambda": 2.0, "reg_alpha": 0.2},
    ]

    core_grid_ffe = [
        {"n_estimators": 240, "learning_rate": 0.020, "num_leaves": 11, "max_depth": 4, "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "reg_lambda": 5.0, "reg_alpha": 1.0},
        {"n_estimators": 280, "learning_rate": 0.020, "num_leaves": 15, "max_depth": 5, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "reg_lambda": 8.0, "reg_alpha": 1.0},
    ]
    hydro_grid_ffe = [
        {"n_estimators": 260, "learning_rate": 0.020, "num_leaves": 11, "max_depth": 4, "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 5.0, "reg_alpha": 1.0},
        {"n_estimators": 300, "learning_rate": 0.020, "num_leaves": 15, "max_depth": 5, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.60, "reg_lambda": 8.0, "reg_alpha": 1.0},
    ]

    core_grid_con = [
        {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 5, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 3.0, "reg_alpha": 0.5},
        {"n_estimators": 260, "learning_rate": 0.030, "num_leaves": 23, "max_depth": 6, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.5, "reg_alpha": 0.2},
    ]
    hydro_grid_con = [
        {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 5, "min_child_samples": 45, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.60, "reg_lambda": 4.0, "reg_alpha": 0.8},
        {"n_estimators": 300, "learning_rate": 0.020, "num_leaves": 19, "max_depth": 5, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.60, "reg_lambda": 3.0, "reg_alpha": 0.5},
    ]

    # --- 1. Tier 1: Any-FFW (11-Year Stacked) ---
    y_any_dev = pd.to_numeric(df_dev11["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    b_any, _, oof_logit_any, meta_any = select_and_train_stacked(
        "Stage2v21_AnyFFW_2016_2024", X_core_dev11, X_hydro_dev11, y_any_dev, yrs_dev11,
        exp_folds, core_grid_any, hydro_grid_any, dom_stats,
        np.linspace(0.25, 0.65, 41), MODEL_DIR / "stage2_v2_any_ffw.joblib",
    )

    # --- 2. Tier 3: Dedicated FFE (11-Year Stacked) ---
    y_ffe_dev = (df_dev11["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()
    b_ffe, _, oof_logit_ffe, meta_ffe = select_and_train_stacked(
        "Stage2v21_FFE_2016_2024", X_core_dev11, X_hydro_dev11, y_ffe_dev, yrs_dev11,
        exp_folds, core_grid_ffe, hydro_grid_ffe, dom_stats,
        np.linspace(0.08, 0.45, 38), MODEL_DIR / "stage2_v2_ffe.joblib",
    )

    # --- 3. Tier 2: Con+FFE (4-Year IBW Stacked + Causal 11-Year Transfer) ---
    m_ibw_dev = yrs_dev11 >= 2021
    df_ibw_dev = df_dev11.loc[m_ibw_dev].copy().reset_index(drop=True)
    yrs_ibw_dev = df_ibw_dev["year"].astype(int).to_numpy()
    y_con_dev = df_ibw_dev["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()

    X_core_ibw, _ = build_stage1_features(df_ibw_dev)
    X_hydro_ibw, _ = build_stage2_v2_features(
        df_ibw_dev,
        dom_stats,
        xfer_logits={
            "xfer_any_logit": oof_logit_any[m_ibw_dev],
            "xfer_ffe_logit": oof_logit_ffe[m_ibw_dev],
        },
    )
    ibw_folds = [(yrs_ibw_dev != yr, yrs_ibw_dev == yr, yr) for yr in range(2021, 2025)]
    b_con, _, _, meta_con = select_and_train_stacked(
        "Stage2v21_ConFFE_2021_2024_Xfer11y", X_core_ibw, X_hydro_ibw, y_con_dev, yrs_ibw_dev,
        ibw_folds, core_grid_con, hydro_grid_con, dom_stats,
        np.linspace(0.22, 0.58, 37), MODEL_DIR / "stage2_v2_con_ffe.joblib",
    )

    # --- 4. Locked 2025-2026 Holdout Evaluation ---
    bundles = {"any_ffw": b_any, "con_ffe": b_con, "ffe": b_ffe}
    suite_te = predict_stage2_v2_suite(df_te, bundles)
    p_any_v21, p_con_v21, p_ffe_v21 = suite_te["any_ffw"], suite_te["con_ffe"], suite_te["ffe"]
    assert bool(np.all(p_any_v21 >= p_con_v21 - 1e-12)) and bool(np.all(p_con_v21 >= p_ffe_v21 - 1e-12))

    y_any_te = pd.to_numeric(df_te["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    y_con_te = df_te["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    y_ffe_te = (df_te["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()
    dom_te = df_te["ufvs_domain"].fillna("Other / OCONUS").astype(str).to_numpy()
    roles_te = df_te["mpd_event_role"].fillna("").astype(str).to_numpy()
    m_pro = roles_te == "PROACTIVE_INITIAL"
    p3_te = pd.to_numeric(df_te["pardig_peak_3hr_in"], errors="coerce").fillna(0.0).to_numpy()

    s1_any_b = joblib.load(MODEL_DIR / "stage1_any_ffw_v5.joblib")
    s1_con_b = joblib.load(MODEL_DIR / "stage1_con_ffe_v5.joblib")
    s2v1_any_b = joblib.load(MODEL_DIR / "stage2_any_ffw_v5.joblib")
    s2v1_con_b = joblib.load(MODEL_DIR / "stage2_con_ffe_v5.joblib")

    X1_te, _ = build_stage1_features(df_te)
    X2v1_te, _ = build_stage2_features(df_te)
    p_any_s1, p_con_s1 = predict_v1_proba(s1_any_b, X1_te), predict_v1_proba(s1_con_b, X1_te)
    p_any_v1, p_con_v1 = predict_v1_proba(s2v1_any_b, X2v1_te), predict_v1_proba(s2v1_con_b, X2v1_te)

    # --- Print Tier 1 (Any-FFW) ---
    m_any_s1 = score_binary(p_any_s1 >= s1_any_b["prob_thresh"], y_any_te)
    m_any_v1 = score_binary(p_any_v1 >= s2v1_any_b["prob_thresh"], y_any_te)
    m_any_21 = score_binary(p_any_v21 >= b_any["prob_thresh"], y_any_te)
    auc_any_21 = round(float(roc_auc_score(y_any_te, p_any_v21)), 3)
    br_any_21 = round(float(brier_score_loss(y_any_te, p_any_v21)), 4)
    bss_any_21 = round(1.0 - br_any_21 / float(brier_score_loss(y_any_te, np.full_like(p_any_v21, y_any_dev.mean()))), 3)
    pro_any_v1 = score_binary(p_any_v1[m_pro] >= s2v1_any_b["prob_thresh"], y_any_te[m_pro])
    pro_any_21 = score_binary(p_any_v21[m_pro] >= b_any["prob_thresh"], y_any_te[m_pro])
    rel_any = reliability_bins(p_any_v21, y_any_te, [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)])

    print(f"\n================ TIER 1: ANY-FFW v2.1 (2025-2026 Holdout | N={len(y_any_te)} | Obs={100*y_any_te.mean():.1f}%) ================")
    print(f"  Stack / Shift     : Blend={meta_any['blend_share']} | 2024 PriorShift={meta_any['prior_shift_delta']:+.4f} | MeanPred={100*p_any_v21.mean():.1f}%")
    print(f"  Stage 1  (@{s1_any_b['prob_thresh']:.2f})  : AUC={roc_auc_score(y_any_te, p_any_s1):.3f} | Brier={brier_score_loss(y_any_te, p_any_s1):.4f} | CSI={m_any_s1['csi']:.3f} (FAR={m_any_s1['far']:.3f})")
    print(f"  Stage 2v1(@{s2v1_any_b['prob_thresh']:.2f})  : AUC={roc_auc_score(y_any_te, p_any_v1):.3f} | Brier={brier_score_loss(y_any_te, p_any_v1):.4f} | CSI={m_any_v1['csi']:.3f} (FAR={m_any_v1['far']:.3f})")
    print(f"  Stage 2.1(@{b_any['prob_thresh']:.2f})  : AUC={auc_any_21:.3f} | Brier={br_any_21:.4f} | BSS={bss_any_21:+.3f} | CSI={m_any_21['csi']:.3f} (POD={m_any_21['pod']:.3f}, FAR={m_any_21['far']:.3f})")
    print(f"  PROACTIVE_INITIAL : AUC {roc_auc_score(y_any_te[m_pro], p_any_v1[m_pro]):.3f}->{roc_auc_score(y_any_te[m_pro], p_any_v21[m_pro]):.3f} | CSI {pro_any_v1['csi']:.3f}->{pro_any_21['csi']:.3f} | FAR {100*pro_any_v1['far']:.1f}%->{100*pro_any_21['far']:.1f}%")
    print("  Reliability S2v2.1: " + " | ".join(f"{b['bin']}: {b['pred_pct']}%->{b['obs_pct']}% (n={b['n']})" for b in rel_any))
    dom_any_rep = print_domain_3way("Any-FFW", dom_te, roles_te, y_any_te, p_any_s1, s1_any_b["prob_thresh"], p_any_v1, s2v1_any_b["prob_thresh"], p_any_v21, b_any["prob_thresh"])

    # --- Print Tier 2 (Con+FFE) ---
    m_con_s1 = score_binary(p_con_s1 >= s1_con_b["prob_thresh"], y_con_te)
    m_con_v1 = score_binary(p_con_v1 >= s2v1_con_b["prob_thresh"], y_con_te)
    m_con_21 = score_binary(p_con_v21 >= b_con["prob_thresh"], y_con_te)
    auc_con_21 = round(float(roc_auc_score(y_con_te, p_con_v21)), 3)
    br_con_21 = round(float(brier_score_loss(y_con_te, p_con_v21)), 4)
    bss_con_21 = round(1.0 - br_con_21 / float(brier_score_loss(y_con_te, np.full_like(p_con_v21, y_con_dev.mean()))), 3)
    pro_con_v1 = score_binary(p_con_v1[m_pro] >= s2v1_con_b["prob_thresh"], y_con_te[m_pro])
    pro_con_21 = score_binary(p_con_v21[m_pro] >= b_con["prob_thresh"], y_con_te[m_pro])
    rel_con = reliability_bins(p_con_v21, y_con_te, [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)])

    print(f"\n================ TIER 2: CON+FFE v2.1 (2025-2026 Holdout | N={len(y_con_te)} | Obs={100*y_con_te.mean():.1f}%) ================")
    print(f"  Stack / Shift     : Blend={meta_con['blend_share']} | 2024 PriorShift={meta_con['prior_shift_delta']:+.4f} | MeanPred={100*p_con_v21.mean():.1f}%")
    print(f"  Stage 1  (@{s1_con_b['prob_thresh']:.2f})  : AUC={roc_auc_score(y_con_te, p_con_s1):.3f} | Brier={brier_score_loss(y_con_te, p_con_s1):.4f} | CSI={m_con_s1['csi']:.3f} (FAR={m_con_s1['far']:.3f})")
    print(f"  Stage 2v1(@{s2v1_con_b['prob_thresh']:.2f})  : AUC={roc_auc_score(y_con_te, p_con_v1):.3f} | Brier={brier_score_loss(y_con_te, p_con_v1):.4f} | CSI={m_con_v1['csi']:.3f} (FAR={m_con_v1['far']:.3f})")
    print(f"  Stage 2.1(@{b_con['prob_thresh']:.2f})  : AUC={auc_con_21:.3f} | Brier={br_con_21:.4f} | BSS={bss_con_21:+.3f} | CSI={m_con_21['csi']:.3f} (POD={m_con_21['pod']:.3f}, FAR={m_con_21['far']:.3f})")
    print(f"  PROACTIVE_INITIAL : AUC {roc_auc_score(y_con_te[m_pro], p_con_v1[m_pro]):.3f}->{roc_auc_score(y_con_te[m_pro], p_con_v21[m_pro]):.3f} | CSI {pro_con_v1['csi']:.3f}->{pro_con_21['csi']:.3f} | FAR {100*pro_con_v1['far']:.1f}%->{100*pro_con_21['far']:.1f}%")
    print("  Reliability S2v2.1: " + " | ".join(f"{b['bin']}: {b['pred_pct']}%->{b['obs_pct']}% (n={b['n']})" for b in rel_con))
    dom_con_rep = print_domain_3way("Con+FFE", dom_te, roles_te, y_con_te, p_con_s1, s1_con_b["prob_thresh"], p_con_v1, s2v1_con_b["prob_thresh"], p_con_v21, b_con["prob_thresh"])

    # --- Print Tier 3 (Dedicated FFE) ---
    auc_ffe = round(float(roc_auc_score(y_ffe_te, p_ffe_v21)), 3)
    ap_ffe = round(float(average_precision_score(y_ffe_te, p_ffe_v21)), 3)
    br_ffe = round(float(brier_score_loss(y_ffe_te, p_ffe_v21)), 4)
    bss_ffe = round(1.0 - br_ffe / float(brier_score_loss(y_ffe_te, np.full_like(p_ffe_v21, y_ffe_dev.mean()))), 3)
    m_ffe_21 = score_binary(p_ffe_v21 >= b_ffe["prob_thresh"], y_ffe_te)
    ord_idx = np.argsort(-p_ffe_v21)
    cap5 = 100.0 * float(y_ffe_te[ord_idx[:max(1, int(round(0.05 * len(y_ffe_te))))]].sum()) / max(1, int(y_ffe_te.sum()))
    cap10 = 100.0 * float(y_ffe_te[ord_idx[:max(1, int(round(0.10 * len(y_ffe_te))))]].sum()) / max(1, int(y_ffe_te.sum()))
    rel_ffe = reliability_bins(p_ffe_v21, y_ffe_te, [(0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 1.01)])

    print(f"\n================ TIER 3: DEDICATED FFE v2.1 (2025-2026 Holdout | N={len(y_ffe_te)} | Obs={100*y_ffe_te.mean():.2f}%) ================")
    print(f"  Stack / Shift     : Blend={meta_ffe['blend_share']} | 2024 PriorShift={meta_ffe['prior_shift_delta']:+.4f} | MeanPred={100*p_ffe_v21.mean():.2f}%")
    print(f"  Stage 2.1 FFE     : ROC-AUC={auc_ffe:.3f} | PR-AUC={ap_ffe:.3f} | Brier={br_ffe:.4f} | BSS={bss_ffe:+.3f}")
    print(f"  Operating Alert   : @{b_ffe['prob_thresh']:.2f} -> CSI={m_ffe_21['csi']:.3f} (POD={m_ffe_21['pod']:.3f}, FAR={m_ffe_21['far']:.3f}, Hits={m_ffe_21['hits']}/{int(y_ffe_te.sum())})")
    print(f"  Extreme Triage    : Top-5% MPDs capture {cap5:.1f}% of FFEs | Top-10% capture {cap10:.1f}%")
    print("  Reliability FFE   : " + " | ".join(f"{b['bin']}: {b['pred_pct']}%->{b['obs_pct']}% (n={b['n']})" for b in rel_ffe))

    rep = {
        "schema": "stage2_v2.1_stacked_core_hydro_mle2024",
        "any_ffw": {"auc": auc_any_21, "brier": br_any_21, "bss": bss_any_21, "thresh": b_any["prob_thresh"], "blend": meta_any["blend_share"], **m_any_21, "domains": dom_any_rep},
        "con_ffe": {"auc": auc_con_21, "brier": br_con_21, "bss": bss_con_21, "thresh": b_con["prob_thresh"], "blend": meta_con["blend_share"], **m_con_21, "domains": dom_con_rep},
        "ffe": {"auc": auc_ffe, "pr_auc": ap_ffe, "brier": br_ffe, "bss": bss_ffe, "thresh": b_ffe["prob_thresh"], "blend": meta_ffe["blend_share"], **m_ffe_21, "top5_capture_pct": round(cap5, 1), "top10_capture_pct": round(cap10, 1)},
    }
    out_json = BENCH_DIR / "stage2_v2_3tier_benchmark_2025_2026.json"
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved coherent Stage 2 v2.1 3-tier models to {MODEL_DIR}/ and report to {out_json}")


if __name__ == "__main__":
    main()
