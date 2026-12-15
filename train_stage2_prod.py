"""
train_stage2_prod.py (Phase B — Full 11-Year 2016-2026 Production Refit)
Refits the verified Stage 2 v2.1 Dual-Stream Stacked (Core + Pruned Hydrology)
3-tier coherent suite on 100% of the 11-year v5 archive for live metwatch_web.py operations:
  1. Any-FFW  : 2016-2026 (12,427 MPDs), expanding OOF CV 2019-2026, anchored to 2025-2026 OOF
  2. FFE      : 2016-2026 (12,427 MPDs / 411 FFEs), expanding OOF CV 2019-2026, anchored 2025-2026
  3. Con+FFE  : 2021-2026 IBW (7,699 MPDs, +60.6%), 6-yr LOYO OOF + causal 11-yr transfer logits

Saves deployable bundles to models/stage2_prod_{any_ffw,con_ffe,ffe}.joblib and writes
benchmark_results/stage2_prod_2016_2026_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from train_stage1_ml import (
    BENCH_DIR,
    DOMAINS,
    MODEL_DIR,
    best_csi_thresh,
    build_features as build_stage1_features,
    score_binary,
)
from train_stage2_ml import load_merged_stage2_df
from train_stage2_opt import (
    SEEDS,
    _fit_seed_ensemble,
    _logit,
    _sigmoid,
    _tune_stream_oof,
    build_stage2_v2_features,
    fit_domain_ref_stats,
    predict_stage2_v2_suite,
    predict_v2_bundle,
    reliability_bins,
    solve_prior_shift,
)


def train_prod_stacked(
    task_name: str,
    X_core: pd.DataFrame,
    X_hydro: pd.DataFrame,
    y: np.ndarray,
    yrs: np.ndarray,
    oof_folds: List[Tuple[np.ndarray, np.ndarray, int]],
    core_grid: List[Dict[str, Any]],
    hydro_grid: List[Dict[str, Any]],
    dom_stats: Dict[str, Dict[str, float]],
    thresh_grid: np.ndarray,
    out_path: Path,
    anchor_years: Tuple[int, ...] = (2025, 2026),
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    cfg_c, oof_c = _tune_stream_oof(X_core, y, oof_folds, core_grid)
    cfg_h, oof_h = _tune_stream_oof(X_hydro, y, oof_folds, hydro_grid)

    vm = (~np.isnan(oof_c)) & (~np.isnan(oof_h))
    meta_X_oof = np.column_stack([_logit(oof_c[vm]), _logit(oof_h[vm])])

    meta_cal = LogisticRegression(alpha=1.0)
    meta_cal.fit(meta_X_oof, y[vm])

    meta_p_all = np.full(len(y), np.nan, dtype=float)
    meta_p_all[vm] = meta_cal.predict_proba(meta_X_oof)[:, 1]

    # Exact 1-parameter MLE prior-shift anchored on full 2025-2026 OOF (N=2,906 modern posture)
    m_anc = vm & np.isin(yrs, anchor_years)
    delta = solve_prior_shift(_logit(meta_p_all[m_anc]), float(y[m_anc].mean()))

    oof_cal_p = np.full(len(y), np.nan, dtype=float)
    oof_cal_p[vm] = np.clip(_sigmoid(_logit(meta_p_all[vm]) + delta), 1e-6, 1.0 - 1e-6)
    t_opt, anc_m = best_csi_thresh(oof_cal_p[m_anc], y[m_anc], thresh_grid)

    # Final 5-seed ensembles trained on 100% of available historical years
    core_models = _fit_seed_ensemble(X_core, y, cfg_c, seeds=SEEDS)
    hydro_models = _fit_seed_ensemble(X_hydro, y, cfg_h, seeds=SEEDS)

    hydro_cols = list(X_hydro.columns)
    gains = np.mean([m.booster_.feature_importance(importance_type="gain") for m in hydro_models], axis=0)
    g_tot = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
    imp_pct = pd.Series(100.0 * gains / g_tot, index=hydro_cols).sort_values(ascending=False)
    top_gain = {k: round(float(v), 1) for k, v in imp_pct.head(10).items()}

    w_c, w_h = float(meta_cal.coef_[0, 0]), float(meta_cal.coef_[0, 1])
    w_sum = max(1e-6, abs(w_c) + abs(w_h))
    blend_share = {"core_pct": round(100.0 * w_c / w_sum, 1), "hydro_pct": round(100.0 * w_h / w_sum, 1)}

    bundle = {
        "task": task_name,
        "schema_version": "stage2_prod_2016_2026_stacked_v2.1",
        "core_estimators": core_models,
        "hydro_estimators": hydro_models,
        "core_cols": list(X_core.columns),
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
        "oof_all_summary": {
            "n_oof": int(vm.sum()),
            "oof_auc": round(float(roc_auc_score(y[vm], oof_cal_p[vm])), 3),
            "oof_brier": round(float(brier_score_loss(y[vm], oof_cal_p[vm])), 4),
        },
        "oof_2025_2026_summary": {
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
        "oof_2025_2026": bundle["oof_2025_2026_summary"],
        "top_gain_pct": top_gain,
        "parity_diff": max_diff,
    }


def main() -> None:
    df = load_merged_stage2_df()
    yrs = df["year"].astype(int).to_numpy()
    dom_stats = fit_domain_ref_stats(df)

    X_core_all, core_cols = build_stage1_features(df)
    X_hydro_all, hydro_cols = build_stage2_v2_features(df, dom_stats)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Phase B Production Refit: Full 11-Year Archive N={len(df)} ({yrs.min()}-{yrs.max()}) | Core={len(core_cols)} | Hydro={len(hydro_cols)}")

    exp_folds = [(yrs < yr, yrs == yr, yr) for yr in range(2019, 2027)]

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

    # 1. Full 11-Year Any-FFW (12,427 MPDs)
    y_any = pd.to_numeric(df["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    b_any, oof_any, oof_l_any, m_any = train_prod_stacked(
        "Stage2Prod_AnyFFW_2016_2026", X_core_all, X_hydro_all, y_any, yrs,
        exp_folds, core_grid_any, hydro_grid_any, dom_stats,
        np.linspace(0.25, 0.65, 41), MODEL_DIR / "stage2_prod_any_ffw.joblib",
    )

    # 2. Full 11-Year Dedicated FFE (411 FFEs)
    y_ffe = (df["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()
    b_ffe, oof_ffe, oof_l_ffe, m_ffe = train_prod_stacked(
        "Stage2Prod_FFE_2016_2026", X_core_all, X_hydro_all, y_ffe, yrs,
        exp_folds, core_grid_ffe, hydro_grid_ffe, dom_stats,
        np.linspace(0.08, 0.45, 38), MODEL_DIR / "stage2_prod_ffe.joblib",
    )

    # 3. Full 6-Year IBW Con+FFE (2021-2026, 7,699 MPDs) + Causal 11-Year Transfer Logits
    m_ibw = yrs >= 2021
    df_ibw = df.loc[m_ibw].copy().reset_index(drop=True)
    yrs_ibw = df_ibw["year"].astype(int).to_numpy()
    y_con = df_ibw["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()

    X_core_ibw, _ = build_stage1_features(df_ibw)
    X_hydro_ibw, _ = build_stage2_v2_features(
        df_ibw,
        dom_stats,
        xfer_logits={"xfer_any_logit": oof_l_any[m_ibw], "xfer_ffe_logit": oof_l_ffe[m_ibw]},
    )
    ibw_folds = [(yrs_ibw != yr, yrs_ibw == yr, yr) for yr in range(2021, 2027)]
    b_con, oof_con, _, m_con = train_prod_stacked(
        "Stage2Prod_ConFFE_2021_2026_Xfer11y", X_core_ibw, X_hydro_ibw, y_con, yrs_ibw,
        ibw_folds, core_grid_con, hydro_grid_con, dom_stats,
        np.linspace(0.22, 0.58, 37), MODEL_DIR / "stage2_prod_con_ffe.joblib",
    )

    # Verify end-to-end 3-tier coherent suite round-trip on sample rows
    prod_bundles = {
        "any_ffw": joblib.load(MODEL_DIR / "stage2_prod_any_ffw.joblib"),
        "con_ffe": joblib.load(MODEL_DIR / "stage2_prod_con_ffe.joblib"),
        "ffe":     joblib.load(MODEL_DIR / "stage2_prod_ffe.joblib"),
    }
    chk = predict_stage2_v2_suite(df.tail(50).reset_index(drop=True), prod_bundles)
    assert bool(np.all(chk["any_ffw"] >= chk["con_ffe"] - 1e-12)) and bool(np.all(chk["con_ffe"] >= chk["ffe"] - 1e-12))

    # Print clean production OOF audit (2025-2026 OOF reliability & Southern Plains Con+FFE)
    m_2526 = yrs >= 2025
    m_2526_ibw = yrs_ibw >= 2025
    rel_any = reliability_bins(oof_any[m_2526], y_any[m_2526], [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)])
    rel_con = reliability_bins(oof_con[m_2526_ibw], y_con[m_2526_ibw], [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)])
    rel_ffe = reliability_bins(oof_ffe[m_2526], y_ffe[m_2526], [(0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 1.01)])

    sp_m = (df_ibw["ufvs_domain"] == "Southern Plains").to_numpy() & m_2526_ibw
    sp_con = score_binary(oof_con[sp_m] >= b_con["prob_thresh"], y_con[sp_m])
    sp_auc = round(float(roc_auc_score(y_con[sp_m], oof_con[sp_m])), 3)

    print("\n================ PRODUCTION SUITE SAVED & RELOAD-VERIFIED (2016-2026) ================")
    for lbl, b, meta, rel in [
        ("Tier 1 Any-FFW (2016-2026 | N=12,427)", b_any, m_any, rel_any),
        ("Tier 2 Con+FFE (2021-2026 | N= 7,699)", b_con, m_con, rel_con),
        ("Tier 3 FFE     (2016-2026 | 411 FFEs)", b_ffe, m_ffe, rel_ffe),
    ]:
        s = meta["oof_2025_2026"]
        print(f"\n  [{lbl}]")
        print(f"    Blend={meta['blend_share']} | 25-26 Shift={meta['prior_shift_delta']:+.4f} | OpThresh={b['prob_thresh']:.2f} | Parity={meta['parity_diff']:.1e}")
        print(f"    2025-26 OOF: AUC={s['auc']:.3f} | PR-AUC={s['pr_auc']:.3f} | Brier={s['brier']:.4f} | CSI={s['csi']:.3f} (POD={s['pod']:.3f}, FAR={s['far']:.3f}) | Pred={s['mean_pred_pct']}% vs Obs={s['obs_pct']}%")
        print("    Reliability: " + " | ".join(f"{r['bin']}: {r['pred_pct']}%->{r['obs_pct']}% (n={r['n']})" for r in rel))
        print(f"    Top-6 Gain : {dict(list(meta['top_gain_pct'].items())[:6])}")

    print(f"\n  Southern Plains Con+FFE (6-Yr IBW OOF on 2025-2026, N={int(sp_m.sum())}): AUC={sp_auc:.3f} | CSI={sp_con['csi']:.3f} (POD={sp_con['pod']:.3f}, FAR={sp_con['far']:.3f})")

    out_json = BENCH_DIR / "stage2_prod_2016_2026_summary.json"
    out_json.write_text(
        json.dumps(
            {"any_ffw": m_any, "con_ffe": m_con, "ffe": m_ffe, "sp_con_2526_oof": {"auc": sp_auc, **sp_con}},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved production models to models/stage2_prod_*.joblib and summary to {out_json}")


if __name__ == "__main__":
    main()
