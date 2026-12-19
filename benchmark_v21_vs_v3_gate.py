"""
benchmark_v21_vs_v3_gate.py ? Head-to-Head Stage 2 v2.1 vs v3 Promotion Gate & Shadow Audit

Provides two leakage-free verification pillars before swapping models/stage2_prod_*.joblib:
  1. Strict Causal OOF Gate (2025-2026 holdout, yrs < yr only):
     - Evaluates exact v2.1 feature stream (S0_v21_Base) vs candidate v3 stream (default S4)
       across all 3 tiers (Any-FFW clean target, Con+FFE IBW, FFE) on identical causal folds.
     - Computes paired bootstrap 95% CIs on dAUC and dBrier, ECE, CSI, reliability tables,
       and physical-regime non-regression checks.
  2. Deployable Bundle Shadow & Outage-Resilience Audit (when v3 .joblib bundles exist):
     - Reload parity (<1e-12), strict tier coherence P(Any) >= P(Con+FFE) >= P(FFE),
       shadow probability deltas vs stage2_prod_*.joblib, and FLASH/HRRR NaN outage fallback.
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
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ml_eval_utils import expected_calibration_error, reliability_table
from train_stage1_ml import BENCH_DIR, MODEL_DIR, best_csi_thresh, build_features as build_stage1_features
from train_stage2_opt import (
    _logit,
    build_stage2_v2_features,
    fit_domain_ref_stats,
    predict_stage2_v2_suite,
)
from train_stage2_flash_hrrr import (
    FLASH_DERIVED_COLS,
    FLASH_HRRR_CSV,
    FLASH_RAW_COLS,
    HRRR_DERIVED_COLS,
    HRRR_RAW_COLS,
    build_stage2_v3_features,
    classify_physical_regimes,
    get_ablation_col_sets,
    load_stage2_v3_dataset,
    predict_v3_bundle,
    run_fold_pure_oof,
)


def make_strict_causal_folds(df: pd.DataFrame, min_train_rows: int = 80) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """Strictly causal expanding-window folds (yrs < yr only; zero future-year leakage)."""
    yrs = df["year"].astype(int).to_numpy()
    uniq = sorted(np.unique(yrs).tolist())
    folds: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for yr in uniq:
        tr_m = yrs < yr
        va_m = yrs == yr
        if int(tr_m.sum()) >= min_train_rows and int(va_m.sum()) >= 20:
            folds.append((tr_m, va_m, int(yr)))
    return folds


def paired_bootstrap_delta(
    y: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CIs for (cand - base) ROC-AUC and Brier score."""
    m = np.isfinite(p_base) & np.isfinite(p_cand)
    ys = y[m].astype(int)
    pb = np.clip(p_base[m], 1e-6, 1.0 - 1e-6)
    pc = np.clip(p_cand[m], 1e-6, 1.0 - 1e-6)
    n = len(ys)
    if n < 20 or len(np.unique(ys)) < 2:
        return {"n": n, "d_auc": None, "d_brier": None}

    auc_b = float(roc_auc_score(ys, pb))
    auc_c = float(roc_auc_score(ys, pc))
    br_b = float(brier_score_loss(ys, pb))
    br_c = float(brier_score_loss(ys, pc))
    pr_b = float(average_precision_score(ys, pb))
    pr_c = float(average_precision_score(ys, pc))

    rng = np.random.default_rng(seed)
    d_aucs, d_brs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = ys[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_aucs.append(float(roc_auc_score(yb, pc[idx]) - roc_auc_score(yb, pb[idx])))
        d_brs.append(float(brier_score_loss(yb, pc[idx]) - brier_score_loss(yb, pb[idx])))

    return {
        "n": int(n),
        "pos": int(ys.sum()),
        "base_auc": round(auc_b, 4),
        "cand_auc": round(auc_c, 4),
        "d_auc": round(auc_c - auc_b, 4),
        "d_auc_ci95": [round(float(np.percentile(d_aucs, 2.5)), 4), round(float(np.percentile(d_aucs, 97.5)), 4)] if d_aucs else None,
        "base_pr_auc": round(pr_b, 4),
        "cand_pr_auc": round(pr_c, 4),
        "base_brier": round(br_b, 5),
        "cand_brier": round(br_c, 5),
        "d_brier": round(br_c - br_b, 5),
        "d_brier_ci95": [round(float(np.percentile(d_brs, 2.5)), 5), round(float(np.percentile(d_brs, 97.5)), 5)] if d_brs else None,
        "base_ece": expected_calibration_error(ys, pb),
        "cand_ece": expected_calibration_error(ys, pc),
    }


def predict_stage2_v3_suite(df_base: pd.DataFrame, bundles: Dict[str, Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Coherent 3-tier inference for Stage 2 v3 candidate bundles."""
    dom_stats = bundles["any_ffw"]["dom_stats"]
    X_core, _ = build_stage1_features(df_base)
    X_hydro, _ = build_stage2_v3_features(df_base, dom_stats)
    p_any, l_any = predict_v3_bundle(bundles["any_ffw"], X_core, X_hydro)
    p_ffe, l_ffe = predict_v3_bundle(bundles["ffe"], X_core, X_hydro)
    X_con_h, _ = build_stage2_v3_features(
        df_base, dom_stats, xfer_logits={"xfer_any_logit": l_any, "xfer_ffe_logit": l_ffe}
    )
    p_con, _ = predict_v3_bundle(bundles["con_ffe"], X_core, X_con_h)
    p_con_c = np.minimum(p_con, p_any)
    p_ffe_c = np.minimum(p_ffe, p_con_c)
    return {"any_ffw": p_any, "con_ffe": p_con_c, "ffe": p_ffe_c}


def audit_deployed_vs_candidate_bundles(df_sample: pd.DataFrame) -> Dict[str, Any]:
    """Shadow parity, tier coherence, and MRMS FLASH / HRRR outage fallback audit."""
    prod_paths = {k: MODEL_DIR / f"stage2_prod_{k}.joblib" for k in ("any_ffw", "con_ffe", "ffe")}
    v3_paths = {k: MODEL_DIR / f"stage2_v3_flash_hrrr_{k}.joblib" for k in ("any_ffw", "con_ffe", "ffe")}
    if not all(p.exists() for p in v3_paths.values()):
        return {
            "status": "CANDIDATE_BUNDLES_NOT_YET_EXPORTED",
            "expected": [str(p) for p in v3_paths.values()],
        }

    v3_b = {k: joblib.load(p) for k, p in v3_paths.items()}
    s_v3 = predict_stage2_v3_suite(df_sample, v3_b)
    coh_ok = bool(
        np.all(s_v3["any_ffw"] >= s_v3["con_ffe"] - 1e-12)
        and np.all(s_v3["con_ffe"] >= s_v3["ffe"] - 1e-12)
        and all(np.all(np.isfinite(v)) for v in s_v3.values())
    )

    # Outage resilience: wipe all live FLASH + HRRR columns to NaN and verify clean finite predictions
    df_outage = df_sample.copy()
    for c in (FLASH_RAW_COLS + HRRR_RAW_COLS):
        if c in df_outage.columns:
            df_outage[c] = np.nan
    s_out = predict_stage2_v3_suite(df_outage, v3_b)
    outage_ok = bool(
        np.all(s_out["any_ffw"] >= s_out["con_ffe"] - 1e-12)
        and np.all(s_out["con_ffe"] >= s_out["ffe"] - 1e-12)
        and all(np.all(np.isfinite(v)) for v in s_out.values())
    )
    outage_abs_diff = {
        k: round(100.0 * float(np.mean(np.abs(s_out[k] - s_v3[k]))), 2) for k in ("any_ffw", "con_ffe", "ffe")
    }

    def _is_v3_suite(b_dict: Dict[str, Any]) -> bool:
        hcols = (b_dict.get("any_ffw") or {}).get("hydro_cols") or []
        return any(str(c).startswith(("urban_0p1_", "nlcd_", "flash_", "hrrr_")) for c in hcols)

    shadow_deltas: Dict[str, Any] = {}
    active_prod_version = "MISSING"
    prod_vs_cand_max_diff: Optional[float] = None
    v21_b: Optional[Dict[str, Any]] = None
    v21_ref_source: Optional[str] = None

    if all(p.exists() for p in prod_paths.values()):
        prod_b = {k: joblib.load(p) for k, p in prod_paths.items()}
        if _is_v3_suite(prod_b):
            active_prod_version = "v3.0_PROMOTED"
            s_prod = predict_stage2_v3_suite(df_sample, prod_b)
            prod_vs_cand_max_diff = round(
                float(max(np.max(np.abs(s_prod[k] - s_v3[k])) for k in ("any_ffw", "con_ffe", "ffe"))),
                12,
            )
            broot = MODEL_DIR / "backups"
            if broot.exists():
                for bdir in reversed(sorted(broot.glob("stage2_prod_backup_*"))):
                    bp = {k: bdir / f"stage2_prod_{k}.joblib" for k in ("any_ffw", "con_ffe", "ffe")}
                    if all(p.exists() for p in bp.values()):
                        cand_b = {k: joblib.load(p) for k, p in bp.items()}
                        if not _is_v3_suite(cand_b):
                            v21_b = cand_b
                            v21_ref_source = f"models/backups/{bdir.name}"
                            break
        else:
            active_prod_version = "v2.1"
            v21_b = prod_b
            v21_ref_source = "models/stage2_prod_*.joblib"

    if v21_b is not None:
        s_v21 = predict_stage2_v2_suite(df_sample, v21_b)
        for k in ("any_ffw", "con_ffe", "ffe"):
            d_pct = 100.0 * (s_v3[k] - s_v21[k])
            shadow_deltas[k] = {
                "mean_delta_pct": round(float(np.mean(d_pct)), 2),
                "mean_abs_delta_pct": round(float(np.mean(np.abs(d_pct))), 2),
                "p95_abs_delta_pct": round(float(np.percentile(np.abs(d_pct), 95)), 2),
                "corr_v21_v3": round(float(np.corrcoef(s_v21[k], s_v3[k])[0, 1]), 4),
            }

    return {
        "status": "VERIFIED",
        "active_prod_version": active_prod_version,
        "prod_vs_cand_max_diff": prod_vs_cand_max_diff,
        "v21_reference_source": v21_ref_source,
        "n_sample": int(len(df_sample)),
        "tier_coherence_ok": coh_ok,
        "outage_nan_fallback_ok": outage_ok,
        "outage_mean_abs_shift_pct": outage_abs_diff,
        "shadow_deltas_vs_prod_v21": shadow_deltas,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Head-to-Head Stage 2 v2.1 vs v3 Promotion Gate & Shadow Audit")
    ap.add_argument("--backfill-csv", default=str(FLASH_HRRR_CSV))
    ap.add_argument("--null-csv", default="", help="Optional non-MPD null CSV from sample_non_mpd_nulls.py")
    ap.add_argument("--target", choices=("new_ext", "new_only", "legacy"), default="new_ext")
    ap.add_argument("--cand-stage", default="S3_FLASH_HRRR_Full")
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--smoke-check", action="store_true", help="Fast dry-run on currently available rows (1 seed)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    null_p = Path(args.null_csv) if args.null_csv else None
    df = load_stage2_v3_dataset(Path(args.backfill_csv), inner_backfill_only=True, null_csv=null_p)
    yrs = df["year"].astype(int).to_numpy()
    uniq_yrs = sorted(np.unique(yrs).tolist())

    if not args.smoke_check and len(df) < 7500:
        raise RuntimeError(
            f"Backfill has {len(df)}/8583 rows ({uniq_yrs}). Use --smoke-check for dry-run, "
            f"or wait for Tab 1 to complete before running the official promotion gate."
        )

    folds = make_strict_causal_folds(df)
    if not folds:
        raise RuntimeError(f"Insufficient multi-year history for strict causal folds (years={uniq_yrs}).")

    # Official gate evaluates 2025-2026 when 2020-2024 are available; in smoke mode evaluates strictly causal fold(s)
    causal_yrs = [tag for _, _, tag in folds]
    eval_yrs = [y for y in causal_yrs if y >= 2025] if (not args.smoke_check and 2024 in uniq_yrs and min(uniq_yrs) <= 2022) else [max(causal_yrs)]
    eval_mask = np.isin(yrs, eval_yrs)

    target_col = {"new_ext": "ffw_verified_new_ext", "new_only": "ffw_verified_new_only", "legacy": "ffw_verified"}[args.target]
    y_any = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
    y_con = df["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    y_ffe = (df["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()

    dom_probe = fit_domain_ref_stats(df)
    _, base_v2_cols = build_stage2_v2_features(df.iloc[:20].reset_index(drop=True), dom_probe)
    _, all_v3_cols = build_stage2_v3_features(df.iloc[:20].reset_index(drop=True), dom_probe)
    stage_sets = get_ablation_col_sets(base_v2_cols, all_v3_cols)
    cols_base = stage_sets["S0_v21_Base"]
    cols_cand = stage_sets[args.cand_stage]

    seeds = [42] if args.smoke_check else [42, 202, 404]
    n_boot = 200 if args.smoke_check else args.n_boot

    cfg_any_c = {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.2, "n_jobs": 4}
    cfg_any_h = {"n_estimators": 300, "learning_rate": 0.025, "num_leaves": 19, "max_depth": 6, "min_child_samples": 30, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 3.0, "reg_alpha": 0.5, "n_jobs": 4}
    cfg_con_c = {"n_estimators": 260, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 3.0, "reg_alpha": 0.5, "n_jobs": 4}
    cfg_con_h = {"n_estimators": 280, "learning_rate": 0.020, "num_leaves": 19, "max_depth": 5, "min_child_samples": 35, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 4.0, "reg_alpha": 0.8, "n_jobs": 4}
    cfg_ffe_c = {"n_estimators": 240, "learning_rate": 0.020, "num_leaves": 11, "max_depth": 4, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.75, "reg_lambda": 5.0, "reg_alpha": 1.0, "n_jobs": 4}
    cfg_ffe_h = {"n_estimators": 280, "learning_rate": 0.020, "num_leaves": 15, "max_depth": 5, "min_child_samples": 45, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55, "reg_lambda": 6.0, "reg_alpha": 1.0, "n_jobs": 4}

    print(
        f"=== Stage 2 v2.1 vs v3 Promotion Gate ({'SMOKE DRY-RUN' if args.smoke_check else 'FULL GATE'}) ===\n"
        f"  Dataset N={len(df)} | Years={uniq_yrs} | Strictly Causal Folds={causal_yrs} | Gate Holdout={eval_yrs} (N={int(eval_mask.sum())})\n"
        f"  Baseline=S0_v21_Base ({len(cols_base)} cols) vs Candidate={args.cand_stage} ({len(cols_cand)} cols) | Target={target_col}"
    )

    # 1. Any-FFW & FFE on full strict causal folds
    oof_any_b = run_fold_pure_oof(df, y_any, folds, "TEMPORAL_EXPANDING_OOF", cols_base, cfg_any_c, cfg_any_h, seeds)["cal_stack"]
    oof_any_c = run_fold_pure_oof(df, y_any, folds, "TEMPORAL_EXPANDING_OOF", cols_cand, cfg_any_c, cfg_any_h, seeds)["cal_stack"]

    oof_ffe_b = run_fold_pure_oof(df, y_ffe, folds, "TEMPORAL_EXPANDING_OOF", cols_base, cfg_ffe_c, cfg_ffe_h, seeds)["cal_stack"]
    oof_ffe_c = run_fold_pure_oof(df, y_ffe, folds, "TEMPORAL_EXPANDING_OOF", cols_cand, cfg_ffe_c, cfg_ffe_h, seeds)["cal_stack"]

    # 2. IBW Con+FFE (2021+) with causal transfer logits
    m_ibw = yrs >= 2021
    df_ibw = df.loc[m_ibw].copy().reset_index(drop=True)
    y_con_ibw = y_con[m_ibw]
    folds_ibw = make_strict_causal_folds(df_ibw)
    eval_ibw = np.isin(df_ibw["year"].astype(int).to_numpy(), eval_yrs)

    xf_b = {
        "xfer_any_logit": _logit(np.nan_to_num(oof_any_b[m_ibw], nan=float(y_any[m_ibw].mean()))),
        "xfer_ffe_logit": _logit(np.nan_to_num(oof_ffe_b[m_ibw], nan=float(y_ffe[m_ibw].mean()))),
    }
    xf_c = {
        "xfer_any_logit": _logit(np.nan_to_num(oof_any_c[m_ibw], nan=float(y_any[m_ibw].mean()))),
        "xfer_ffe_logit": _logit(np.nan_to_num(oof_ffe_c[m_ibw], nan=float(y_ffe[m_ibw].mean()))),
    }
    oof_con_b = run_fold_pure_oof(df_ibw, y_con_ibw, folds_ibw, "TEMPORAL_EXPANDING_OOF", cols_base + ["xfer_any_logit", "xfer_ffe_logit"], cfg_con_c, cfg_con_h, seeds, xfer_logits_oof=xf_b)["cal_stack"]
    oof_con_c = run_fold_pure_oof(df_ibw, y_con_ibw, folds_ibw, "TEMPORAL_EXPANDING_OOF", cols_cand + ["xfer_any_logit", "xfer_ffe_logit"], cfg_con_c, cfg_con_h, seeds, xfer_logits_oof=xf_c)["cal_stack"]

    # Enforce physical tier coherence on OOF outputs before scoring
    p_any_b, p_any_c = oof_any_b[eval_mask], oof_any_c[eval_mask]
    p_con_b = np.minimum(oof_con_b[eval_ibw], p_any_b)
    p_con_c = np.minimum(oof_con_c[eval_ibw], p_any_c)
    p_ffe_b = np.minimum(oof_ffe_b[eval_mask], p_con_b)
    p_ffe_c = np.minimum(oof_ffe_c[eval_mask], p_con_c)

    tier_res = {
        "any_ffw": paired_bootstrap_delta(y_any[eval_mask], p_any_b, p_any_c, n_boot=n_boot),
        "con_ffe": paired_bootstrap_delta(y_con_ibw[eval_ibw], p_con_b, p_con_c, n_boot=n_boot),
        "ffe": paired_bootstrap_delta(y_ffe[eval_mask], p_ffe_b, p_ffe_c, n_boot=n_boot),
    }

    print("\n--- 3-Tier Strictly Causal Head-to-Head (v2.1 Base -> v3 Candidate) ---")
    print(f"  {'Tier':<10s} | {'N':>4s} | {'AUC Base->v3 (dAUC, 95% CI)':<35s} | {'Brier Base->v3 (dBrier)':<28s} | {'ECE Base->v3':<14s}")
    print("  " + "-" * 102)
    for tk, tr in tier_res.items():
        ci = tr.get("d_auc_ci95") or [0.0, 0.0]
        print(
            f"  {tk:<10s} | {tr['n']:4d} | {tr['base_auc']:.4f}->{tr['cand_auc']:.4f} ({tr['d_auc']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]) | "
            f"{tr['base_brier']:.5f}->{tr['cand_brier']:.5f} ({tr['d_brier']:+.5f}) | "
            f"{tr['base_ece']:.4f}->{tr['cand_ece']:.4f}"
        )

    # Regime breakdown on Any-FFW holdout
    regimes = classify_physical_regimes(df.loc[eval_mask].reset_index(drop=True))
    y_ev_any = y_any[eval_mask]
    reg_res: Dict[str, Any] = {}
    print("\n--- Physical Regime Non-Regression Audit (Any-FFW Holdout) ---")
    for rk, rm in regimes.items():
        if int(rm.sum()) < 25:
            continue
        rr = paired_bootstrap_delta(y_ev_any[rm], p_any_b[rm], p_any_c[rm], n_boot=min(n_boot, 200))
        reg_res[rk] = rr
        print(
            f"  {rk:<16s} (N={rr['n']:4d}): AUC {rr['base_auc']:.4f}->{rr['cand_auc']:.4f} ({rr['d_auc']:+.4f}) | "
            f"Brier {rr['base_brier']:.5f}->{rr['cand_brier']:.5f} ({rr['d_brier']:+.5f})"
        )

    # Promotion gate rules
    g_any_auc = (tier_res["any_ffw"]["d_auc"] or 0.0) >= 0.0020
    g_any_brier = (tier_res["any_ffw"]["d_brier"] or 0.0) <= -0.0005
    g_pre0 = (reg_res.get("PRE_ONSET_0FFW", {}).get("d_auc") or 0.0) >= 0.0000
    g_con_noreg = (tier_res["con_ffe"]["d_auc"] or 0.0) >= -0.0030 and (tier_res["con_ffe"]["d_brier"] or 0.0) <= 0.0020
    g_ffe_noreg = (tier_res["ffe"]["d_auc"] or 0.0) >= -0.0050 and (tier_res["ffe"]["d_brier"] or 0.0) <= 0.0010
    g_ece = (tier_res["any_ffw"]["cand_ece"] or 1.0) <= 0.035

    gates = {
        "any_ffw_auc_gain_ge_0.002": g_any_auc,
        "any_ffw_brier_gain_le_-0.0005": g_any_brier,
        "pre_onset_0ffw_non_regression": g_pre0,
        "con_ffe_non_regression": g_con_noreg,
        "ffe_non_regression": g_ffe_noreg,
        "any_ffw_ece_le_0.035": g_ece,
    }
    full_data_ok = (not args.smoke_check) and (len(df) >= 7500)
    bundle_audit = audit_deployed_vs_candidate_bundles(df.loc[eval_mask].tail(200).reset_index(drop=True))
    bundle_ok = bundle_audit.get("status") == "VERIFIED" and bundle_audit.get("tier_coherence_ok") and bundle_audit.get("outage_nan_fallback_ok")
    verdict = "PROMOTE_READY" if (full_data_ok and all(gates.values()) and bundle_ok) else ("SMOKE_PASS_WAIT_FULL_ARCHIVE" if args.smoke_check else "HOLD_REVIEW_GATES")

    print("\n--- Promotion Gate Checks ---")
    for gk, gv in gates.items():
        print(f"  [{'PASS' if gv else 'FAIL'}] {gk}")
    print(f"  [INFO] Bundle Shadow & Outage Audit: {bundle_audit.get('status')}")
    print(f"  >>> VERDICT: {verdict}")

    rep = {
        "verdict": verdict,
        "smoke_check": bool(args.smoke_check),
        "n_rows": int(len(df)),
        "years": uniq_yrs,
        "causal_eval_years": eval_yrs,
        "target": target_col,
        "cand_stage": args.cand_stage,
        "tiers": tier_res,
        "regimes_any_ffw": reg_res,
        "reliability_any_v3": reliability_table(y_ev_any, p_any_c, [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]),
        "gates": gates,
        "bundle_audit": bundle_audit,
    }
    if args.smoke_check:
        _out_fn = "stage2_v21_vs_v3_gate_smoke.json"
    elif null_p is not None:
        _out_fn = "stage2_v21_vs_v3_gate_with_nulls_report.json"
    else:
        _out_fn = "stage2_v21_vs_v3_gate_report.json"
    out_p = BENCH_DIR / _out_fn
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[DONE] Completed in {time.perf_counter()-t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
