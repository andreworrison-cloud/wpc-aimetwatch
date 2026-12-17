"""
audit_stage2_calibration.py -- Phase 3 Rare-Event Calibration, First-Onset & De-Biasing Audit
Runs read-only diagnostics on the 2016-2026 MPD archive and stage2_v2_*.joblib holdout models
(dev 2016-2024, locked blind test 2025-2026) without overwriting production models.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold

from ml_eval_utils import (
    BetaCalibrator,
    IsotonicCalibrator,
    full_prob_metrics,
    reliability_table,
)
from train_stage1_ml import BENCH_DIR, MODEL_DIR, build_features as build_stage1_features
from train_stage2_ml import load_merged_stage2_df
from train_stage2_opt import build_stage2_v2_features, predict_stage2_v2_suite


def main() -> None:
    df = load_merged_stage2_df()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)

    df_cal = df[df["year"] == 2024].copy().reset_index(drop=True)
    df_te = df[df["year"].isin([2025, 2026])].copy().reset_index(drop=True)
    df_dev = df[df["year"] <= 2024].copy().reset_index(drop=True)

    bundles = {
        "any_ffw": joblib.load(MODEL_DIR / "stage2_v2_any_ffw.joblib"),
        "con_ffe": joblib.load(MODEL_DIR / "stage2_v2_con_ffe.joblib"),
        "ffe": joblib.load(MODEL_DIR / "stage2_v2_ffe.joblib"),
    }

    suite_cal = predict_stage2_v2_suite(df_cal, bundles)
    suite_te = predict_stage2_v2_suite(df_te, bundles)

    targets = {
        "any_ffw": (
            pd.to_numeric(df_cal["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy(),
            pd.to_numeric(df_te["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy(),
            float(pd.to_numeric(df_dev["ffw_verified"], errors="coerce").fillna(0).mean()),
            [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)],
        ),
        "con_ffe": (
            df_cal["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy(),
            df_te["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy(),
            float(df_dev[df_dev["year"] >= 2021]["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).mean()),
            [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)],
        ),
        "ffe": (
            (df_cal["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy(),
            (df_te["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy(),
            float((df_dev["ffw_max_tier"] == "EMERGENCY").mean()),
            [(0.0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 1.01)],
        ),
    }

    report: Dict[str, Any] = {"holdout_n": int(len(df_te)), "calibration_shootout": {}, "first_onset_split": {}, "domain_composite_diagnostic": {}}

    print(f"=== 1. TAIL CALIBRATION SHOOTOUT (Fit on 2024 [N={len(df_cal)}] -> Blind Test 2025-2026 [N={len(df_te)}]) ===")
    for tk, (y_cal, y_te, ref_rate, bins) in targets.items():
        p_cal_base = suite_cal[tk]
        p_te_base = suite_te[tk]

        beta = BetaCalibrator().fit(p_cal_base, y_cal)
        iso = IsotonicCalibrator().fit(p_cal_base, y_cal)

        p_te_beta = beta.predict_proba(p_te_base)
        p_te_iso = iso.predict_proba(p_te_base)

        m_base = full_prob_metrics(y_te, p_te_base, ref_rate)
        m_beta = full_prob_metrics(y_te, p_te_beta, ref_rate)
        m_iso = full_prob_metrics(y_te, p_te_iso, ref_rate)
        report["calibration_shootout"][tk] = {
            "platt_priorshift": m_base,
            "beta_cal": m_beta,
            "isotonic_cal": m_iso,
            "reliability_platt": reliability_table(y_te, p_te_base, bins),
            "reliability_beta": reliability_table(y_te, p_te_beta, bins),
        }

        print(f"\n  [{tk.upper()}] Obs={m_base['obs_pct']}%")
        for name, m in [("Platt+PriorShift", m_base), ("Beta Calibration", m_beta), ("Isotonic Reg    ", m_iso)]:
            print(
                f"    {name}: Brier={m['brier']:.5f} | BSS={m['bss']:+.4f} | LogLoss={m['log_loss']:.5f} | "
                f"ECE={m['ece']:.4f} | Bias={m['bias_pct']:+.2f}% | AUC={m['roc_auc']:.4f}"
            )

    # 2. First-Onset (Preexisting FFW == 0) vs Ongoing Active FFW (>= 1)
    print("\n=== 2. PROACTIVE FIRST-ONSET (Preexisting FFW == 0) vs. ONGOING FFW (>= 1) [2025-2026 Holdout] ===")
    pre_te = pd.to_numeric(df_te["ffw_preexisting_count"], errors="coerce").fillna(0).to_numpy()
    for lbl, mask in [("FIRST_ONSET (pre=0)", pre_te == 0), ("ACTIVE_FFW (pre>=1)", pre_te >= 1)]:
        sub_rep = {}
        for tk, (_, y_te, ref_rate, _) in targets.items():
            m = full_prob_metrics(y_te[mask], suite_te[tk][mask], ref_rate)
            sub_rep[tk] = m
        report["first_onset_split"][lbl] = sub_rep
        print(
            f"  {lbl:20s} (N={int(mask.sum()):4d}): "
            f"Any AUC={sub_rep['any_ffw']['roc_auc']:.3f} (Obs={sub_rep['any_ffw']['obs_pct']:.1f}%, Pred={sub_rep['any_ffw']['pred_pct']:.1f}%) | "
            f"Con AUC={sub_rep['con_ffe']['roc_auc']:.3f} | FFE AUC={sub_rep['ffe']['roc_auc']:.3f} (PR-AUC={sub_rep['ffe']['pr_auc']:.3f})"
        )

    # 3. Composite Target De-Biasing Diagnostic (FFW vs. FFW OR Extreme PARDIG 3h Rainfall by CONUS Domain)
    print("\n=== 3. COMPOSITE TARGET DE-BIASING BY DOMAIN (FFW-Only vs. FFW OR >=p90 Regional 3h Rain) ===")
    dom_te = df_te["ufvs_domain"].fillna("Other / OCONUS").astype(str)
    p3_te = pd.to_numeric(df_te["pardig_peak_3hr_in"], errors="coerce").fillna(0.0).to_numpy()
    p3_dev = pd.to_numeric(df_dev["pardig_peak_3hr_in"], errors="coerce").fillna(0.0)
    dom_dev = df_dev["ufvs_domain"].fillna("Other / OCONUS").astype(str)
    dom_p90 = df_dev.assign(_p3=p3_dev, _d=dom_dev).groupby("_d")["_p3"].quantile(0.90).to_dict()
    y_any_te = targets["any_ffw"][1]
    y_extreme_rain = np.array([p3_te[i] >= float(dom_p90.get(dom_te.iloc[i], 3.0)) for i in range(len(df_te))], dtype=int)
    y_comp_te = np.maximum(y_any_te, y_extreme_rain)

    for dom_name in sorted(dom_te.unique()):
        dm = (dom_te == dom_name).to_numpy()
        if int(dm.sum()) < 25:
            continue
        obs_ffw = 100.0 * float(y_any_te[dm].mean())
        obs_comp = 100.0 * float(y_comp_te[dm].mean())
        unwarned_ext = 100.0 * float(((y_extreme_rain == 1) & (y_any_te == 0))[dm].mean())
        pred_any = 100.0 * float(suite_te["any_ffw"][dm].mean())
        auc_ffw = round(float(roc_auc_score(y_any_te[dm], suite_te["any_ffw"][dm])), 3)
        auc_comp = round(float(roc_auc_score(y_comp_te[dm], suite_te["any_ffw"][dm])), 3)
        report["domain_composite_diagnostic"][dom_name] = {
            "n": int(dm.sum()),
            "p90_3h_thresh_in": round(float(dom_p90.get(dom_name, 3.0)), 2),
            "pred_pct": round(pred_any, 1),
            "obs_ffw_pct": round(obs_ffw, 1),
            "obs_composite_pct": round(obs_comp, 1),
            "unwarned_extreme_rain_pct": round(unwarned_ext, 1),
            "auc_ffw": auc_ffw,
            "auc_composite": auc_comp,
        }
        print(
            f"  {dom_name:24s} (N={int(dm.sum()):3d}, p90={dom_p90.get(dom_name, 3.0):.2f}\"): "
            f"Pred={pred_any:4.1f}% | FFW={obs_ffw:4.1f}% | Comp={obs_comp:4.1f}% (UnwarnedExt={unwarned_ext:4.1f}%) | "
            f"AUC {auc_ffw:.3f}->{auc_comp:.3f}"
        )

    # 4. Year-Blocked CV vs Random-Split Leakage Check (fast single LGBM on 2016-2026 FFE target)
    print("\n=== 4. YEAR-BLOCKED CV vs. RANDOM-SPLIT LEAKAGE CHECK (2016-2026 FFE Target) ===")
    X_all, _ = build_stage1_features(df)
    y_ffe_all = (df["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()
    yrs_all = df["year"].to_numpy()
    cfg = dict(n_estimators=180, learning_rate=0.03, num_leaves=15, max_depth=5, min_child_samples=50, subsample=0.8, colsample_bytree=0.75, random_state=42, verbose=-1)

    oof_yr = np.zeros(len(df), dtype=float)
    for yr in sorted(np.unique(yrs_all)):
        tr, va = yrs_all != yr, yrs_all == yr
        m = lgb.LGBMClassifier(**cfg).fit(X_all.loc[tr], y_ffe_all[tr])
        oof_yr[va] = m.predict_proba(X_all.loc[va])[:, 1]

    oof_rnd = np.zeros(len(df), dtype=float)
    kf = KFold(n_splits=len(np.unique(yrs_all)), shuffle=True, random_state=42)
    for tr_idx, va_idx in kf.split(X_all):
        m = lgb.LGBMClassifier(**cfg).fit(X_all.iloc[tr_idx], y_ffe_all[tr_idx])
        oof_rnd[va_idx] = m.predict_proba(X_all.iloc[va_idx])[:, 1]

    yr_auc, rnd_auc = round(float(roc_auc_score(y_ffe_all, oof_yr)), 4), round(float(roc_auc_score(y_ffe_all, oof_rnd)), 4)
    yr_br, rnd_br = round(float(brier_score_loss(y_ffe_all, oof_yr)), 5), round(float(brier_score_loss(y_ffe_all, oof_rnd)), 5)
    report["cv_leakage_check"] = {
        "year_blocked_auc": yr_auc, "random_split_auc": rnd_auc,
        "year_blocked_brier": yr_br, "random_split_brier": rnd_br,
        "auc_inflation_from_random": round(rnd_auc - yr_auc, 4),
    }
    print(f"  Year-Blocked LOYO CV : AUC={yr_auc:.4f} | Brier={yr_br:.5f}")
    print(f"  Random 11-Fold CV    : AUC={rnd_auc:.4f} | Brier={rnd_br:.5f} (Leakage delta: {rnd_auc - yr_auc:+.4f} AUC)")

    out_path = BENCH_DIR / "stage2_calibration_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Wrote full Phase 3 audit report to {out_path}")


if __name__ == "__main__":
    main()
