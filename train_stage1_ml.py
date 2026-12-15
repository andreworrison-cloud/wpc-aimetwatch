"""
train_stage1_ml.py (v2 — Clean Hydrologic-Sensitivity Stage 1 Baseline)
Trains objective, Platt-calibrated LightGBM classifiers on the 11-year (2016-2026) v5 archive
WITHOUT human MPD wording (ff_tag excluded) and benchmarks strictly out-of-sample on 2025-2026:
  1. Any-FFW (2016-2026: train 2016-2023, calibrate 2024, test 2025-2026)
  2. High-Impact Con+FFE (2021-2026 clean IBW era: train 2021-2023, calibrate 2024, test 2025-2026)

Benchmarks against UFVS-domain-specific 3-hr PARDIG thresholds (fit <=2024), reports Brier Skill Score,
5-bin reliability calibration, Gain feature importance, and PROACTIVE_INITIAL holdout skill.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

BENCH_DIR = Path("benchmark_results")
MODEL_DIR = Path("models")
DOMAINS = [
    "West Coast", "Southwest", "Interior Mountain West",
    "Northern Plains", "Southern Plains", "Southeast", "Northeast", "Other / OCONUS",
]

NUM_BASE_COLS = [
    "duration_hr",
    "centroid_lat",
    "centroid_lon",
    "pardig_peak_1hr_in",
    "pardig_peak_3hr_in",
    "pardig_total_max_in",
    "pardig_total_mean_in",
    "pardig_frac_ge_1in_pct",
    "pardig_frac_ge_2in_pct",
    "ffw_preexisting_count",
    "ffw_prior_3h_count",
]


def load_archive_df() -> pd.DataFrame:
    frames = [pd.read_csv(fp, low_memory=False) for fp in sorted(BENCH_DIR.glob("mpd_benchmark_full_*.csv"))]
    if not frames:
        raise RuntimeError("No mpd_benchmark_full_*.csv files found in benchmark_results/")
    out = pd.concat(frames, ignore_index=True)
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    return out


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Pure pre-issue + hydrologic rainfall features (no human ff_tag leakage)."""
    d = pd.DataFrame(index=df.index)
    for col in NUM_BASE_COLS:
        d[col] = pd.to_numeric(df.get(col), errors="coerce")

    p1 = d["pardig_peak_1hr_in"].clip(lower=0.0)
    p3 = d["pardig_peak_3hr_in"].clip(lower=0.0)
    tmax = d["pardig_total_max_in"].clip(lower=0.0)
    tmean = d["pardig_total_mean_in"].clip(lower=0.0)
    f1 = d["pardig_frac_ge_1in_pct"].clip(lower=0.0, upper=100.0)
    f2 = d["pardig_frac_ge_2in_pct"].clip(lower=0.0, upper=100.0)

    d["log_p1"] = np.log1p(p1)
    d["log_p3"] = np.log1p(p3)
    d["log_tmax"] = np.log1p(tmax)
    d["ratio_1h_3h"] = np.where(p3 > 0.05, p1 / np.maximum(p3, 0.05), 0.0)
    d["ratio_max_mean"] = np.where(tmean > 0.02, tmax / np.maximum(tmean, 0.02), 1.0)
    d["tail_beyond_3h"] = (tmax - p3).clip(lower=0.0)
    d["area_1_to_2_ratio"] = np.where(f1 > 0.1, f2 / np.maximum(f1, 0.1), 0.0)
    d["is_warm"] = (df["season"].astype(str).str.upper() == "WARM").astype(float)
    d["has_preexisting_ffw"] = (d["ffw_preexisting_count"].fillna(0.0) > 0).astype(float)
    d["has_prior_3h_ffw"] = (d["ffw_prior_3h_count"].fillna(0.0) > 0).astype(float)

    dt_s = pd.to_datetime(df.get("issue_utc"), utc=True, errors="coerce")
    hr_arr = (dt_s.dt.hour.fillna(12) + dt_s.dt.minute.fillna(0) / 60.0).to_numpy(dtype=float)
    d["hr_sin"] = np.sin(2.0 * math.pi * hr_arr / 24.0)
    d["hr_cos"] = np.cos(2.0 * math.pi * hr_arr / 24.0)

    dom_s = df["ufvs_domain"].fillna("Other / OCONUS").astype(str)
    for dom in DOMAINS:
        key = "dom_" + dom.lower().replace(" ", "_").replace("/", "")
        d[key] = (dom_s == dom).astype(float)

    feat_cols = list(d.columns)
    d[feat_cols] = d[feat_cols].fillna(0.0)
    return d, feat_cols


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def predict_bundle_proba(bundle: Dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    raw = bundle["estimator"].predict_proba(X[bundle["feature_cols"]])[:, 1]
    return bundle["calibrator"].predict_proba(_logit(raw))[:, 1]


def score_binary(pred: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    hits = int(np.sum(pred & (y == 1)))
    fa = int(np.sum(pred & (y == 0)))
    miss = int(np.sum((~pred) & (y == 1)))
    denom = hits + fa + miss
    csi = hits / denom if denom > 0 else 0.0
    pod = hits / (hits + miss) if (hits + miss) > 0 else 0.0
    far = fa / (hits + fa) if (hits + fa) > 0 else 0.0
    return {"csi": round(csi, 3), "pod": round(pod, 3), "far": round(far, 3), "hits": hits, "fa": fa, "miss": miss}


def best_csi_thresh(scores: np.ndarray, y: np.ndarray, grid: np.ndarray) -> Tuple[float, Dict[str, Any]]:
    best_t, best_m = float(grid[0]), {"csi": -1.0, "pod": 0.0, "far": 1.0, "hits": 0, "fa": 0, "miss": 0}
    for t in grid:
        m = score_binary(scores >= t, y)
        if m["csi"] > best_m["csi"]:
            best_t, best_m = round(float(t), 3), m
    return best_t, best_m


def fit_domain_3h_thresholds(sub_df: pd.DataFrame, y: np.ndarray, fit_mask: np.ndarray) -> Tuple[Dict[str, float], float]:
    grid = np.arange(0.50, 4.00, 0.25)
    p3_fit = pd.to_numeric(sub_df.loc[fit_mask, "pardig_peak_3hr_in"], errors="coerce").fillna(0.0).to_numpy()
    y_fit = y[fit_mask]
    glob_t, _ = best_csi_thresh(p3_fit, y_fit, grid)
    dom_fit = sub_df.loc[fit_mask, "ufvs_domain"].fillna("Other / OCONUS").astype(str).to_numpy()
    dom_t: Dict[str, float] = {}
    for dom in DOMAINS:
        dm = dom_fit == dom
        if int(dm.sum()) >= 25 and int(y_fit[dm].sum()) >= 5:
            dom_t[dom], _ = best_csi_thresh(p3_fit[dm], y_fit[dm], grid)
        else:
            dom_t[dom] = glob_t
    return dom_t, glob_t


def train_and_eval_task(
    name: str,
    sub_df: pd.DataFrame,
    y_all: np.ndarray,
    X_all: pd.DataFrame,
    feat_cols: List[str],
    train_max_yr: int,
    cal_yr: int,
    test_min_yr: int,
    out_path: Path,
) -> Dict[str, Any]:
    yrs = sub_df["year"].astype(int).to_numpy()
    m_tr = yrs <= train_max_yr
    m_ca = yrs == cal_yr
    m_te = yrs >= test_min_yr
    m_dev = yrs <= cal_yr

    X_tr, y_tr = X_all.loc[m_tr], y_all[m_tr]
    X_ca, y_ca = X_all.loc[m_ca], y_all[m_ca]
    X_te, y_te = X_all.loc[m_te], y_all[m_te]

    est = lgb.LGBMClassifier(
        n_estimators=260,
        learning_rate=0.03,
        num_leaves=23,
        min_child_samples=35,
        subsample_for_bin=10000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    est.fit(X_tr, y_tr)

    # Smooth 2-parameter Platt calibration on held-out calibration year (2024)
    ca_raw = est.predict_proba(X_ca)[:, 1]
    cal = LogisticRegression(C=10.0)
    cal.fit(_logit(ca_raw), y_ca)
    p_ca = cal.predict_proba(_logit(ca_raw))[:, 1]
    p_te = cal.predict_proba(_logit(est.predict_proba(X_te)[:, 1]))[:, 1]

    # Pick operating probability threshold on 2024 calibration fold; evaluate on 2025-2026
    t_ml, _ = best_csi_thresh(p_ca, y_ca, np.linspace(0.15, 0.85, 71))
    ml_te_m = score_binary(p_te >= t_ml, y_te)

    # Fair domain-specific 3-hr PARDIG baseline (fit on <=2024, tested on 2025-2026)
    dom_thresh, glob_t = fit_domain_3h_thresholds(sub_df, y_all, m_dev)
    p3_te = pd.to_numeric(sub_df.loc[m_te, "pardig_peak_3hr_in"], errors="coerce").fillna(0.0).to_numpy()
    dom_te = sub_df.loc[m_te, "ufvs_domain"].fillna("Other / OCONUS").astype(str).to_numpy()
    t_vec = np.array([dom_thresh.get(d, glob_t) for d in dom_te], dtype=float)
    dom_base_m = score_binary(p3_te >= t_vec, y_te)

    # Probabilistic metrics (AUC, Brier, Brier Skill Score vs train climatology)
    auc = round(float(roc_auc_score(y_te, p_te)), 3)
    brier = round(float(brier_score_loss(y_te, p_te)), 4)
    brier_clim = float(brier_score_loss(y_te, np.full_like(p_te, float(y_tr.mean()))))
    bss = round(1.0 - (brier / brier_clim), 3) if brier_clim > 0 else 0.0
    ll = round(float(log_loss(y_te, np.clip(p_te, 1e-6, 1.0 - 1e-6))), 4)

    # PROACTIVE_INITIAL holdout subset (strictly no pre-existing FFW)
    roles_te = sub_df.loc[m_te, "mpd_event_role"].fillna("").astype(str).to_numpy()
    m_pro = roles_te == "PROACTIVE_INITIAL"
    pro_summary = {}
    if int(m_pro.sum()) >= 20 and len(np.unique(y_te[m_pro])) == 2:
        pro_auc = round(float(roc_auc_score(y_te[m_pro], p_te[m_pro])), 3)
        pro_ml = score_binary(p_te[m_pro] >= t_ml, y_te[m_pro])
        pro_base = score_binary(p3_te[m_pro] >= t_vec[m_pro], y_te[m_pro])
        pro_summary = {
            "n": int(m_pro.sum()),
            "pos_pct": round(100.0 * float(y_te[m_pro].mean()), 1),
            "roc_auc": pro_auc,
            "ml": pro_ml,
            "domain_3h_base": pro_base,
            "dcsi": round(pro_ml["csi"] - pro_base["csi"], 3),
        }

    # Reliability bins (5 quintile probability buckets)
    rel_bins = []
    for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        bm = (p_te >= lo) & (p_te < hi)
        if int(bm.sum()) > 0:
            rel_bins.append({
                "bin": f"{int(lo*100)}-{min(100, int(hi*100))}%",
                "n": int(bm.sum()),
                "pred_pct": round(100.0 * float(p_te[bm].mean()), 1),
                "obs_pct": round(100.0 * float(y_te[bm].mean()), 1),
            })

    # % Information Gain feature importance
    gains = est.booster_.feature_importance(importance_type="gain")
    g_tot = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
    imp_pct = pd.Series(100.0 * gains / g_tot, index=feat_cols).sort_values(ascending=False)
    top_gain = {k: round(float(v), 1) for k, v in imp_pct.head(8).items()}

    # Save portable plain-dict bundle & immediately verify reload round-trip
    bundle = {
        "task": name,
        "schema_version": "stage1_v2_no_fftag_platt",
        "estimator": est,
        "calibrator": cal,
        "cal_type": "platt_logit",
        "feature_cols": feat_cols,
        "prob_thresh": t_ml,
        "train_years": [int(yrs[m_tr].min()), int(yrs[m_tr].max())],
        "cal_year": cal_yr,
        "test_years": [int(yrs[m_te].min()), int(yrs[m_te].max())],
        "metrics_2025_2026": {"roc_auc": auc, "brier": brier, "bss": bss, "log_loss": ll, "ml": ml_te_m},
    }
    joblib.dump(bundle, out_path)
    reloaded = joblib.load(out_path)
    max_diff = float(np.max(np.abs(predict_bundle_proba(reloaded, X_te.iloc[:25]) - p_te[:25])))
    assert max_diff < 1e-12, f"Reload parity failed: max_diff={max_diff}"

    print(f"\n=== [{name}] Out-of-Sample Test ({test_min_yr}-2026 | N={len(y_te)} | Pos={int(y_te.sum())} [{100*y_te.mean():.1f}%]) ===")
    print(f"  Calibrated LightGBM (Platt) : ROC-AUC={auc:.3f} | Brier={brier:.4f} | BSS={bss:+.3f} | LogLoss={ll:.4f}")
    print(f"  Domain 3-Hr PARDIG Baseline : CSI={dom_base_m['csi']:.3f} (POD={dom_base_m['pod']:.3f}, FAR={dom_base_m['far']:.3f})")
    print(f"  Stage-1 ML (no ff_tag @{t_ml:.2f}): CSI={ml_te_m['csi']:.3f} (POD={ml_te_m['pod']:.3f}, FAR={ml_te_m['far']:.3f}) [dCSI={ml_te_m['csi'] - dom_base_m['csi']:+.3f}]")
    if pro_summary:
        print(
            f"  PROACTIVE_INITIAL Subset    : N={pro_summary['n']} ({pro_summary['pos_pct']}% pos) | "
            f"AUC={pro_summary['roc_auc']:.3f} | ML CSI={pro_summary['ml']['csi']:.3f} vs 3h-Dom={pro_summary['domain_3h_base']['csi']:.3f} "
            f"[{pro_summary['dcsi']:+.3f}]"
        )
    print("  Reliability (Pred -> Obs)   : " + " | ".join(f"{b['bin']}: {b['pred_pct']}%->{b['obs_pct']}% (n={b['n']})" for b in rel_bins))
    print(f"  Top-8 Gain Share (%)        : {top_gain}")
    print(f"  Saved & Reload-Verified     : {out_path} (parity diff={max_diff:.1e})")

    return {
        "task": name,
        "test_n": int(len(y_te)),
        "test_pos": int(y_te.sum()),
        "roc_auc": auc,
        "brier": brier,
        "bss": bss,
        "log_loss": ll,
        "domain_3h_baseline": dom_base_m,
        "domain_3h_thresholds": dom_thresh,
        "stage1_ml": {"prob_thresh": t_ml, **ml_te_m},
        "csi_delta": round(ml_te_m["csi"] - dom_base_m["csi"], 3),
        "proactive_initial": pro_summary,
        "reliability_bins": rel_bins,
        "top_gain_pct": top_gain,
    }


def main() -> None:
    df = load_archive_df()
    valid_p = pd.to_numeric(df["pardig_peak_3hr_in"], errors="coerce").notna()
    df = df.loc[valid_p].copy().reset_index(drop=True)
    X_all, feat_cols = build_features(df)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1: Any-FFW (2016-2026)
    y_any = pd.to_numeric(df["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    res_any = train_and_eval_task(
        "Stage1_AnyFFW_2016_2026", df, y_any, X_all, feat_cols,
        train_max_yr=2023, cal_yr=2024, test_min_yr=2025,
        out_path=MODEL_DIR / "stage1_any_ffw_v5.joblib",
    )

    # Task 2: High-Impact Con+FFE (2021-2026 clean IBW era)
    ibw_mask = df["year"].astype(int) >= 2021
    df_ibw = df.loc[ibw_mask].copy().reset_index(drop=True)
    X_ibw, _ = build_features(df_ibw)
    y_hi = df_ibw["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    res_hi = train_and_eval_task(
        "Stage1_ConFFE_2021_2026_IBW", df_ibw, y_hi, X_ibw, feat_cols,
        train_max_yr=2023, cal_yr=2024, test_min_yr=2025,
        out_path=MODEL_DIR / "stage1_con_ffe_v5.joblib",
    )

    out_rep = BENCH_DIR / "stage1_ml_benchmark_2025_2026.json"
    out_rep.write_text(json.dumps({"any_ffw": res_any, "con_ffe": res_hi}, indent=2), encoding="utf-8")
    print(f"\nSaved complete Stage 1 benchmark report: {out_rep}")


if __name__ == "__main__":
    main()
