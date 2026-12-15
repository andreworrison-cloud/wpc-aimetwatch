"""
train_stage2_ml.py
Stage 2 Hydrologic, Topographic & Basin-Memory ML Models (v5, 2016-2026).
Merges strictly pre-issue Stage 2 features (CPC 1d-30d antecedent rain + API,
ETOPO5 elevation/relief, polygon geometry, cyclic DOY, prior 24h/72h MPD overlap)
onto the 11-year v5 archive and benchmarks head-to-head against Stage 1 on 2025-2026.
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

from train_stage1_ml import (
    BENCH_DIR,
    DOMAINS,
    MODEL_DIR,
    best_csi_thresh,
    build_features as build_stage1_features,
    fit_domain_3h_thresholds,
    load_archive_df,
    predict_bundle_proba,
    score_binary,
)

STAGE2_CSV = BENCH_DIR / "stage2_features_2016_2026.csv"

STAGE2_RAW_COLS = [
    "doy_sin",
    "doy_cos",
    "prior_mpd_24h_count",
    "prior_mpd_72h_count",
    "poly_area_km2",
    "poly_perim_km",
    "poly_compactness",
    "poly_bbox_aspect",
    "poly_n_vertices",
    "elev_mean_m",
    "elev_max_m",
    "elev_min_m",
    "elev_relief_m",
    "elev_std_m",
    "ant_1d_mean_in",
    "ant_1d_max_in",
    "ant_3d_mean_in",
    "ant_3d_max_in",
    "ant_7d_mean_in",
    "ant_7d_max_in",
    "ant_14d_mean_in",
    "ant_14d_max_in",
    "ant_30d_mean_in",
    "ant_30d_max_in",
    "ant_api_in",
]


def load_merged_stage2_df() -> pd.DataFrame:
    df = load_archive_df()
    df = df.loc[pd.to_numeric(df["pardig_peak_3hr_in"], errors="coerce").notna()].copy()
    df["year"] = df["year"].astype(int)
    df["mpd_num"] = pd.to_numeric(df["mpd_num"], errors="coerce").astype(int)

    s2 = pd.read_csv(STAGE2_CSV)
    s2["year"] = s2["year"].astype(int)
    s2["mpd_num"] = s2["mpd_num"].astype(int)

    merged = df.merge(s2, on=["year", "mpd_num"], how="inner", validate="one_to_one")
    if len(merged) != len(df):
        raise RuntimeError(f"Stage 2 merge mismatch: {len(merged)} vs {len(df)}")
    return merged.reset_index(drop=True)


def build_stage2_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    X1, _ = build_stage1_features(df)
    d = X1.copy()

    for col in STAGE2_RAW_COLS:
        d[col] = pd.to_numeric(df.get(col), errors="coerce").fillna(0.0)

    p3 = d["pardig_peak_3hr_in"].clip(lower=0.0)
    tmax = d["pardig_total_max_in"].clip(lower=0.0)
    area = d["poly_area_km2"].clip(lower=1.0)
    relief = d["elev_relief_m"].clip(lower=0.0)
    a1m = d["ant_1d_max_in"].clip(lower=0.0)
    a3m = d["ant_3d_max_in"].clip(lower=0.0)
    a7m = d["ant_7d_max_in"].clip(lower=0.0)
    api = d["ant_api_in"].clip(lower=0.0)

    # Physically motivated hydrologic & geometric interactions
    d["log_area_km2"] = np.log1p(area)
    d["log_elev_relief"] = np.log1p(relief)
    d["log_ant_api"] = np.log1p(api)
    d["log_ant_7d_max"] = np.log1p(a7m)
    d["p3_plus_ant3d_max"] = p3 + a3m
    d["tmax_plus_ant7d_max"] = tmax + a7m
    d["p3_x_api"] = p3 * api
    d["p3_x_log_relief"] = p3 * d["log_elev_relief"]
    d["ant_1d_to_7d_ratio"] = np.where(a7m > 0.05, a1m / np.maximum(a7m, 0.05), 0.0)
    d["has_prior_mpd_24h"] = (d["prior_mpd_24h_count"] > 0).astype(float)
    d["has_prior_mpd_72h"] = (d["prior_mpd_72h_count"] > 0).astype(float)

    feat_cols = list(d.columns)
    d[feat_cols] = d[feat_cols].fillna(0.0)
    return d, feat_cols


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def train_and_compare_stage2(
    name: str,
    sub_df: pd.DataFrame,
    y_all: np.ndarray,
    X2_all: pd.DataFrame,
    feat_cols: List[str],
    stage1_bundle_path: Path,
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

    X_tr, y_tr = X2_all.loc[m_tr], y_all[m_tr]
    X_ca, y_ca = X2_all.loc[m_ca], y_all[m_ca]
    X_te, y_te = X2_all.loc[m_te], y_all[m_te]

    est = lgb.LGBMClassifier(
        n_estimators=280,
        learning_rate=0.03,
        num_leaves=23,
        min_child_samples=35,
        subsample_for_bin=10000,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )
    est.fit(X_tr, y_tr)

    # Platt calibration on 2024 (using alpha=0.1 to match sklearn 1.10+ API cleanly)
    ca_raw = est.predict_proba(X_ca)[:, 1]
    cal = LogisticRegression(alpha=0.1)
    cal.fit(_logit(ca_raw), y_ca)
    p_ca = cal.predict_proba(_logit(ca_raw))[:, 1]
    p_te = cal.predict_proba(_logit(est.predict_proba(X_te)[:, 1]))[:, 1]

    t_ml, _ = best_csi_thresh(p_ca, y_ca, np.linspace(0.15, 0.85, 71))
    s2_m = score_binary(p_te >= t_ml, y_te)

    # Stage 1 predictions on exact same 2025-2026 holdout rows
    s1_bundle = joblib.load(stage1_bundle_path)
    X1_te, _ = build_stage1_features(sub_df.loc[m_te])
    p1_te = predict_bundle_proba(s1_bundle, X1_te)
    t_s1 = float(s1_bundle["prob_thresh"])
    s1_m = score_binary(p1_te >= t_s1, y_te)
    s1_auc = round(float(roc_auc_score(y_te, p1_te)), 3)
    s1_brier = round(float(brier_score_loss(y_te, p1_te)), 4)

    # Domain-specific 3-hr PARDIG baseline
    dom_t, glob_t = fit_domain_3h_thresholds(sub_df, y_all, m_dev)
    p3_te = pd.to_numeric(sub_df.loc[m_te, "pardig_peak_3hr_in"], errors="coerce").fillna(0.0).to_numpy()
    dom_te = sub_df.loc[m_te, "ufvs_domain"].fillna("Other / OCONUS").astype(str).to_numpy()
    t_vec = np.array([dom_t.get(d, glob_t) for d in dom_te], dtype=float)
    b3_m = score_binary(p3_te >= t_vec, y_te)

    # Stage 2 probabilistic scores
    auc = round(float(roc_auc_score(y_te, p_te)), 3)
    brier = round(float(brier_score_loss(y_te, p_te)), 4)
    brier_clim = float(brier_score_loss(y_te, np.full_like(p_te, float(y_tr.mean()))))
    bss = round(1.0 - (brier / brier_clim), 3) if brier_clim > 0 else 0.0
    ll = round(float(log_loss(y_te, np.clip(p_te, 1e-6, 1.0 - 1e-6))), 4)

    # PROACTIVE_INITIAL holdout comparison
    roles_te = sub_df.loc[m_te, "mpd_event_role"].fillna("").astype(str).to_numpy()
    m_pro = roles_te == "PROACTIVE_INITIAL"
    pro_s1 = score_binary(p1_te[m_pro] >= t_s1, y_te[m_pro])
    pro_s2 = score_binary(p_te[m_pro] >= t_ml, y_te[m_pro])
    pro_auc1 = round(float(roc_auc_score(y_te[m_pro], p1_te[m_pro])), 3)
    pro_auc2 = round(float(roc_auc_score(y_te[m_pro], p_te[m_pro])), 3)

    # Reliability bins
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

    # % Gain share & coordinate-share shift audit
    gains = est.booster_.feature_importance(importance_type="gain")
    g_tot = float(gains.sum()) if float(gains.sum()) > 0 else 1.0
    imp_pct = pd.Series(100.0 * gains / g_tot, index=feat_cols).sort_values(ascending=False)
    top_gain = {k: round(float(v), 1) for k, v in imp_pct.head(10).items()}
    coord_share = round(float(imp_pct.get("centroid_lat", 0.0) + imp_pct.get("centroid_lon", 0.0)), 1)
    s2_new_cols = [c for c in feat_cols if c not in X1_te.columns]
    s2_gain_share = round(float(imp_pct.reindex(s2_new_cols).sum()), 1)

    # Save portable bundle & verify reload round-trip
    bundle = {
        "task": name,
        "schema_version": "stage2_v1_cpc_etopo_geom_platt",
        "estimator": est,
        "calibrator": cal,
        "cal_type": "platt_logit",
        "feature_cols": feat_cols,
        "prob_thresh": t_ml,
        "train_years": [int(yrs[m_tr].min()), int(yrs[m_tr].max())],
        "cal_year": cal_yr,
        "test_years": [int(yrs[m_te].min()), int(yrs[m_te].max())],
        "metrics_2025_2026": {"roc_auc": auc, "brier": brier, "bss": bss, "log_loss": ll, "ml": s2_m},
    }
    joblib.dump(bundle, out_path)
    reloaded = joblib.load(out_path)
    max_diff = float(np.max(np.abs(predict_bundle_proba(reloaded, X_te.iloc[:25]) - p_te[:25])))
    assert max_diff < 1e-12, f"Reload parity failed: {max_diff}"

    print(f"\n=== [{name}] Stage 2 vs Stage 1 (2025-2026 Holdout | N={len(y_te)} | Pos={int(y_te.sum())} [{100*y_te.mean():.1f}%]) ===")
    print(f"  3-Hr Dom Baseline : CSI={b3_m['csi']:.3f} (POD={b3_m['pod']:.3f}, FAR={b3_m['far']:.3f})")
    print(f"  Stage-1 ML (@{t_s1:.2f}): AUC={s1_auc:.3f} | Brier={s1_brier:.4f} | CSI={s1_m['csi']:.3f} (POD={s1_m['pod']:.3f}, FAR={s1_m['far']:.3f})")
    print(f"  Stage-2 ML (@{t_ml:.2f}): AUC={auc:.3f} [{auc-s1_auc:+.3f}] | Brier={brier:.4f} [{brier-s1_brier:+.4f}] | BSS={bss:+.3f} | "
          f"CSI={s2_m['csi']:.3f} [{s2_m['csi']-s1_m['csi']:+.3f} vs S1, {s2_m['csi']-b3_m['csi']:+.3f} vs 3h] "
          f"(POD={s2_m['pod']:.3f}, FAR={s2_m['far']:.3f})")
    print(f"  PROACTIVE_INITIAL : N={int(m_pro.sum())} | AUC {pro_auc1:.3f}->{pro_auc2:.3f} [{pro_auc2-pro_auc1:+.3f}] | "
          f"CSI {pro_s1['csi']:.3f}->{pro_s2['csi']:.3f} [{pro_s2['csi']-pro_s1['csi']:+.3f}] | "
          f"FAR {100*pro_s1['far']:.1f}%->{100*pro_s2['far']:.1f}%")
    print("  Reliability S2    : " + " | ".join(f"{b['bin']}: {b['pred_pct']}%->{b['obs_pct']}% (n={b['n']})" for b in rel_bins))
    print(f"  Gain Attribution  : Stage-2 New Features={s2_gain_share:.1f}% | Lat+Lon Proxy Share={coord_share:.1f}%")
    print(f"  Top-10 Gain (%)   : {top_gain}")
    print(f"  Saved & Verified  : {out_path} (parity diff={max_diff:.1e})")

    # Domain-by-domain Stage 1 -> Stage 2 comparison
    print(f"\n  --- Domain Lift: Stage 1 -> Stage 2 ({name}) ---")
    print(f"  {'UFVS Domain':23s} | {'N':>4s} | {'AUC S1->S2':>13s} | {'CSI S1->S2':>13s} | {'dCSI':>6s} | {'FAR S1->S2':>11s} | {'Pro dCSI':>8s}")
    print("  " + "-" * 94)
    dom_rows = {}
    for dom in DOMAINS:
        dm = dom_te == dom
        n = int(dm.sum())
        if n == 0:
            continue
        yd = y_te[dm]
        m1 = score_binary(p1_te[dm] >= t_s1, yd)
        m2 = score_binary(p_te[dm] >= t_ml, yd)
        if len(np.unique(yd)) == 2:
            a1 = roc_auc_score(yd, p1_te[dm])
            a2 = roc_auc_score(yd, p_te[dm])
            auc_s = f"{a1:.3f}->{a2:.3f}"
        else:
            auc_s = "     --      "

        pm = dm & m_pro
        if int(pm.sum()) >= 5 and int(y_te[pm].sum()) >= 1:
            p1m = score_binary(p1_te[pm] >= t_s1, y_te[pm])
            p2m = score_binary(p_te[pm] >= t_ml, y_te[pm])
            pro_s = f"{p2m['csi'] - p1m['csi']:+7.3f}"
        else:
            pro_s = "     -- "

        print(
            f"  {dom:23s} | {n:4d} | {auc_s:>13s} | {m1['csi']:.3f}->{m2['csi']:.3f} | "
            f"{m2['csi']-m1['csi']:+6.3f} | {100*m1['far']:4.1f}->{100*m2['far']:4.1f}% | {pro_s:>8s}"
        )
        dom_rows[dom] = {"n": n, "s1_csi": m1["csi"], "s2_csi": m2["csi"], "dcsi": round(m2["csi"] - m1["csi"], 3)}

    return {
        "task": name,
        "test_n": int(len(y_te)),
        "test_pos": int(y_te.sum()),
        "stage1": {"roc_auc": s1_auc, "brier": s1_brier, **s1_m},
        "stage2": {"roc_auc": auc, "brier": brier, "bss": bss, "log_loss": ll, "prob_thresh": t_ml, **s2_m},
        "proactive_s1_to_s2": {"auc_delta": round(pro_auc2 - pro_auc1, 3), "csi_delta": round(pro_s2["csi"] - pro_s1["csi"], 3)},
        "s2_new_gain_pct": s2_gain_share,
        "coord_gain_pct": coord_share,
        "top_gain_pct": top_gain,
        "domains": dom_rows,
    }


def main() -> None:
    df = load_merged_stage2_df()
    X2_all, feat_cols = build_stage2_features(df)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loaded merged Stage 2 archive: {len(df)} MPDs | {len(feat_cols)} features (Stage 1 had 31)")

    # Task 1: Any-FFW (2016-2026)
    y_any = pd.to_numeric(df["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    res_any = train_and_compare_stage2(
        "Stage2_AnyFFW_2016_2026", df, y_any, X2_all, feat_cols,
        stage1_bundle_path=MODEL_DIR / "stage1_any_ffw_v5.joblib",
        train_max_yr=2023, cal_yr=2024, test_min_yr=2025,
        out_path=MODEL_DIR / "stage2_any_ffw_v5.joblib",
    )

    # Task 2: High-Impact Con+FFE (2021-2026 clean IBW era)
    ibw_mask = df["year"] >= 2021
    df_ibw = df.loc[ibw_mask].copy().reset_index(drop=True)
    X2_ibw, _ = build_stage2_features(df_ibw)
    y_hi = df_ibw["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    res_hi = train_and_compare_stage2(
        "Stage2_ConFFE_2021_2026_IBW", df_ibw, y_hi, X2_ibw, feat_cols,
        stage1_bundle_path=MODEL_DIR / "stage1_con_ffe_v5.joblib",
        train_max_yr=2023, cal_yr=2024, test_min_yr=2025,
        out_path=MODEL_DIR / "stage2_con_ffe_v5.joblib",
    )

    out_rep = BENCH_DIR / "stage2_ml_benchmark_2025_2026.json"
    out_rep.write_text(json.dumps({"any_ffw": res_any, "con_ffe": res_hi}, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 benchmark report: {out_rep}")


if __name__ == "__main__":
    main()
