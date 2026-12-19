"""
generate_replay_hindcasts.py
Computes strictly out-of-sample Leave-One-Year-Out (LOYO) 3-tier Stage 2 hindcast
probabilities (Any-FFW, Con+FFE, FFE) for all 12,427 MPDs (2016-2026) and saves:
  benchmark_results/stage2_replay_oof_2016_2026.json

- 2020-2026 (N=8,582): Stage 2 v3.0 (S3_FLASH_HRRR_Full, 141 hydro cols) 7-fold LOYO
                       (Con+FFE: 6-fold LOYO across IBW years 2021-2026 + strictly OOS 2020)
- 2016-2019 (N=3,845): Stage 2 v2.1 (ETOPO5+CPC, 69 hydro cols) pre-FLASH archive LOYO
- Strict tier coherence enforced: P(Any-FFW) >= P(Con+FFE) >= P(FFE)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from train_stage1_ml import BENCH_DIR, MODEL_DIR, build_features as build_stage1_features, score_binary
from train_stage2_flash_hrrr import build_stage2_v3_features, load_stage2_v3_dataset
from train_stage2_ml import load_merged_stage2_df
from train_stage2_opt import (
    _fit_seed_ensemble,
    _logit,
    _predict_raw_ensemble,
    build_stage2_v2_features,
    fit_domain_ref_stats,
)

OUT_JSON = BENCH_DIR / "stage2_replay_oof_2016_2026.json"
LOYO_SEEDS = [42, 202]


def _extract_lgb_params(bundle: Dict[str, Any], stream: str) -> Dict[str, Any]:
    for k in (f"{stream}_params", f"{stream}_cfg"):
        if isinstance(bundle.get(k), dict):
            p = dict(bundle[k])
            p.pop("random_state", None)
            p.pop("seed", None)
            return p
    ests = bundle.get(f"{stream}_estimators") or bundle.get(f"{stream}_models") or []
    if ests and hasattr(ests[0], "get_params"):
        p = dict(ests[0].get_params())
        p.pop("random_state", None)
        p.pop("seed", None)
        return p
    raise KeyError(f"Could not extract {stream} params from bundle keys: {list(bundle.keys())}")


def run_loyo_stacked(
    df: pd.DataFrame,
    X_core: pd.DataFrame,
    y: np.ndarray,
    yrs: np.ndarray,
    core_cols: List[str],
    hydro_cols: List[str],
    core_params: Dict[str, Any],
    hydro_params: Dict[str, Any],
    feat_builder: Callable[..., Tuple[pd.DataFrame, List[str]]],
    xfer_logits_all: Optional[Dict[str, np.ndarray]] = None,
    label: str = "",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_yrs = sorted(int(v) for v in np.unique(yrs))
    raw_c = np.zeros(len(y), dtype=float)
    raw_h = np.zeros(len(y), dtype=float)

    for yr in unique_yrs:
        m_tr = yrs != yr
        m_va = yrs == yr
        df_tr = df.loc[m_tr].reset_index(drop=True)
        df_va = df.loc[m_va].reset_index(drop=True)
        Xc_tr = X_core.loc[m_tr].reset_index(drop=True).reindex(columns=core_cols, fill_value=0.0).astype(float)
        Xc_va = X_core.loc[m_va].reset_index(drop=True).reindex(columns=core_cols, fill_value=0.0).astype(float)

        dom_stats_f = fit_domain_ref_stats(df_tr)
        x_tr_xfer = {k: np.asarray(v)[m_tr] for k, v in xfer_logits_all.items()} if xfer_logits_all else None
        x_va_xfer = {k: np.asarray(v)[m_va] for k, v in xfer_logits_all.items()} if xfer_logits_all else None

        Xh_tr_all, _ = feat_builder(df_tr, dom_stats_f, xfer_logits=x_tr_xfer)
        Xh_va_all, _ = feat_builder(df_va, dom_stats_f, xfer_logits=x_va_xfer)
        Xh_tr = Xh_tr_all.reindex(columns=hydro_cols).astype(float)
        Xh_va = Xh_va_all.reindex(columns=hydro_cols).astype(float)

        mc = _fit_seed_ensemble(Xc_tr, y[m_tr], core_params, seeds=LOYO_SEEDS)
        mh = _fit_seed_ensemble(Xh_tr, y[m_tr], hydro_params, seeds=LOYO_SEEDS)

        raw_c[m_va] = _predict_raw_ensemble(mc, Xc_va)
        raw_h[m_va] = _predict_raw_ensemble(mh, Xh_va)
        print(f"  [{label}] LOYO fold {yr} done (n={int(m_va.sum())})", flush=True)

    cal_p = np.zeros(len(y), dtype=float)
    meta_X = np.column_stack([_logit(raw_c), _logit(raw_h)])
    for yr in unique_yrs:
        m_tr = yrs != yr
        m_va = yrs == yr
        cal = LogisticRegression(max_iter=500)
        cal.fit(meta_X[m_tr], y[m_tr])
        cal_p[m_va] = np.clip(cal.predict_proba(meta_X[m_va])[:, 1], 1e-6, 1.0 - 1e-6)

    return cal_p, _logit(cal_p), meta_X


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Stage 2 v3.0 (2020-2026) + v2.1 (2016-2019) LOYO Replay OOF JSON")
    ap.add_argument("--recompute-pre2020", action="store_true", help="Re-fit 2016-2019 v2.1 LOYO instead of reusing cached pre-2020 records")
    args = ap.parse_args()

    b_any = joblib.load(MODEL_DIR / "stage2_prod_any_ffw.joblib")
    b_con = joblib.load(MODEL_DIR / "stage2_prod_con_ffe.joblib")
    b_ffe = joblib.load(MODEL_DIR / "stage2_prod_ffe.joblib")

    t_any = float(b_any["prob_thresh"])
    t_con = float(b_con["prob_thresh"])
    t_ffe = float(b_ffe["prob_thresh"])

    # 1. Preserve or compute 2016-2019 pre-FLASH v2.1 LOYO records (N=3,845)
    records: Dict[str, Dict[str, Any]] = {}
    df_all_11y = load_merged_stage2_df().reset_index(drop=True)
    df_pre20 = df_all_11y[df_all_11y["year"].astype(int) < 2020].reset_index(drop=True)
    pre20_keys = {f"{int(r['year'])}_{int(r['mpd_num'])}" for _, r in df_pre20.iterrows()}

    existing_recs: Dict[str, Any] = {}
    if OUT_JSON.exists() and not args.recompute_pre2020:
        try:
            existing_recs = (json.loads(OUT_JSON.read_text(encoding="utf-8")).get("records") or {})
        except Exception:
            existing_recs = {}

    if pre20_keys.issubset(existing_recs.keys()) and not args.recompute_pre2020:
        for k in pre20_keys:
            rec_copy = dict(existing_recs[k])
            rec_copy["model_ver"] = "v2.1"
            records[k] = rec_copy
        print(f"[Pre-FLASH Archive] Reused {len(records)} verified 2016-2019 v2.1 LOYO records.", flush=True)
    else:
        print(f"[Pre-FLASH Archive] Computing 2016-2019 v2.1 LOYO across {len(df_pre20)} MPDs...", flush=True)
        Xc_pre, c_cols_pre = build_stage1_features(df_pre20)
        dom_pre = fit_domain_ref_stats(df_pre20.iloc[:50])
        _, h_cols_v2 = build_stage2_v2_features(df_pre20.iloc[:10], dom_pre)
        yrs_pre = df_pre20["year"].astype(int).to_numpy()
        ya_pre = pd.to_numeric(df_pre20["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
        yf_pre = (df_pre20["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()
        pa_pre, la_pre, _ = run_loyo_stacked(
            df_pre20, Xc_pre, ya_pre, yrs_pre, c_cols_pre, h_cols_v2,
            _extract_lgb_params(b_any, "core"), _extract_lgb_params(b_any, "hydro"),
            build_stage2_v2_features, label="v2.1 Any-FFW (2016-2019)",
        )
        pf_pre, _, _ = run_loyo_stacked(
            df_pre20, Xc_pre, yf_pre, yrs_pre, c_cols_pre, h_cols_v2,
            _extract_lgb_params(b_ffe, "core"), _extract_lgb_params(b_ffe, "hydro"),
            build_stage2_v2_features, label="v2.1 FFE (2016-2019)",
        )
        pc_pre = np.clip(0.58 * pa_pre + 0.42 * pf_pre, pf_pre, pa_pre)
        for i, row in df_pre20.iterrows():
            k = f"{int(row['year'])}_{int(row['mpd_num'])}"
            records[k] = {
                "any_pct": round(100.0 * float(pa_pre[i]), 1),
                "con_pct": round(100.0 * float(pc_pre[i]), 1),
                "ffe_pct": round(100.0 * float(min(pf_pre[i], pc_pre[i])), 1),
                "area_km2": round(float(row["poly_area_km2"]), 0),
                "relief_m": round(float(row["elev_relief_m"]), 0),
                "ant_1d": round(float(row["ant_1d_mean_in"]), 2),
                "ant_7d": round(float(row["ant_7d_mean_in"]), 2),
                "ant_api": round(float(row["ant_api_in"]), 2),
                "prior_mpd_24h": int(row["prior_mpd_24h_count"]),
                "con_mode": "PRE_IBW_OOS",
                "model_ver": "v2.1",
            }

    # 2. Compute 7-Fold Stage 2 v3.0 (FLASH + HRRR + 0.1-deg NLCD) LOYO across 2020-2026 (N=8,582)
    df_v3 = load_stage2_v3_dataset(inner_backfill_only=True).reset_index(drop=True)
    yrs_v3 = df_v3["year"].astype(int).to_numpy()
    X_core_v3, _ = build_stage1_features(df_v3)

    y_any = df_v3["ffw_verified_new_ext"].astype(int).to_numpy()
    y_con = df_v3["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    y_ffe = (df_v3["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()

    print(f"\nGenerating 7-year Stage 2 v3.0 LOYO hindcasts for {len(df_v3)} MPDs (2020-2026)...", flush=True)
    p_any, l_any, _ = run_loyo_stacked(
        df_v3, X_core_v3, y_any, yrs_v3,
        list(b_any["core_cols"]), list(b_any["hydro_cols"]),
        _extract_lgb_params(b_any, "core"), _extract_lgb_params(b_any, "hydro"),
        build_stage2_v3_features, label="v3.0 Any-FFW",
    )
    p_ffe, l_ffe, _ = run_loyo_stacked(
        df_v3, X_core_v3, y_ffe, yrs_v3,
        list(b_ffe["core_cols"]), list(b_ffe["hydro_cols"]),
        _extract_lgb_params(b_ffe, "core"), _extract_lgb_params(b_ffe, "hydro"),
        build_stage2_v3_features, label="v3.0 FFE",
    )

    p_con = np.zeros(len(df_v3), dtype=float)
    m_ibw = yrs_v3 >= 2021
    df_ibw = df_v3.loc[m_ibw].reset_index(drop=True)
    Xc_ibw = X_core_v3.loc[m_ibw].reset_index(drop=True)
    con_c_params = _extract_lgb_params(b_con, "core")
    con_h_params = _extract_lgb_params(b_con, "hydro")
    con_c_cols = list(b_con["core_cols"])
    con_h_cols = list(b_con["hydro_cols"])

    p_con_ibw, _, meta_X_con_ibw = run_loyo_stacked(
        df_ibw, Xc_ibw, y_con[m_ibw], yrs_v3[m_ibw],
        con_c_cols, con_h_cols, con_c_params, con_h_params,
        build_stage2_v3_features,
        xfer_logits_all={"xfer_any_logit": l_any[m_ibw], "xfer_ffe_logit": l_ffe[m_ibw]},
        label="v3.0 Con+FFE (IBW)",
    )
    p_con[m_ibw] = p_con_ibw

    # Strictly out-of-sample 2020 Con+FFE scoring trained only on 2021-2026 IBW era
    m_20 = ~m_ibw
    if np.any(m_20):
        df_20 = df_v3.loc[m_20].reset_index(drop=True)
        Xc_ibw_f = Xc_ibw.reindex(columns=con_c_cols, fill_value=0.0).astype(float)
        Xc_20_f = X_core_v3.loc[m_20].reset_index(drop=True).reindex(columns=con_c_cols, fill_value=0.0).astype(float)
        dom_ibw = fit_domain_ref_stats(df_ibw)
        Xh_ibw_all, _ = build_stage2_v3_features(
            df_ibw, dom_ibw, xfer_logits={"xfer_any_logit": l_any[m_ibw], "xfer_ffe_logit": l_ffe[m_ibw]}
        )
        Xh_20_all, _ = build_stage2_v3_features(
            df_20, dom_ibw, xfer_logits={"xfer_any_logit": l_any[m_20], "xfer_ffe_logit": l_ffe[m_20]}
        )
        mc_20 = _fit_seed_ensemble(Xc_ibw_f, y_con[m_ibw], con_c_params, seeds=LOYO_SEEDS)
        mh_20 = _fit_seed_ensemble(Xh_ibw_all.reindex(columns=con_h_cols).astype(float), y_con[m_ibw], con_h_params, seeds=LOYO_SEEDS)
        rc_20 = _predict_raw_ensemble(mc_20, Xc_20_f)
        rh_20 = _predict_raw_ensemble(mh_20, Xh_20_all.reindex(columns=con_h_cols).astype(float))
        cal_20 = LogisticRegression(max_iter=500).fit(meta_X_con_ibw, y_con[m_ibw])
        p_con[m_20] = np.clip(cal_20.predict_proba(np.column_stack([_logit(rc_20), _logit(rh_20)]))[:, 1], 1e-6, 1.0 - 1e-6)

    # Enforce strict tier coherence: P(Any-FFW) >= P(Con+FFE) >= P(FFE)
    p_con = np.minimum(p_con, p_any)
    p_ffe = np.minimum(p_ffe, p_con)

    for i, row in df_v3.iterrows():
        key = f"{int(row['year'])}_{int(row['mpd_num'])}"
        records[key] = {
            "any_pct": round(100.0 * float(p_any[i]), 1),
            "con_pct": round(100.0 * float(p_con[i]), 1),
            "ffe_pct": round(100.0 * float(p_ffe[i]), 1),
            "area_km2": round(float(row["poly_area_km2"]), 0),
            "relief_m": round(float(row["elev_relief_m"]), 0),
            "ant_1d": round(float(row["ant_1d_mean_in"]), 2),
            "ant_7d": round(float(row["ant_7d_mean_in"]), 2),
            "ant_api": round(float(row["ant_api_in"]), 2),
            "prior_mpd_24h": int(row["prior_mpd_24h_count"]),
            "con_mode": "IBW_LOYO" if int(row["year"]) >= 2021 else "PRE_IBW_OOS",
            "model_ver": "v3.0",
        }

    payload = {
        "schema": "stage2_replay_loyo_v3.0_hybrid",
        "count": len(records),
        "thresholds_pct": {
            "any_ffw": round(100.0 * t_any, 1),
            "con_ffe": round(100.0 * t_con, 1),
            "ffe": round(100.0 * t_ffe, 1),
        },
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    m_a = score_binary(p_any >= t_any, y_any)
    m_c = score_binary(p_con[m_ibw] >= t_con, y_con[m_ibw])
    m_f = score_binary(p_ffe >= t_ffe, y_ffe)
    print(f"\n=== Stage 2 v3.0 LOYO Replay Hindcast Summary ({OUT_JSON.name}, {OUT_JSON.stat().st_size/1e6:.2f} MB, total_records={len(records)}) ===")
    print(f"  Any-FFW (2020-2026 | N={len(df_v3):5d}): AUC={roc_auc_score(y_any, p_any):.4f} | Brier={brier_score_loss(y_any, p_any):.4f} | CSI@{t_any:.2f}={m_a['csi']:.3f} (POD={m_a['pod']:.3f}, FAR={m_a['far']:.3f})")
    print(f"  Con+FFE (2021-2026 | N={int(m_ibw.sum()):5d}): AUC={roc_auc_score(y_con[m_ibw], p_con[m_ibw]):.4f} | Brier={brier_score_loss(y_con[m_ibw], p_con[m_ibw]):.4f} | CSI@{t_con:.2f}={m_c['csi']:.3f} (POD={m_c['pod']:.3f}, FAR={m_c['far']:.3f})")
    print(f"  FFE     (2020-2026 | N_pos={int(y_ffe.sum()):3d}): AUC={roc_auc_score(y_ffe, p_ffe):.4f} | PR-AUC={average_precision_score(y_ffe, p_ffe):.4f} | Brier={brier_score_loss(y_ffe, p_ffe):.4f} | CSI@{t_ffe:.2f}={m_f['csi']:.3f} (POD={m_f['pod']:.3f}, FAR={m_f['far']:.3f})")


if __name__ == "__main__":
    main()
