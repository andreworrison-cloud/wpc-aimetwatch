"""
generate_replay_hindcasts.py
Computes strictly out-of-sample Leave-One-Year-Out (LOYO) 3-tier Stage 2 hindcast
probabilities (Any-FFW, Con+FFE, FFE) for all 12,427 MPDs (2016-2026) and saves:
  benchmark_results/stage2_replay_oof_2016_2026.json

- Any-FFW & FFE : 11-fold LOYO (each year predicted strictly by models trained on the other 10 yrs)
- Con+FFE       : 6-fold LOYO across IBW years (2021-2026); pre-IBW years (2016-2020) scored
                  out-of-era using the 2021-2026 production Con+FFE bundle + LOYO Any/FFE logits
- Strict tier coherence enforced: P(Any-FFW) >= P(Con+FFE) >= P(FFE)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from train_stage1_ml import BENCH_DIR, MODEL_DIR, build_features as build_stage1_features, score_binary
from train_stage2_ml import load_merged_stage2_df
from train_stage2_opt import (
    _fit_seed_ensemble,
    _logit,
    _predict_raw_ensemble,
    _sigmoid,
    build_stage2_v2_features,
    fit_domain_ref_stats,
    predict_v2_bundle,
)

OUT_JSON = BENCH_DIR / "stage2_replay_oof_2016_2026.json"
LOYO_SEEDS = [42, 202]


def run_loyo_stacked(
    df: pd.DataFrame,
    X_core: pd.DataFrame,
    y: np.ndarray,
    yrs: np.ndarray,
    core_params: Dict[str, Any],
    hydro_params: Dict[str, Any],
    xfer_logits_all: Dict[str, np.ndarray] | None = None,
    label: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    unique_yrs = sorted(int(v) for v in np.unique(yrs))
    raw_c = np.zeros(len(y), dtype=float)
    raw_h = np.zeros(len(y), dtype=float)

    for yr in unique_yrs:
        m_tr = yrs != yr
        m_va = yrs == yr
        dom_stats_f = fit_domain_ref_stats(df.loc[m_tr])

        x_tr_xfer = {k: v[m_tr] for k, v in xfer_logits_all.items()} if xfer_logits_all else None
        x_va_xfer = {k: v[m_va] for k, v in xfer_logits_all.items()} if xfer_logits_all else None

        Xh_tr, h_cols = build_stage2_v2_features(df.loc[m_tr], dom_stats_f, xfer_logits=x_tr_xfer)
        Xh_va, _ = build_stage2_v2_features(df.loc[m_va], dom_stats_f, xfer_logits=x_va_xfer)

        mc = _fit_seed_ensemble(X_core.loc[m_tr], y[m_tr], core_params, seeds=LOYO_SEEDS)
        mh = _fit_seed_ensemble(Xh_tr[h_cols], y[m_tr], hydro_params, seeds=LOYO_SEEDS)

        raw_c[m_va] = _predict_raw_ensemble(mc, X_core.loc[m_va])
        raw_h[m_va] = _predict_raw_ensemble(mh, Xh_va[h_cols])
        print(f"  [{label}] LOYO fold {yr} done (n={int(m_va.sum())})", flush=True)

    # Strictly out-of-fold 2-feature logistic meta-calibration (leave each year out of calibrator too)
    cal_p = np.zeros(len(y), dtype=float)
    meta_X = np.column_stack([_logit(raw_c), _logit(raw_h)])
    for yr in unique_yrs:
        m_tr = yrs != yr
        m_va = yrs == yr
        cal = LogisticRegression(alpha=1.0)
        cal.fit(meta_X[m_tr], y[m_tr])
        cal_p[m_va] = np.clip(cal.predict_proba(meta_X[m_va])[:, 1], 1e-6, 1.0 - 1e-6)

    return cal_p, _logit(cal_p)


def main() -> None:
    df = load_merged_stage2_df()
    yrs = df["year"].astype(int).to_numpy()
    X_core, _ = build_stage1_features(df)

    b_any = joblib.load(MODEL_DIR / "stage2_prod_any_ffw.joblib")
    b_con = joblib.load(MODEL_DIR / "stage2_prod_con_ffe.joblib")
    b_ffe = joblib.load(MODEL_DIR / "stage2_prod_ffe.joblib")

    y_any = pd.to_numeric(df["ffw_verified"], errors="coerce").fillna(0).astype(int).to_numpy()
    y_con = df["ffw_max_tier"].isin(["CONSIDERABLE", "EMERGENCY"]).astype(int).to_numpy()
    y_ffe = (df["ffw_max_tier"] == "EMERGENCY").astype(int).to_numpy()

    print(f"Generating 11-year LOYO Stage 2 hindcasts for {len(df)} MPDs (2016-2026)...", flush=True)
    p_any, l_any = run_loyo_stacked(
        df, X_core, y_any, yrs, b_any["core_params"], b_any["hydro_params"], label="Any-FFW"
    )
    p_ffe, l_ffe = run_loyo_stacked(
        df, X_core, y_ffe, yrs, b_ffe["core_params"], b_ffe["hydro_params"], label="FFE"
    )

    # Con+FFE: 6-fold LOYO on IBW era (2021-2026), out-of-era prod inference on 2016-2020
    p_con = np.zeros(len(df), dtype=float)
    m_ibw = yrs >= 2021
    df_ibw = df.loc[m_ibw].copy().reset_index(drop=True)
    Xc_ibw = X_core.loc[m_ibw].copy().reset_index(drop=True)
    p_con_ibw, _ = run_loyo_stacked(
        df_ibw,
        Xc_ibw,
        y_con[m_ibw],
        yrs[m_ibw],
        b_con["core_params"],
        b_con["hydro_params"],
        xfer_logits_all={"xfer_any_logit": l_any[m_ibw], "xfer_ffe_logit": l_ffe[m_ibw]},
        label="Con+FFE (IBW)",
    )
    p_con[m_ibw] = p_con_ibw

    m_pre = ~m_ibw
    Xh_pre, _ = build_stage2_v2_features(
        df.loc[m_pre],
        b_con["dom_stats"],
        xfer_logits={"xfer_any_logit": l_any[m_pre], "xfer_ffe_logit": l_ffe[m_pre]},
    )
    p_con_pre, _ = predict_v2_bundle(b_con, X_core.loc[m_pre], Xh_pre)
    p_con[m_pre] = p_con_pre

    # Strict tier coherence: P(Any-FFW) >= P(Con+FFE) >= P(FFE)
    p_con = np.minimum(p_con, p_any)
    p_ffe = np.minimum(p_ffe, p_con)

    t_any = float(b_any["prob_thresh"])
    t_con = float(b_con["prob_thresh"])
    t_ffe = float(b_ffe["prob_thresh"])

    # Build compact lookup map keyed by "{year}_{mpd_num}"
    records: Dict[str, Dict[str, Any]] = {}
    for i, row in df.iterrows():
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
        }

    payload = {
        "schema": "stage2_replay_loyo_v2.1",
        "count": len(records),
        "thresholds_pct": {
            "any_ffw": round(100.0 * t_any, 1),
            "con_ffe": round(100.0 * t_con, 1),
            "ffe": round(100.0 * t_ffe, 1),
        },
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # 11-Year / 6-Year LOYO Verification Summary
    m_a = score_binary(p_any >= t_any, y_any)
    m_c = score_binary(p_con[m_ibw] >= t_con, y_con[m_ibw])
    m_f = score_binary(p_ffe >= t_ffe, y_ffe)
    print(f"\n=== 11-Year Full-Archive LOYO Hindcast Audit ({OUT_JSON.name}, {OUT_JSON.stat().st_size/1e6:.2f} MB) ===")
    print(f"  Any-FFW (2016-2026 | N={len(df):5d}): AUC={roc_auc_score(y_any, p_any):.3f} | Brier={brier_score_loss(y_any, p_any):.4f} | CSI@{t_any:.2f}={m_a['csi']:.3f} (POD={m_a['pod']:.3f}, FAR={m_a['far']:.3f})")
    print(f"  Con+FFE (2021-2026 | N={int(m_ibw.sum()):5d}): AUC={roc_auc_score(y_con[m_ibw], p_con[m_ibw]):.3f} | Brier={brier_score_loss(y_con[m_ibw], p_con[m_ibw]):.4f} | CSI@{t_con:.2f}={m_c['csi']:.3f} (POD={m_c['pod']:.3f}, FAR={m_c['far']:.3f})")
    print(f"  FFE     (2016-2026 | 411 FFE): AUC={roc_auc_score(y_ffe, p_ffe):.3f} | PR-AUC={average_precision_score(y_ffe, p_ffe):.3f} | Brier={brier_score_loss(y_ffe, p_ffe):.4f} | CSI@{t_ffe:.2f}={m_f['csi']:.3f} (POD={m_f['pod']:.3f}, FAR={m_f['far']:.3f})")


if __name__ == "__main__":
    main()
