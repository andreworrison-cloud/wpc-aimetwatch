"""
train_ai_ero_ml.py -- CSU-MLP-Style Supervised Calibration Layer for Days 1-5 AI ERO
Trains a calibrated LightGBM post-processor on verified corridors logged in:
  - benchmark_results/ai_ero_forecast_archive.jsonl
  - benchmark_results/ml_ledger_ai_ero.jsonl

Combines 82-member QPF percentiles (p50/p75/p90/p95/spread), 6h burst & training probs,
WPC FFG + 5-yr 24h ARI + NLCD urban + ETOPO5 slope, day-of-year, lead day, and ECMWF AIFS
synoptic ingredients (PWAT, 850 IVT, upslope flux, 850-500 lapse, 700-500 steering flow).

Safety Gate: Only marks `models/ai_ero_calibrator_v1.joblib` as `production_ready=True`
when trained on >= MIN_REAL_CORRIDORS real verified operational corridors AND OOF BSS
improves over raw deterministic ERO First-Guess probabilities.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from ml_eval_utils import BetaCalibrator, full_prob_metrics

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
MODEL_DIR = ROOT / "models"
ARCHIVE_PATH = BENCH_DIR / "ai_ero_forecast_archive.jsonl"
LEDGER_PATH = BENCH_DIR / "ml_ledger_ai_ero.jsonl"
OUT_MODEL_PATH = MODEL_DIR / "ai_ero_calibrator_v1.joblib"

MIN_REAL_CORRIDORS = 60

FEATURE_COLS = [
    "day_num",
    "doy_sin",
    "doy_cos",
    "lat",
    "lon",
    "raw_ero_prob_pct",
    "raw_ffw_proxy_pct",
    "raw_mpd_need",
    "peak_6h_p75_in",
    "train_prob_pct",
    "eff_ffg24_min_in",
    "eff_ffg6_min_in",
    "peak_urban_pct",
    "cal_prob_2in_pct",
    "aifs_p50_in",
    "aifs_p75_in",
    "aifs_p90_in",
    "aifs_p95_in",
    "aifs_spread_in",
    "aigefs_p50_in",
    "aigefs_p75_in",
    "aigefs_p90_in",
    "aigefs_p95_in",
    "aigefs_spread_in",
    "ari5_min_in",
    "ari5_prob_pct",
    "slope_max_m_km",
    "pwat_max_in",
    "ivt850_max",
    "upslope_flux_max",
    "lapse_850_500_c",
    "flow_700_500_kt",
    "pwat_pct_norm_max",
    "pwat_anom_in_max",
    "pwat_anom_x_lapse",
    "pwat_anom_x_ivt",
]


def corridor_to_feature_row(cor: Dict[str, Any], day_num: int, valid_start_utc: str) -> Dict[str, float]:
    try:
        dt = datetime.fromisoformat(str(valid_start_utc).replace("Z", "+00:00"))
        doy = dt.timetuple().tm_yday
    except Exception:
        doy = datetime.now(timezone.utc).timetuple().tm_yday
    syn = cor.get("synoptics") or {}
    aifs = cor.get("aifs_ens") or {}
    aig = cor.get("aigefs") or {}
    ctr = cor.get("center") or cor.get("centroid") or [cor.get("lat", 38.0), cor.get("lon", -95.0)]

    def _f(v: Any, default: float = 0.0) -> float:
        try:
            x = float(v)
            return x if math.isfinite(x) else default
        except Exception:
            return default

    return {
        "day_num": float(day_num),
        "doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
        "lat": _f(ctr[0] if isinstance(ctr, (list, tuple)) and len(ctr) >= 2 else cor.get("lat"), 38.0),
        "lon": _f(ctr[1] if isinstance(ctr, (list, tuple)) and len(ctr) >= 2 else cor.get("lon"), -95.0),
        "raw_ero_prob_pct": _f(cor.get("peak_score")),
        "raw_ffw_proxy_pct": _f(cor.get("ffw_proxy_prob_pct")),
        "raw_mpd_need": _f(cor.get("mpd_need_score")),
        "peak_6h_p75_in": _f(cor.get("peak_6h_p75_in")),
        "train_prob_pct": _f(cor.get("train_prob_pct")),
        "eff_ffg24_min_in": _f(cor.get("eff_ffg24_min_in"), 3.5),
        "eff_ffg6_min_in": _f(cor.get("eff_ffg6_min_in"), 2.4),
        "peak_urban_pct": _f(cor.get("peak_urban_pct")),
        "cal_prob_2in_pct": _f(cor.get("cal_prob_2in_pct")),
        "aifs_p50_in": _f(cor.get("aifs_p50_in", aifs.get("p50_in"))),
        "aifs_p75_in": _f(cor.get("aifs_p75_in", aifs.get("p75_in"))),
        "aifs_p90_in": _f(cor.get("aifs_p90_in", aifs.get("p90_in"))),
        "aifs_p95_in": _f(cor.get("aifs_p95_in", aifs.get("p95_in"))),
        "aifs_spread_in": _f(cor.get("aifs_spread_in", aifs.get("spread_in"))),
        "aigefs_p50_in": _f(cor.get("aigefs_p50_in", aig.get("p50_in"))),
        "aigefs_p75_in": _f(cor.get("aigefs_p75_in", aig.get("p75_in"))),
        "aigefs_p90_in": _f(cor.get("aigefs_p90_in", aig.get("p90_in"))),
        "aigefs_p95_in": _f(cor.get("aigefs_p95_in", aig.get("p95_in"))),
        "aigefs_spread_in": _f(cor.get("aigefs_spread_in", aig.get("spread_in"))),
        "ari5_min_in": _f(syn.get("ari5_min_in"), 3.0),
        "ari5_prob_pct": _f(syn.get("ari5_prob_pct")),
        "slope_max_m_km": _f(syn.get("slope_max_m_km")),
        "pwat_max_in": _f(syn.get("pwat_max_in")),
        "ivt850_max": _f(syn.get("ivt850_max")),
        "upslope_flux_max": _f(syn.get("upslope_flux_max")),
        "lapse_850_500_c": _f(syn.get("lapse_850_500_c")),
        "flow_700_500_kt": _f(syn.get("flow_700_500_kt")),
        "pwat_pct_norm_max": _f(syn.get("pwat_pct_norm_max"), float("nan")),
        "pwat_anom_in_max": _f(syn.get("pwat_anom_in_max"), float("nan")),
        "pwat_anom_x_lapse": _f(syn.get("pwat_anom_x_lapse"), float("nan")),
        "pwat_anom_x_ivt": _f(syn.get("pwat_anom_x_ivt"), float("nan")),
    }


def load_verified_corridor_dataset() -> pd.DataFrame:
    if not ARCHIVE_PATH.exists() or not LEDGER_PATH.exists():
        return pd.DataFrame()
    arch = {}
    for ln in ARCHIVE_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            if obj.get("snap_id"):
                arch[obj["snap_id"]] = obj

    rows: List[Dict[str, Any]] = []
    for ln in LEDGER_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        ver = json.loads(ln)
        snap = arch.get(ver.get("snap_id"))
        if not snap:
            continue
        cors = snap.get("corridors") or []
        evals = ver.get("corridor_evals") or []
        for cor, ev in zip(cors, evals):
            feat = corridor_to_feature_row(cor, int(snap.get("day_num") or 1), str(snap.get("valid_start_utc") or ""))
            feat["valid_date"] = str(snap.get("valid_start_utc") or "")[:10]
            feat["y_hit_125km"] = 1 if ev.get("hit_125km") else 0
            rows.append(feat)
    return pd.DataFrame(rows)


def fit_and_evaluate(df: pd.DataFrame, save_bundle: bool = True) -> Dict[str, Any]:
    X = df[FEATURE_COLS].astype(float)
    y = df["y_hit_125km"].astype(int).to_numpy()
    dates = df["valid_date"].astype(str).to_numpy()
    uniq_dates = sorted(np.unique(dates))

    # Chronological date-blocked 5-fold CV (prevents multi-day outbreak leakage)
    n_folds = min(5, max(2, len(uniq_dates)))
    date_chunks = np.array_split(uniq_dates, n_folds)
    oof_raw = np.full(len(df), np.nan, dtype=float)
    params = dict(
        n_estimators=160, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=max(8, len(df) // 25), subsample=0.8, subsample_freq=1,
        colsample_bytree=0.75, reg_lambda=3.0, reg_alpha=0.5, random_state=42, verbose=-1,
    )
    for ch in date_chunks:
        va_m = np.isin(dates, ch)
        tr_m = ~va_m
        if len(np.unique(y[tr_m])) < 2 or not np.any(va_m):
            continue
        m = lgb.LGBMClassifier(**params).fit(X.loc[tr_m], y[tr_m])
        oof_raw[va_m] = m.predict_proba(X.loc[va_m])[:, 1]

    vm = ~np.isnan(oof_raw)
    cal = BetaCalibrator().fit(oof_raw[vm], y[vm])
    oof_cal = cal.predict_proba(oof_raw[vm])

    p_det = np.clip(df.loc[vm, "raw_ero_prob_pct"].to_numpy() / 100.0, 1e-4, 1.0 - 1e-4)
    ref_rate = float(np.mean(y[vm]))
    m_det = full_prob_metrics(y[vm], p_det, ref_rate)
    m_ml = full_prob_metrics(y[vm], oof_cal, ref_rate)
    improved = bool(m_ml["brier"] < m_det["brier"] and len(df) >= MIN_REAL_CORRIDORS)

    if save_bundle:
        models = []
        for sd in (42, 101, 202):
            p_sd = dict(params, random_state=sd)
            models.append(lgb.LGBMClassifier(**p_sd).fit(X, y))
        bundle = {
            "schema_version": "ai_ero_csu_mlp_lgbm_v1",
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_corridors": int(len(df)),
            "n_unique_dates": int(len(uniq_dates)),
            "feature_cols": FEATURE_COLS,
            "estimators": models,
            "calibrator": cal,
            "oof_det_metrics": m_det,
            "oof_ml_metrics": m_ml,
            "production_ready": improved,
        }
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, OUT_MODEL_PATH)

    # Regime-stratified OOF diagnostics (mirrors Stage 2 MPD regime validation framework)
    reg_df = df.loc[vm].reset_index(drop=True)
    y_ev = y[vm]
    reg_masks = {
        "DAY_1_2": reg_df["day_num"].to_numpy() <= 2.0,
        "DAY_3_5": reg_df["day_num"].to_numpy() >= 3.0,
        "HIGH_SLOPE_TERR": reg_df["slope_max_m_km"].to_numpy() >= 10.0,
        "URBAN_METRO": reg_df["peak_urban_pct"].to_numpy() >= 20.0,
        "WARM_SEASON": reg_df["doy_cos"].to_numpy() < 0.0,
        "COOL_SEASON": reg_df["doy_cos"].to_numpy() >= 0.0,
    }
    regime_scores: Dict[str, Any] = {}
    for rk, rm in reg_masks.items():
        if int(rm.sum()) >= 8 and len(np.unique(y_ev[rm])) == 2:
            regime_scores[rk] = {
                "n": int(rm.sum()),
                "det_brier": full_prob_metrics(y_ev[rm], p_det[rm], ref_rate)["brier"],
                "ml_brier": full_prob_metrics(y_ev[rm], oof_cal[rm], ref_rate)["brier"],
                "ml_auc": full_prob_metrics(y_ev[rm], oof_cal[rm], ref_rate)["roc_auc"],
            }

    return {"n_corridors": int(len(df)), "oof_det": m_det, "oof_ml": m_ml, "regimes": regime_scores, "production_ready": improved}


def predict_corridor_prob(bundle: Dict[str, Any], cor: Dict[str, Any], day_num: int, valid_start_utc: str) -> float:
    row = corridor_to_feature_row(cor, day_num, valid_start_utc)
    X = pd.DataFrame([row]).reindex(columns=bundle["feature_cols"], fill_value=np.nan)
    raw = float(np.mean([m.predict_proba(X)[0, 1] for m in bundle["estimators"]]))
    cal = bundle.get("calibrator")
    prob = float(cal.predict_proba(np.array([raw]))[0]) if cal is not None else raw
    return round(100.0 * prob, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train CSU-MLP-style AI ERO supervised calibration layer.")
    ap.add_argument("--verify-pipeline", action="store_true", help="Run non-saving synthetic pipeline check.")
    args = ap.parse_args()

    df = load_verified_corridor_dataset()
    print(f"=== AI ERO Supervised Calibration Status ===")
    print(f"  Real verified corridors banked: {len(df)} / {MIN_REAL_CORRIDORS} required for production gate")

    if args.verify_pipeline:
        rng = np.random.default_rng(42)
        n = 120
        syn_rows = []
        for i in range(n):
            raw_p = float(rng.uniform(5.0, 65.0))
            pwat = float(rng.uniform(0.6, 2.2))
            ups = float(rng.uniform(0.0, 2200.0))
            ari5_p = float(rng.uniform(0.0, 60.0))
            logit = -2.4 + 0.045 * raw_p + 0.9 * (pwat - 1.2) + 0.0005 * ups + 0.02 * ari5_p
            y_hit = int(rng.random() < (1.0 / (1.0 + math.exp(-logit))))
            cor = {
                "center": [35.0, -92.0], "peak_score": raw_p, "ffw_proxy_prob_pct": raw_p * 0.9,
                "mpd_need_score": min(100.0, raw_p * 1.4), "peak_6h_p75_in": raw_p / 25.0,
                "train_prob_pct": raw_p * 0.6, "eff_ffg24_min_in": 3.0, "eff_ffg6_min_in": 2.0,
                "peak_urban_pct": float(rng.uniform(0.0, 65.0)), "cal_prob_2in_pct": raw_p,
                "aifs_ens": {"p50_in": 1.2, "p75_in": 1.8, "p90_in": 2.4, "p95_in": 2.9, "spread_in": 1.5},
                "aigefs": {"p50_in": 1.3, "p75_in": 2.0, "p90_in": 2.8, "p95_in": 3.4, "spread_in": 1.9},
                "synoptics": {"ari5_min_in": 3.2, "ari5_prob_pct": ari5_p, "slope_max_m_km": 6.0, "pwat_max_in": pwat, "ivt850_max": 300.0, "upslope_flux_max": ups, "lapse_850_500_c": 22.0, "flow_700_500_kt": 30.0, "pwat_pct_norm_max": round(100.0 * pwat / 1.15, 1), "pwat_anom_in_max": round(pwat - 1.15, 3), "pwat_anom_x_lapse": round(max(0.0, pwat - 1.15) * 6.5, 3), "pwat_anom_x_ivt": round(max(0.0, pwat - 1.15) * 300.0, 1)},
            }
            r = corridor_to_feature_row(cor, (i % 5) + 1, f"2026-06-{(i % 28) + 1:02d}T12:00Z")
            r["valid_date"] = f"2026-06-{(i % 28) + 1:02d}"
            r["y_hit_125km"] = y_hit
            syn_rows.append(r)
        res = fit_and_evaluate(pd.DataFrame(syn_rows), save_bundle=False)
        print(f"  [Pipeline Self-Test OK] Det Brier={res['oof_det']['brier']:.4f} -> ML+Beta Brier={res['oof_ml']['brier']:.4f} (no file saved)")
        return

    if len(df) < MIN_REAL_CORRIDORS:
        print(f"  [WAITING] Passive flywheel is collecting real verified corridors ({len(df)}/{MIN_REAL_CORRIDORS}). No production model overwritten.")
        return

    res = fit_and_evaluate(df, save_bundle=True)
    print(f"  Trained AI ERO ML layer: Det Brier={res['oof_det']['brier']:.4f} | ML Brier={res['oof_ml']['brier']:.4f} | production_ready={res['production_ready']}")


if __name__ == "__main__":
    main()
