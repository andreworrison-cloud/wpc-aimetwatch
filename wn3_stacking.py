"""
wn3_stacking.py -- Phase 4 WeatherNext 3 Multi-Resolution Stacking Scaffold
Bridges hourly ~11 km WeatherNext 3 QPF with the 12-member HRRR/RRFS TLE and Stage 2 ML:
  - Dormant (zero overhead) while Google WeatherNext 3 allowlist returns HTTP 403
  - Activates automatically once allowlist is granted: extracts 0-6h QPF, spread,
    and HRRR/RRFS-vs-WeatherNext agreement/disagreement features
  - Trains & applies a production-gated Stage 2 stacking meta-learner (N >= 60 real cases)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ml_eval_utils import full_prob_metrics

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
MODEL_DIR = ROOT / "models"
TLE_LEDGER_PATH = BENCH_DIR / "ml_ledger_tle.jsonl"
STACK_MODEL_PATH = MODEL_DIR / "stage2_wn3_stack_v1.joblib"

MIN_REAL_WN3_CASES = 60

_PROBE_CACHE: Dict[str, Any] = {"checked_at": 0.0, "active": False, "note": "Not probed yet"}
_STACK_BUNDLE_CACHE: Optional[Dict[str, Any]] = None
_STACK_BUNDLE_LOADED: bool = False

STACK_FEATURE_COLS = [
    "stage2_any_logit",
    "stage2_con_logit",
    "stage2_ffe_logit",
    "wn3_max_1hr_p90_in",
    "wn3_max_3hr_p90_in",
    "wn3_max_6hr_p90_in",
    "wn3_spread_3h_in",
    "wn3_spread_6h_in",
    "wn3_vs_cam_3h_diff_in",
    "wn3_vs_cam_6h_diff_in",
    "wn3_vs_cam_3h_ratio",
    "wn3_cam_agreement_score",
]


def _logit(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _load_stack_bundle() -> Optional[Dict[str, Any]]:
    global _STACK_BUNDLE_CACHE, _STACK_BUNDLE_LOADED
    if _STACK_BUNDLE_LOADED:
        return _STACK_BUNDLE_CACHE
    _STACK_BUNDLE_LOADED = True
    if STACK_MODEL_PATH.exists():
        try:
            b = joblib.load(STACK_MODEL_PATH)
            if isinstance(b, dict) and b.get("production_ready"):
                _STACK_BUNDLE_CACHE = b
        except Exception:
            _STACK_BUNDLE_CACHE = None
    return _STACK_BUNDLE_CACHE


def probe_wn3_available(mw_mod: Any = None, force: bool = False) -> bool:
    """Fast cached allowlist check; reuses metwatch_web._WN3_STATUS when available."""
    now_ts = time.time()
    if mw_mod is not None and hasattr(mw_mod, "_WN3_STATUS"):
        st = getattr(mw_mod, "_WN3_STATUS")
        if not force and (now_ts - float(st.get("checked_at", 0.0)) < 600.0):
            return bool(st.get("active", False))

    if not force and (now_ts - float(_PROBE_CACHE["checked_at"]) < 600.0):
        return bool(_PROBE_CACHE["active"])

    active = False
    note = "Waiting on Google WeatherNext 3 allowlist"
    try:
        import obstore
        probe = obstore.store.GCSStore(
            bucket="weathernext3_statistics_spatial",
            prefix="weathernext_3_0_0_statistics/zarr",
        )
        probe.list_with_delimiter()
        active = True
        note = "Allowlist active"
    except Exception as exc:
        msg = str(exc)
        note = "Waiting on Google WeatherNext 3 allowlist (HTTP 403)" if ("403" in msg or "Forbidden" in msg) else msg[:120]

    _PROBE_CACHE.update({"checked_at": now_ts, "active": active, "note": note})
    if mw_mod is not None and hasattr(mw_mod, "_WN3_STATUS"):
        getattr(mw_mod, "_WN3_STATUS").update({"checked_at": now_ts, "active": active, "note": note})
    return active


def compute_cam_wn3_agreement(
    qpf_summary: Dict[str, Any],
    wn3_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Computes HRRR/RRFS-vs-WeatherNext 3 agreement, disagreement, and spread features."""
    def _f(v: Any, default: float = 0.0) -> float:
        try:
            x = float(v)
            return x if math.isfinite(x) else default
        except Exception:
            return default

    w1 = _f(wn3_data.get("max_1hr_p90_in"))
    w3 = _f(wn3_data.get("max_3hr_p90_in"))
    w6 = _f(wn3_data.get("max_6hr_p90_in"), w3 * 1.25)
    w3_mean = _f(wn3_data.get("max_3hr_mean_in"), w3 * 0.55)
    w6_mean = _f(wn3_data.get("max_6hr_mean_in"), w6 * 0.55)
    w3_spread = _f(wn3_data.get("spread_3hr_in"), max(0.0, w3 - w3_mean))
    w6_spread = _f(wn3_data.get("spread_6hr_in"), max(0.0, w6 - w6_mean))

    cam3 = _f(qpf_summary.get("p75_peak_3hr_in"), _f(qpf_summary.get("med_peak_3hr_in")))
    cam6 = _f(qpf_summary.get("p75_total_max_in"), _f(qpf_summary.get("med_total_max_in")))

    diff3 = round(w3 - cam3, 2)
    diff6 = round(w6 - cam6, 2)
    ratio3 = round((w3 + 0.10) / (cam3 + 0.10), 2)
    denom = max(w3, cam3, 0.75)
    agree = round(max(0.0, min(1.0, 1.0 - abs(w3 - cam3) / denom)), 3)

    if w3 >= 1.50 and cam3 >= 1.50 and agree >= 0.70:
        flag = "LOCKED_IN"
    elif diff3 >= 0.65 and ratio3 >= 1.35:
        flag = "WN3_WETTER_SIGNAL"
    elif diff3 <= -0.65 and ratio3 <= 0.70:
        flag = "CAM_WETTER_UNCERTAIN"
    else:
        flag = "MODERATE_SPREAD"

    return {
        "status": "ACTIVE",
        "active": True,
        "init_utc": str(wn3_data.get("init_utc") or ""),
        "wn3_max_1hr_p90_in": round(w1, 2),
        "wn3_max_3hr_p90_in": round(w3, 2),
        "wn3_max_6hr_p90_in": round(w6, 2),
        "wn3_spread_3h_in": round(w3_spread, 2),
        "wn3_spread_6h_in": round(w6_spread, 2),
        "wn3_vs_cam_3h_diff_in": diff3,
        "wn3_vs_cam_6h_diff_in": diff6,
        "wn3_vs_cam_3h_ratio": ratio3,
        "wn3_cam_agreement_score": agree,
        "agreement_flag": flag,
        "liquid_frac_pct": wn3_data.get("liquid_frac_pct"),
        "precip_phase": wn3_data.get("precip_phase"),
    }


def evaluate_candidate_wn3_stack(
    poly: Any,
    qpf_summary: Dict[str, Any],
    ml_summary: Dict[str, Any],
    mw_mod: Any = None,
    is_historical: bool = False,
    valid_start_utc: Any = None,
    window_hours: int = 6,
) -> Dict[str, Any]:
    """
    Safe candidate hook for tle_qpf_engine.py.
    Returns compact PENDING stub when allowlist is inactive or during historical replay.
    """
    if is_historical or mw_mod is None or not hasattr(mw_mod, "check_weathernext3_qpf"):
        return {"status": "DORMANT", "active": False}
    if not probe_wn3_available(mw_mod, force=False):
        return {"status": "PENDING", "active": False, "note": _PROBE_CACHE.get("note", "Waiting on allowlist")}

    try:
        wn3 = mw_mod.check_weathernext3_qpf(poly, valid_start_utc=valid_start_utc, window_hours=window_hours)
    except Exception as exc:
        return {"status": "ERROR", "active": False, "note": str(exc)[:100]}

    if not wn3 or wn3.get("status") != "ACTIVE" or wn3.get("max_3hr_p90_in") is None:
        return {"status": "PENDING", "active": False, "note": str((wn3 or {}).get("detail") or "No active WN3 grid")}

    out = compute_cam_wn3_agreement(qpf_summary, wn3)

    # Apply production-gated Stage 2 + WN3 stacking meta-learner if ready
    bundle = _load_stack_bundle()
    if bundle is not None:
        try:
            row = {
                "stage2_any_logit": _logit(float(ml_summary.get("mean_any_pct", 0.0)) / 100.0),
                "stage2_con_logit": _logit(float(ml_summary.get("mean_con_pct", 0.0)) / 100.0),
                "stage2_ffe_logit": _logit(float(ml_summary.get("mean_ffe_pct", 0.0)) / 100.0),
                **{k: float(out.get(k, 0.0)) for k in STACK_FEATURE_COLS if k in out},
            }
            X = pd.DataFrame([row]).reindex(columns=bundle["feature_cols"], fill_value=0.0)
            p_any = float(bundle["any_ffw_meta"].predict_proba(X)[0, 1])
            p_con = min(p_any, float(bundle["con_ffe_meta"].predict_proba(X)[0, 1]))
            out["stacked_any_pct"] = round(100.0 * p_any, 1)
            out["stacked_con_pct"] = round(100.0 * p_con, 1)
            out["meta_stack_active"] = True
        except Exception:
            out["meta_stack_active"] = False
    else:
        out["meta_stack_active"] = False

    return out


def _load_real_wn3_rows() -> pd.DataFrame:
    if not TLE_LEDGER_PATH.exists():
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for ln in TLE_LEDGER_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if obj.get("case_type") != "CANDIDATE":
            continue
        ft = obj.get("features") or {}
        if not ft.get("wn3_active"):
            continue
        rows.append({
            "event_date": str(obj.get("event_utc") or "")[:10],
            "pred_any_pct": float(obj.get("pred_any_pct") or 0.0),
            "stage2_any_logit": _logit(float(obj.get("pred_any_pct") or 0.0) / 100.0),
            "stage2_con_logit": _logit(float(obj.get("pred_con_pct") or 0.0) / 100.0),
            "stage2_ffe_logit": _logit(float(obj.get("pred_ffe_pct") or 0.0) / 100.0),
            "wn3_max_1hr_p90_in": float(ft.get("wn3_max_1hr_p90_in") or 0.0),
            "wn3_max_3hr_p90_in": float(ft.get("wn3_max_3hr_p90_in") or 0.0),
            "wn3_max_6hr_p90_in": float(ft.get("wn3_max_6hr_p90_in") or 0.0),
            "wn3_spread_3h_in": float(ft.get("wn3_spread_3h_in") or 0.0),
            "wn3_spread_6h_in": float(ft.get("wn3_spread_6h_in") or 0.0),
            "wn3_vs_cam_3h_diff_in": float(ft.get("wn3_vs_cam_3h_diff_in") or 0.0),
            "wn3_vs_cam_6h_diff_in": float(ft.get("wn3_vs_cam_6h_diff_in") or 0.0),
            "wn3_vs_cam_3h_ratio": float(ft.get("wn3_vs_cam_3h_ratio") or 1.0),
            "wn3_cam_agreement_score": float(ft.get("wn3_cam_agreement_score") or 0.5),
            "y_any": 1 if obj.get("hit_any") else 0,
            "y_con": 1 if obj.get("hit_con") else 0,
        })
    return pd.DataFrame(rows)


def train_wn3_stacker(df: pd.DataFrame, save_bundle: bool = True) -> Dict[str, Any]:
    X = df[STACK_FEATURE_COLS].astype(float)
    y_any = df["y_any"].astype(int).to_numpy()
    y_con = df["y_con"].astype(int).to_numpy()
    dates = df["event_date"].astype(str).to_numpy()
    uniq_dates = sorted(np.unique(dates))
    chunks = np.array_split(uniq_dates, min(5, max(2, len(uniq_dates))))

    oof_any = np.full(len(df), np.nan, dtype=float)
    for ch in chunks:
        va = np.isin(dates, ch)
        tr = ~va
        if len(np.unique(y_any[tr])) < 2 or not np.any(va):
            continue
        m = LogisticRegression(alpha=2.0, max_iter=500).fit(X.loc[tr], y_any[tr])
        oof_any[va] = m.predict_proba(X.loc[va])[:, 1]

    vm = ~np.isnan(oof_any)
    p_base = np.clip(df.loc[vm, "pred_any_pct"].to_numpy() / 100.0, 1e-4, 1.0 - 1e-4)
    ref = float(np.mean(y_any[vm]))
    m_base = full_prob_metrics(y_any[vm], p_base, ref)
    m_stack = full_prob_metrics(y_any[vm], oof_any[vm], ref)
    ready = bool(len(df) >= MIN_REAL_WN3_CASES and m_stack["brier"] < m_base["brier"])

    if save_bundle:
        m_any = LogisticRegression(alpha=2.0, max_iter=500).fit(X, y_any)
        m_con = LogisticRegression(alpha=2.0, max_iter=500).fit(X, y_con) if len(np.unique(y_con)) > 1 else m_any
        bundle = {
            "schema_version": "stage2_wn3_stack_v1",
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_cases": int(len(df)),
            "feature_cols": STACK_FEATURE_COLS,
            "any_ffw_meta": m_any,
            "con_ffe_meta": m_con,
            "oof_base_metrics": m_base,
            "oof_stack_metrics": m_stack,
            "production_ready": ready,
        }
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, STACK_MODEL_PATH)

    return {"n_cases": int(len(df)), "oof_base": m_base, "oof_stack": m_stack, "production_ready": ready}


def main() -> None:
    ap = argparse.ArgumentParser(description="WeatherNext 3 multi-resolution Stage 2 meta-stacker.")
    ap.add_argument("--verify-pipeline", action="store_true", help="Run non-saving synthetic verification check.")
    args = ap.parse_args()

    df = _load_real_wn3_rows()
    print("=== WeatherNext 3 Multi-Resolution Stacking Status ===")
    print(f"  Allowlist active now       : {probe_wn3_available(force=False)} ({_PROBE_CACHE.get('note')})")
    print(f"  Real verified WN3 cases    : {len(df)} / {MIN_REAL_WN3_CASES} required for production gate")

    if args.verify_pipeline:
        rng = np.random.default_rng(7)
        rows = []
        for i in range(120):
            base_p = float(rng.uniform(0.10, 0.85))
            cam3 = float(rng.uniform(0.8, 3.2))
            wn3_3 = float(max(0.2, cam3 + rng.normal(0.0, 0.9)))
            agree = max(0.0, min(1.0, 1.0 - abs(wn3_3 - cam3) / max(wn3_3, cam3, 0.75)))
            true_z = _logit(base_p) + 0.85 * (wn3_3 - cam3) + 0.6 * (agree - 0.5)
            y_a = int(rng.random() < (1.0 / (1.0 + math.exp(-true_z))))
            y_c = int(y_a and rng.random() < 0.40)
            rows.append({
                "event_date": f"2026-07-{(i % 25) + 1:02d}",
                "pred_any_pct": 100.0 * base_p,
                "stage2_any_logit": _logit(base_p),
                "stage2_con_logit": _logit(base_p * 0.45),
                "stage2_ffe_logit": _logit(base_p * 0.08),
                "wn3_max_1hr_p90_in": wn3_3 * 0.55,
                "wn3_max_3hr_p90_in": wn3_3,
                "wn3_max_6hr_p90_in": wn3_3 * 1.25,
                "wn3_spread_3h_in": abs(wn3_3 - cam3) * 0.5,
                "wn3_spread_6h_in": abs(wn3_3 - cam3) * 0.65,
                "wn3_vs_cam_3h_diff_in": wn3_3 - cam3,
                "wn3_vs_cam_6h_diff_in": (wn3_3 - cam3) * 1.25,
                "wn3_vs_cam_3h_ratio": (wn3_3 + 0.1) / (cam3 + 0.1),
                "wn3_cam_agreement_score": agree,
                "y_any": y_a,
                "y_con": y_c,
            })
        res = train_wn3_stacker(pd.DataFrame(rows), save_bundle=False)
        print(f"  [Pipeline Self-Test OK] Base Brier={res['oof_base']['brier']:.4f} -> WN3-Stacked Brier={res['oof_stack']['brier']:.4f} (no file saved)")
        return

    if len(df) < MIN_REAL_WN3_CASES:
        print(f"  [WAITING] Dormant until allowlist opens and {MIN_REAL_WN3_CASES} real verified WN3 cases accumulate.")
        return

    res = train_wn3_stacker(df, save_bundle=True)
    print(f"  Trained WN3 stacker: Base Brier={res['oof_base']['brier']:.4f} | Stacked Brier={res['oof_stack']['brier']:.4f} | ready={res['production_ready']}")


if __name__ == "__main__":
    main()
