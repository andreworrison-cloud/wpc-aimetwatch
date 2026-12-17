"""
ml_eval_utils.py -- Calibration, Rare-Event Diagnostics & Spatial Verification Utilities
Includes:
  - BetaCalibrator (Kull et al. 2017, 2-feature log-odds calibration)
  - Isotonic & Platt wrappers
  - Expected Calibration Error (ECE), Reliability Tables, Brier Skill Score (BSS)
  - Spatial Fractions Skill Score (FSS) for gridded QPF/ERO verification
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


class BetaCalibrator:
    """Beta calibration (Kull et al., AISTATS 2017): logistic map on [ln(p), -ln(1-p)]."""

    def __init__(self) -> None:
        self._lr = LogisticRegression()
        self.fitted_ = False

    @staticmethod
    def _transform(p: np.ndarray) -> np.ndarray:
        pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.column_stack([np.log(pc), -np.log(1.0 - pc)])

    def fit(self, p: np.ndarray, y: np.ndarray) -> "BetaCalibrator":
        X = self._transform(p)
        self._lr.fit(X, np.asarray(y, dtype=int))
        self.fitted_ = True
        return self

    def predict_proba(self, p: np.ndarray) -> np.ndarray:
        X = self._transform(p)
        return np.clip(self._lr.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)


class IsotonicCalibrator:
    """Monotonic isotonic regression calibrator clipped to valid probabilities."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        self.fitted_ = False

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6), np.asarray(y, dtype=float))
        self.fitted_ = True
        return self

    def predict_proba(self, p: np.ndarray) -> np.ndarray:
        return np.clip(self._iso.predict(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)), 1e-6, 1.0 - 1e-6)


def expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return round(float(ece), 4)


def full_prob_metrics(y_true: np.ndarray, p_pred: np.ndarray, ref_rate: float) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_pred, dtype=float), 1e-6, 1.0 - 1e-6)
    br = float(brier_score_loss(y, p))
    br_ref = float(brier_score_loss(y, np.full_like(p, float(ref_rate))))
    bss = 1.0 - br / br_ref if br_ref > 1e-9 else 0.0
    return {
        "n": int(len(y)),
        "obs_pct": round(100.0 * float(np.mean(y)), 2),
        "pred_pct": round(100.0 * float(np.mean(p)), 2),
        "bias_pct": round(100.0 * float(np.mean(p) - np.mean(y)), 2),
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) > 1 else None,
        "pr_auc": round(float(average_precision_score(y, p)), 4) if len(np.unique(y)) > 1 else None,
        "brier": round(br, 5),
        "bss": round(bss, 4),
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 5),
        "ece": expected_calibration_error(y, p, n_bins=10),
    }


def reliability_table(y_true: np.ndarray, p_pred: np.ndarray, edges: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    rows = []
    for lo, hi in edges:
        m = (p >= lo) & (p < hi)
        if np.any(m):
            rows.append({
                "bin": f"{int(round(100*lo))}-{int(round(100*min(hi, 1.0)))}%",
                "n": int(np.sum(m)),
                "pred_pct": round(100.0 * float(np.mean(p[m])), 2),
                "obs_pct": round(100.0 * float(np.mean(y[m])), 2),
            })
    return rows


def compute_fss(fcst_grid: np.ndarray, obs_grid: np.ndarray, fcst_thresh: float, obs_thresh: float, window_cells: int = 3) -> float:
    """
    Roberts & Lean (2008) Fractions Skill Score (FSS) on 2D grids.
    window_cells=3 on a 0.25-deg grid corresponds to ~75 km neighborhood; window_cells=5 on 0.1-deg ~50 km.
    """
    f_bin = (np.asarray(fcst_grid, dtype=float) >= fcst_thresh).astype(np.float64)
    o_bin = (np.asarray(obs_grid, dtype=float) >= obs_thresh).astype(np.float64)
    f_frac = ndimage.uniform_filter(f_bin, size=window_cells, mode="constant", cval=0.0)
    o_frac = ndimage.uniform_filter(o_bin, size=window_cells, mode="constant", cval=0.0)
    num = float(np.mean((f_frac - o_frac) ** 2))
    den = float(np.mean(f_frac ** 2) + np.mean(o_frac ** 2))
    if den <= 1e-12:
        return 1.0
    return round(float(1.0 - num / den), 4)
