"""
passive_ml_flywheel.py -- Passive Verified-Case ML Ledger & 30-Day Drift Monitor
Maintains compact, version-control-safe JSONL training ledgers for:
  1. 0-12h TLE MPD Candidates + Missed CONUS FF.W Events (ml_ledger_tle.jsonl)
  2. Days 1-5 AI ERO Forecast Snapshots & Verified Outcomes (ai_ero_forecast_archive.jsonl / ml_ledger_ai_ero.jsonl)
  3. Rolling 7d / 30d / All-Time Calibration & Drift Summary (ml_drift_summary.json)
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ROOT / "benchmark_results"
TLE_LEDGER_PATH = BENCH_DIR / "ml_ledger_tle.jsonl"
ERO_ARCHIVE_PATH = BENCH_DIR / "ai_ero_forecast_archive.jsonl"
ERO_LEDGER_PATH = BENCH_DIR / "ml_ledger_ai_ero.jsonl"
DRIFT_SUMMARY_PATH = BENCH_DIR / "ml_drift_summary.json"
AI_ERO_LATEST_PATH = BENCH_DIR / "ai_ero_latest.json"

# 2025-2026 Stage 2 Prod Any-FFW climatological base rate for reference BSS
BASE_CLIMO_ANY_FFW = 0.6906


def _parse_iso(val: Any) -> Optional[datetime]:
    s = str(val or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%MZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s[:20] if "T" in s else s[:19], fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _load_jsonl_map(path: Path, key_field: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            k = obj.get(key_field)
            if k:
                out[str(k)] = obj
        except Exception:
            continue
    return out


def _write_jsonl_map(path: Path, mapping: Dict[str, Dict[str, Any]], sort_key) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(mapping.values(), key=sort_key)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _obs_tier_from_flags(hit_any: bool, hit_con: bool, hit_ffe: bool) -> str:
    if hit_ffe:
        return "EMERGENCY"
    if hit_con:
        return "CONSIDERABLE"
    if hit_any:
        return "BASE"
    return "NONE"


def sync_tle_ledger(
    records: List[Dict[str, Any]],
    summary: Dict[str, Any],
    verbose: bool = True,
) -> Dict[str, Any]:
    """Upserts verified TLE candidates and missed CONUS FF.Ws into ml_ledger_tle.jsonl."""
    ledger = _load_jsonl_map(TLE_LEDGER_PATH, "case_id")

    # Index forecast-time candidate snapshots from tle_recommender_history.jsonl
    cand_lookup: Dict[Tuple[str, str, float, float], Dict[str, Any]] = {}
    win_times: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for rec in records:
        bh = str(rec.get("base_hour_utc") or "")
        for wid, win in (rec.get("windows") or {}).items():
            win_times[(bh, wid)] = (
                str(win.get("valid_start_utc") or ""),
                str(win.get("valid_end_utc") or ""),
            )
            for c in (win.get("candidates") or []):
                cen = c.get("centroid") or [0.0, 0.0]
                if isinstance(cen, (list, tuple)) and len(cen) >= 2:
                    key = (bh, wid, round(float(cen[0]), 2), round(float(cen[1]), 2))
                    cand_lookup[key] = c

    added_cands = 0
    for r in (summary.get("results") or []):
        bh = str(r.get("base_hour_utc") or "")
        wid = str(r.get("window_id") or "")
        cen = r.get("centroid") or [0.0, 0.0]
        clat = round(float(cen[0]), 3) if isinstance(cen, (list, tuple)) and len(cen) >= 2 else 0.0
        clon = round(float(cen[1]), 3) if isinstance(cen, (list, tuple)) and len(cen) >= 2 else 0.0
        cid = f"cand|{bh}|{wid}|{clat:.2f}|{clon:.2f}"
        raw_c = cand_lookup.get((bh, wid, round(clat, 2), round(clon, 2))) or {}
        ms = raw_c.get("ml_summary") or {}
        qs = raw_c.get("qpf_summary") or {}
        hc = raw_c.get("hydro_context") or {}
        wn = raw_c.get("wn3_stack") or {}
        vstart, vend = win_times.get((bh, wid), ("", ""))

        row = {
            "case_id": cid,
            "case_type": "CANDIDATE",
            "event_utc": bh,
            "base_hour_utc": bh,
            "window_id": wid,
            "window_kind": r.get("window_kind"),
            "valid_start_utc": vstart,
            "valid_end_utc": vend,
            "ufvs_domain": r.get("domain") or raw_c.get("ufvs_domain"),
            "centroid_lat": clat,
            "centroid_lon": clon,
            "rec_tier": r.get("rec_tier"),
            "pred_any_pct": round(float(r.get("pred_any_pct") or 0.0), 1),
            "pred_con_pct": round(float(r.get("pred_con_pct") or 0.0), 1),
            "pred_ffe_pct": round(float(r.get("pred_ffe_pct") or 0.0), 1),
            "features": {
                "p75_any_pct": ms.get("p75_any_pct"),
                "p75_con_pct": ms.get("p75_con_pct"),
                "p75_ffe_pct": ms.get("p75_ffe_pct"),
                "n_any_support": ms.get("n_any_support"),
                "hrrr_support": ms.get("hrrr_support"),
                "rrfs_support": ms.get("rrfs_support"),
                "spread_km": raw_c.get("spread_km"),
                "peak_1hr_in": qs.get("med_peak_1hr_in") or qs.get("peak_1hr_in"),
                "peak_3hr_in": qs.get("med_peak_3hr_in") or qs.get("peak_3hr_in"),
                "total_max_in": qs.get("med_total_max_in") or qs.get("total_max_in"),
                "nb40_max_3h_in": qs.get("nb40_max_3h_in"),
                "nb40_max_6h_in": qs.get("nb40_max_6h_in"),
                "p90_total_in": qs.get("p90_total_in"),
                "p99_total_in": qs.get("p99_total_in"),
                "qpf_trend_3h_in": qs.get("qpf_trend_3h_in"),
                "med_training_hrs": qs.get("med_training_hrs"),
                "mrms_1hr_max_in": qs.get("mrms_1hr_max_in"),
                "mrms_3hr_max_in": qs.get("mrms_3hr_max_in"),
                "mrms_1h_to_3h_ratio": qs.get("mrms_1h_to_3h_ratio"),
                "max_ffg_pct": qs.get("p75_ffg_pct") or qs.get("med_ffg_pct") or raw_c.get("max_ffg_pct"),
                "urban_pct": (raw_c.get("hydro_surface") or {}).get("urban_mean_pct") or raw_c.get("urban_pct"),
                "soil_pct": (raw_c.get("hydro_surface") or {}).get("soil_mean_pct") or raw_c.get("soil_pct"),
                "burn_scar_count": (raw_c.get("hydro_surface") or {}).get("burn_scar_count"),
                "burn_scar_overlap_pct": (raw_c.get("hydro_surface") or {}).get("burn_scar_overlap_pct"),
                "ant_7d_mean_in": raw_c.get("cpc_ant_7d_in") or hc.get("ant_7d_mean_in"),
                "ant_api_in": raw_c.get("cpc_api_in") or hc.get("ant_api_in"),
                "elev_relief_m": raw_c.get("relief_m") or hc.get("elev_relief_m"),
                "poly_area_km2": raw_c.get("area_km2") or hc.get("poly_area_km2"),
                "active_ffw_count": raw_c.get("active_ffw_count"),
                "wn3_active": bool(wn.get("active")),
                "wn3_max_1hr_p90_in": wn.get("wn3_max_1hr_p90_in"),
                "wn3_max_3hr_p90_in": wn.get("wn3_max_3hr_p90_in"),
                "wn3_max_6hr_p90_in": wn.get("wn3_max_6hr_p90_in"),
                "wn3_spread_3h_in": wn.get("wn3_spread_3h_in"),
                "wn3_spread_6h_in": wn.get("wn3_spread_6h_in"),
                "wn3_vs_cam_3h_diff_in": wn.get("wn3_vs_cam_3h_diff_in"),
                "wn3_vs_cam_6h_diff_in": wn.get("wn3_vs_cam_6h_diff_in"),
                "wn3_vs_cam_3h_ratio": wn.get("wn3_vs_cam_3h_ratio"),
                "wn3_cam_agreement_score": wn.get("wn3_cam_agreement_score"),
                "wn3_agreement_flag": wn.get("agreement_flag"),
            },
            "obs_any_ffw": int(r.get("obs_any_ffw") or 0),
            "obs_con_ffw": int(r.get("obs_con_ffw") or 0),
            "obs_ffe": int(r.get("obs_ffe") or 0),
            "hit_any": bool(r.get("hit_any")),
            "hit_con": bool(r.get("hit_con")),
            "hit_ffe": bool(r.get("hit_ffe")),
            "obs_max_tier": _obs_tier_from_flags(bool(r.get("hit_any")), bool(r.get("hit_con")), bool(r.get("hit_ffe"))),
            "matched_wfos": r.get("matched_wfos") or [],
        }
        if cid not in ledger:
            added_cands += 1
        ledger[cid] = row

    added_misses = 0
    pod_block = summary.get("conus_ffw_pod") or {}
    for m in (pod_block.get("missed_events") or []):
        eid = str(m.get("eid") or m.get("label") or "")
        if not eid:
            continue
        cid = f"miss|{eid}"
        cen = m.get("centroid") or [0.0, 0.0]
        clat = round(float(cen[0]), 3) if isinstance(cen, (list, tuple)) and len(cen) >= 2 else 0.0
        clon = round(float(cen[1]), 3) if isinstance(cen, (list, tuple)) and len(cen) >= 2 else 0.0
        is_con = bool(m.get("is_con"))
        is_ffe = bool(m.get("is_ffe"))
        row = {
            "case_id": cid,
            "case_type": "MISSED_FFW",
            "event_utc": str(m.get("issue_utc") or ""),
            "eid": eid,
            "label": m.get("label"),
            "wfo": m.get("wfo"),
            "issue_utc": m.get("issue_utc"),
            "expire_utc": m.get("expire_utc"),
            "centroid_lat": clat,
            "centroid_lon": clon,
            "miss_reason": m.get("miss_reason"),
            "covering_hours": m.get("covering_hours") or [],
            "pred_any_pct": 0.0,
            "hit_any": True,
            "hit_con": is_con,
            "hit_ffe": is_ffe,
            "obs_max_tier": _obs_tier_from_flags(True, is_con, is_ffe),
        }
        if cid not in ledger:
            added_misses += 1
        ledger[cid] = row

    _write_jsonl_map(TLE_LEDGER_PATH, ledger, sort_key=lambda x: (str(x.get("event_utc") or ""), str(x.get("case_id") or "")))
    drift = compute_drift_summary(verbose=False)
    if verbose:
        n_c = sum(1 for v in ledger.values() if v.get("case_type") == "CANDIDATE")
        n_m = sum(1 for v in ledger.values() if v.get("case_type") == "MISSED_FFW")
        print(
            f"[Flywheel] TLE ledger synced: {n_c} candidates (+{added_cands} new), "
            f"{n_m} missed FF.Ws (+{added_misses} new) | 30d status={drift['tle_30d']['status']}"
        )
    return drift


def record_and_verify_ai_ero(payload: Optional[Dict[str, Any]] = None, verbose: bool = True) -> Dict[str, Any]:
    """Archives current Days 1-5 AI ERO snapshot and passively verifies matured 12Z-12Z days."""
    if payload is None:
        if not AI_ERO_LATEST_PATH.exists():
            return compute_drift_summary(verbose=False)
        payload = json.loads(AI_ERO_LATEST_PATH.read_text(encoding="utf-8"))

    archive = _load_jsonl_map(ERO_ARCHIVE_PATH, "snap_id")
    lead_cyc = str(payload.get("lead_cycle_utc") or payload.get("generated_utc") or "")
    cycles = payload.get("cycles") or {}

    new_snaps = 0
    for d in (payload.get("days") or []):
        dnum = int(d.get("day_num") or d.get("day") or 0)
        vstart = str(d.get("valid_start_utc") or "")
        vend = str(d.get("valid_end_utc") or "")
        if not dnum or not vstart or not vend:
            continue
        sid = f"{lead_cyc}|D{dnum}|{vstart}"
        corridors_compact = []
        for cor in (d.get("corridors") or d.get("focus_areas") or [])[:5]:
            corridors_compact.append({
                "tier": cor.get("tier"),
                "lat": cor.get("lat") or (cor.get("center") or cor.get("centroid") or [None, None])[0],
                "lon": cor.get("lon") or (cor.get("center") or cor.get("centroid") or [None, None])[1],
                "peak_score": cor.get("peak_score"),
                "ffw_proxy_prob_pct": cor.get("ffw_proxy_prob_pct"),
                "mpd_need_score": cor.get("mpd_need_score"),
                "peak_6h_p75_in": cor.get("peak_6h_p75_in"),
                "train_prob_pct": cor.get("train_prob_pct"),
                "eff_ffg24_min_in": cor.get("eff_ffg24_min_in"),
                "eff_ffg6_min_in": cor.get("eff_ffg6_min_in"),
                "peak_urban_pct": cor.get("peak_urban_pct"),
                "cal_prob_2in_pct": cor.get("cal_prob_2in_pct"),
                "aifs_p50_in": (cor.get("aifs_ens") or {}).get("p50_in"),
                "aifs_p75_in": (cor.get("aifs_ens") or {}).get("p75_in"),
                "aifs_p90_in": (cor.get("aifs_ens") or {}).get("p90_in"),
                "aifs_p95_in": (cor.get("aifs_ens") or {}).get("p95_in"),
                "aifs_spread_in": (cor.get("aifs_ens") or {}).get("spread_in"),
                "aigefs_p50_in": (cor.get("aigefs") or {}).get("p50_in"),
                "aigefs_p75_in": (cor.get("aigefs") or {}).get("p75_in"),
                "aigefs_p90_in": (cor.get("aigefs") or {}).get("p90_in"),
                "aigefs_p95_in": (cor.get("aigefs") or {}).get("p95_in"),
                "aigefs_spread_in": (cor.get("aigefs") or {}).get("spread_in"),
                "synoptics": cor.get("synoptics") or {},
                "flags": cor.get("flags") or [],
            })
        snap = {
            "snap_id": sid,
            "lead_cycle_utc": lead_cyc,
            "day_num": dnum,
            "label": d.get("label") or f"Day {dnum}",
            "valid_start_utc": vstart,
            "valid_end_utc": vend,
            "max_ero_tier": d.get("max_ero_tier"),
            "max_ero_prob_pct": d.get("max_ero_prob_pct"),
            "max_ffw_prob_pct": d.get("max_ffw_prob_pct"),
            "mpd_need_score": d.get("mpd_need_score"),
            "mpd_need_tier": d.get("mpd_need_tier"),
            "max_6h_p75_in": d.get("max_6h_p75_in"),
            "n_aifs_ens": d.get("n_aifs_ens"),
            "n_aigefs": d.get("n_aigefs"),
            "ec_aifs_ens_cycle": cycles.get("ec_aifs_ens"),
            "aigefs_cycle": cycles.get("aigefs"),
            "corridors": corridors_compact,
        }
        if sid not in archive:
            new_snaps += 1
        archive[sid] = snap

    _write_jsonl_map(ERO_ARCHIVE_PATH, archive, sort_key=lambda x: (str(x.get("valid_start_utc") or ""), int(x.get("day_num") or 0), str(x.get("lead_cycle_utc") or "")))

    # Verify matured 12Z-12Z ERO days (up to 14 most recent unverified days per run)
    now_utc = datetime.now(timezone.utc)
    ero_ledger = _load_jsonl_map(ERO_LEDGER_PATH, "snap_id")
    matured = []
    for sid, snap in archive.items():
        if sid in ero_ledger:
            continue
        ed = _parse_iso(snap.get("valid_end_utc"))
        sd = _parse_iso(snap.get("valid_start_utc"))
        if sd and ed and ed <= now_utc and (now_utc - ed).days <= 21:
            matured.append((ed, sd, sid, snap))

    verified_now = 0
    if matured:
        try:
            import verify_tle_history as vth
            matured.sort(key=lambda t: t[0], reverse=True)
            day_cache: Dict[Tuple[str, str], Tuple[Optional[List[Dict[str, Any]]], bool]] = {}
            for ed, sd, sid, snap in matured[:14]:
                dkey = (snap["valid_start_utc"], snap["valid_end_utc"])
                if dkey not in day_cache:
                    day_cache[dkey] = vth.fetch_iem_ffw_details(sd, ed)
                ffws, ok = day_cache[dkey]
                if not ok or ffws is None:
                    continue
                conus_ffws = [ev for ev in ffws if ev.get("in_conus")]
                n_conus = len(conus_ffws)
                n_conus_con = sum(1 for ev in conus_ffws if ev.get("con"))
                n_conus_ffe = sum(1 for ev in conus_ffws if ev.get("ffe"))

                cor_hits = 0
                cor_evals = []
                for cor in (snap.get("corridors") or []):
                    lat, lon = cor.get("lat"), cor.get("lon")
                    if lat is None or lon is None:
                        continue
                    near = [
                        ev for ev in conus_ffws
                        if _haversine_km(float(lat), float(lon), float(ev["centroid"][0]), float(ev["centroid"][1])) <= 125.0
                    ]
                    hit = len(near) > 0
                    if hit:
                        cor_hits += 1
                    cor_evals.append({
                        "tier": cor.get("tier"),
                        "peak_score": cor.get("peak_score"),
                        "ffw_proxy_prob_pct": cor.get("ffw_proxy_prob_pct"),
                        "mpd_need_score": cor.get("mpd_need_score"),
                        "obs_ffw_125km": len(near),
                        "hit_125km": hit,
                    })

                p_max = float(snap.get("max_ero_prob_pct") or 0.0) / 100.0
                hit_day = n_conus > 0
                ero_ledger[sid] = {
                    "snap_id": sid,
                    "event_utc": snap["valid_start_utc"],
                    "lead_cycle_utc": snap["lead_cycle_utc"],
                    "day_num": snap["day_num"],
                    "valid_start_utc": snap["valid_start_utc"],
                    "valid_end_utc": snap["valid_end_utc"],
                    "max_ero_tier": snap.get("max_ero_tier"),
                    "max_ero_prob_pct": snap.get("max_ero_prob_pct"),
                    "max_ffw_prob_pct": snap.get("max_ffw_prob_pct"),
                    "mpd_need_score": snap.get("mpd_need_score"),
                    "max_6h_p75_in": snap.get("max_6h_p75_in"),
                    "obs_conus_ffw": n_conus,
                    "obs_conus_con": n_conus_con,
                    "obs_conus_ffe": n_conus_ffe,
                    "corridors_scored": len(cor_evals),
                    "corridors_hit_125km": cor_hits,
                    "corridor_evals": cor_evals,
                    "brier_day_any": round((p_max - (1.0 if hit_day else 0.0)) ** 2, 4),
                }
                verified_now += 1
            _write_jsonl_map(ERO_LEDGER_PATH, ero_ledger, sort_key=lambda x: (str(x.get("valid_start_utc") or ""), int(x.get("day_num") or 0)))
        except Exception as exc:
            if verbose:
                print(f"[Flywheel] AI ERO passive verification deferred: {exc}")

    drift = compute_drift_summary(verbose=False)
    if verbose:
        print(
            f"[Flywheel] AI ERO archive: {len(archive)} snapshots (+{new_snaps} new) | "
            f"Verified ERO days: {len(ero_ledger)} (+{verified_now} new)"
        )
    return drift


def _tle_window_stats(cands: List[Dict[str, Any]], misses: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(cands)
    n_miss = len(misses)
    if n == 0:
        return {
            "status": "COLLECTING",
            "n_candidates": 0,
            "n_missed_ffw": n_miss,
            "hit_rate_pct": None,
            "mean_pred_pct": None,
            "bias_pct": None,
            "brier_any": None,
            "bss_vs_prod_climo": None,
            "reliability_bins": [],
        }

    preds = [float(x.get("pred_any_pct") or 0.0) / 100.0 for x in cands]
    obs = [1.0 if x.get("hit_any") else 0.0 for x in cands]
    mean_p = sum(preds) / n
    obs_r = sum(obs) / n
    brier = sum((p - y) ** 2 for p, y in zip(preds, obs)) / n
    brier_ref = sum((BASE_CLIMO_ANY_FFW - y) ** 2 for y in obs) / n
    bss = (1.0 - brier / brier_ref) if brier_ref > 1e-6 else None
    bias_pct = round(100.0 * (mean_p - obs_r), 1)

    bins_out = []
    for lo, hi, lbl in ((0.0, 0.25, "0-25%"), (0.25, 0.50, "25-50%"), (0.50, 0.75, "50-75%"), (0.75, 1.01, "75-100%")):
        idxs = [i for i, p in enumerate(preds) if lo <= p < hi]
        if idxs:
            bins_out.append({
                "bin": lbl,
                "n": len(idxs),
                "pred_pct": round(100.0 * sum(preds[i] for i in idxs) / len(idxs), 1),
                "obs_pct": round(100.0 * sum(obs[i] for i in idxs) / len(idxs), 1),
            })

    if n < 15:
        status = "COLLECTING"
    elif abs(bias_pct) >= 15.0 or brier >= 0.24:
        status = "DRIFT_ALERT"
    elif abs(bias_pct) >= 10.0 or brier >= 0.20:
        status = "WATCH_BIAS"
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "n_candidates": n,
        "n_missed_ffw": n_miss,
        "hit_rate_pct": round(100.0 * obs_r, 1),
        "mean_pred_pct": round(100.0 * mean_p, 1),
        "bias_pct": bias_pct,
        "brier_any": round(brier, 4),
        "bss_vs_prod_climo": round(bss, 3) if bss is not None else None,
        "reliability_bins": bins_out,
    }


def compute_drift_summary(verbose: bool = True) -> Dict[str, Any]:
    """Computes rolling 7d / 30d / all-time drift metrics and writes ml_drift_summary.json."""
    now_utc = datetime.now(timezone.utc)
    tle_rows = list(_load_jsonl_map(TLE_LEDGER_PATH, "case_id").values())
    ero_rows = list(_load_jsonl_map(ERO_LEDGER_PATH, "snap_id").values())
    ero_arch = _load_jsonl_map(ERO_ARCHIVE_PATH, "snap_id")

    def _split_tle(days: Optional[int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        cands, misses = [], []
        cutoff = (now_utc - timedelta(days=days)) if days is not None else None
        for r in tle_rows:
            dt = _parse_iso(r.get("event_utc") or r.get("base_hour_utc") or r.get("issue_utc"))
            if cutoff is not None and (dt is None or dt < cutoff):
                continue
            if r.get("case_type") == "MISSED_FFW":
                misses.append(r)
            else:
                cands.append(r)
        return cands, misses

    c7, m7 = _split_tle(7)
    c30, m30 = _split_tle(30)
    call, mall = _split_tle(None)

    ero_by_day: Dict[str, Dict[str, Any]] = {}
    for dnum in range(1, 6):
        sub = [r for r in ero_rows if int(r.get("day_num") or 0) == dnum]
        if sub:
            n_cor = sum(int(r.get("corridors_scored") or 0) for r in sub)
            n_hit = sum(int(r.get("corridors_hit_125km") or 0) for r in sub)
            ero_by_day[f"D{dnum}"] = {
                "verified_days": len(sub),
                "corridors_scored": n_cor,
                "corridor_hit_pct": round(100.0 * n_hit / n_cor, 1) if n_cor else None,
                "mean_brier_day": round(sum(float(r.get("brier_day_any") or 0.0) for r in sub) / len(sub), 4),
            }

    out = {
        "updated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tle_7d": _tle_window_stats(c7, m7),
        "tle_30d": _tle_window_stats(c30, m30),
        "tle_all": _tle_window_stats(call, mall),
        "ai_ero": {
            "archived_snapshots": len(ero_arch),
            "verified_days_total": len(ero_rows),
            "by_lead_day": ero_by_day,
        },
        "retrain_policy": "Human-in-the-loop seasonal retrain when 30d status is DRIFT_ALERT or N >= 250 new verified cases.",
    }
    DRIFT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRIFT_SUMMARY_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    record_and_verify_ai_ero(verbose=True)
    compute_drift_summary(verbose=True)
