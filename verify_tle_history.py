"""
verify_tle_history.py -- Scores completed 6-hour TLE MPD Recommender windows
against genuine NWS Flash Flood Warnings (FF.W only: Base, Considerable, FFE)
from the Iowa Environmental Mesonet (IEM) SBW archive.

Tracks both:
  1. Candidate-level Hit Rate, Tier Calibration (MPD REC / LIKELY / WATCH), and Brier Score
  2. Event-level CONUS FF.W POD and Uncaptured / Missed FFW Ledger (including 0-candidate hours)

Usage:  python verify_tle_history.py
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import requests
from shapely.geometry import shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
HIST_PATH = ROOT / "benchmark_results" / "tle_recommender_history.jsonl"
VERIF_OUT_PATH = ROOT / "benchmark_results" / "tle_verification_summary.json"
IEM_CACHE_FILE = ROOT / "benchmark_results" / "iem_sbw_cache.json"
HDR = {"User-Agent": "WPC-MetWatch-TLE-Verifier/2.1 (weather.gov)"}
_IEM_CACHE = None
_VERIFY_DEADLINE = None

class VerificationBudgetExhausted(RuntimeError):
    """Cached results remain resumable; never publish an interrupted scorecard."""


def _remaining_budget() -> float:
    return float("inf") if _VERIFY_DEADLINE is None else _VERIFY_DEADLINE - time.monotonic()


# Strictly CONUS bounding box so AK/HI/PR/Guam FFWs do not register as CONUS misses
CONUS_LAT_MIN, CONUS_LAT_MAX = 24.0, 50.0
CONUS_LON_MIN, CONUS_LON_MAX = -126.0, -66.0

TIER_RANK = {
    "MISSED": 0,
    "MONITOR_LOW": 1,
    "LIKELY_MOD": 2,
    "ISSUE_HIGH": 3,
}


class _IemCachedResp:
    def __init__(self, data: Dict[str, Any]):
        self._data = data
        self.status_code = 200
        self.ok = True
        self.text = json.dumps(data)
        self.content = self.text.encode("utf-8")

    def json(self) -> Dict[str, Any]:
        return self._data

    def raise_for_status(self) -> None:
        return None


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


def _norm_tier(raw: Any) -> str:
    up = str(raw or "").strip().upper()
    if up in ("ISSUE_HIGH", "LIKELY_MOD", "MONITOR_LOW"):
        return up
    if "WATCH" in up or "MONITOR" in up:
        return "MONITOR_LOW"
    if "LIKELY" in up and "RECOMMEND" not in up and "ISSUE" not in up and "HIGH" not in up:
        return "LIKELY_MOD"
    if up:
        return "ISSUE_HIGH"
    return "MONITOR_LOW"


def _resilient_iem_sbw_get(url: str, **kwargs: Any) -> _IemCachedResp:
    parsed = urlparse(str(url))
    qp = {k: v[0] for k, v in parse_qs(parsed.query).items() if v}
    if isinstance(kwargs.get("params"), dict):
        for k, v in kwargs["params"].items():
            qp[str(k)] = str(v)
    sts_s = qp.get("sts", "")
    ets_s = qp.get("ets", "")
    ckey = f"{sts_s}|{ets_s}" if (sts_s or ets_s) else str(url)
    sts_dt = _parse_iso(sts_s)
    ets_dt = _parse_iso(ets_s)

    global _IEM_CACHE
    if _IEM_CACHE is None:
        try:
            _IEM_CACHE = json.loads(IEM_CACHE_FILE.read_text(encoding="utf-8")) if IEM_CACHE_FILE.exists() else {}
        except Exception:
            _IEM_CACHE = {}
    cache = _IEM_CACHE

    if ckey in cache and cache[ckey].get("finalized"):
        return _IemCachedResp(cache[ckey]["payload"])

    if _remaining_budget() <= 2:
        raise VerificationBudgetExhausted("Verification fetch budget reached; resume from cache")
    kwargs["timeout"] = max(float(kwargs.get("timeout") or 0), 30.0)
    normal_timeout = kwargs["timeout"]
    raw_js = None
    last_err: Optional[Exception] = None
    for attempt in range(4):
        remaining = _remaining_budget()
        if remaining <= 2:
            raise VerificationBudgetExhausted("Verification fetch budget reached; resume from cache")
        kwargs["timeout"] = min(normal_timeout, max(1, remaining - 1))
        try:
            r = requests.get(url, **kwargs)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                js = r.json()
                if isinstance(js, dict) and isinstance(js.get("features"), list):
                    raw_js = js
                    break
        except Exception as exc:
            last_err = exc
        if attempt < 3:
            time.sleep(max(0, min(1.5 * (2 ** attempt), _remaining_budget() - 1)))

    if raw_js is None:
        if ckey in cache and "payload" in cache[ckey]:
            return _IemCachedResp(cache[ckey]["payload"])
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"IEM SBW query timed out after 4 attempts for {ckey}")

    cleaned = []
    for feat in raw_js.get("features", []):
        props = feat.get("properties") or {}
        if props.get("phenomena") == "FF" and props.get("significance") == "W":
            p_beg = _parse_iso(props.get("polygon_begin"))
            p_end = _parse_iso(props.get("polygon_end"))
            st = str(props.get("status") or "").upper()
            if sts_dt and p_end and p_end <= sts_dt:
                continue
            if ets_dt and p_beg and p_beg >= ets_dt:
                continue
            if st in ("CAN", "EXP") and p_beg and p_end and p_beg >= p_end:
                continue
        cleaned.append(feat)

    payload = {"type": "FeatureCollection", "features": cleaned}
    now_u = datetime.now(timezone.utc)
    finalized = bool(ets_dt and now_u >= (ets_dt + timedelta(minutes=15)))
    cache[ckey] = {
        "checked_utc": now_u.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finalized": finalized,
        "payload": payload,
    }
    try:
        IEM_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = IEM_CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(IEM_CACHE_FILE)
    except Exception:
        pass

    return _IemCachedResp(payload)


def fetch_iem_ffw_details(start_utc: datetime, end_utc: datetime) -> Tuple[Optional[List[Dict[str, Any]]], bool]:
    """
    Returns (events_list, ok_flag) for genuine NWS Flash Flood Warnings (FF.W)
    active in [start_utc, end_utc]. Returns (None, False) if IEM fails all retries.
    """
    url = "https://mesonet.agron.iastate.edu/geojson/sbw.geojson"
    params = {
        "sts": start_utc.strftime("%Y-%m-%dT%H:%MZ"),
        "ets": end_utc.strftime("%Y-%m-%dT%H:%MZ"),
    }
    try:
        r = _resilient_iem_sbw_get(url, params=params, headers=HDR, timeout=30)
        feats = r.json().get("features") or []
    except VerificationBudgetExhausted:
        raise
    except Exception as exc:
        print(f"  [WARN] IEM SBW query failed ({start_utc}..{end_utc}): {exc}")
        return None, False

    by_event: Dict[str, Dict[str, Any]] = {}
    for idx, ff in enumerate(feats):
        props = ff.get("properties") or {}
        if props.get("phenomena") != "FF" or props.get("significance") != "W":
            continue
        try:
            geom = shape(ff["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
        except Exception:
            continue

        dmg_tags = {
            str(props.get(k) or "").upper()
            for k in ("damagetag", "floodtag_damage", "max_floodtag_damage")
        }
        is_ffe = bool(
            ("CATASTROPHIC" in dmg_tags)
            or props.get("is_emergency")
            or props.get("max_is_emergency")
        )
        is_con = bool(is_ffe or ("CONSIDERABLE" in dmg_tags))

        wfo = str(props.get("wfo") or "WFO").upper()
        ev_num = props.get("eventid", idx)
        yr = props.get("year") or start_utc.year
        eid = f"{wfo}_{yr}_{ev_num}"
        label = f"{wfo}#{ev_num}"
        st = str(props.get("status") or "NEW").upper()
        iss = str(props.get("issue") or props.get("polygon_begin") or "")
        exp = str(props.get("expire") or props.get("expire_utc") or props.get("polygon_end") or "")

        if eid not in by_event:
            by_event[eid] = {
                "eid": eid,
                "label": label,
                "wfo": wfo,
                "eventid": ev_num,
                "geom": geom,
                "con": is_con,
                "ffe": is_ffe,
                "issue_utc": iss,
                "expire_utc": exp,
                "statuses": {st},
            }
        else:
            cur = by_event[eid]
            cur["geom"] = unary_union([cur["geom"], geom])
            cur["con"] = cur["con"] or is_con
            cur["ffe"] = cur["ffe"] or is_ffe
            cur["statuses"].add(st)
            if iss and (not cur["issue_utc"] or iss < cur["issue_utc"]):
                cur["issue_utc"] = iss
            if exp and exp > cur["expire_utc"]:
                cur["expire_utc"] = exp

    events: List[Dict[str, Any]] = []
    for ev in by_event.values():
        c = ev["geom"].centroid
        lat, lon = round(float(c.y), 2), round(float(c.x), 2)
        in_conus = (CONUS_LAT_MIN <= lat <= CONUS_LAT_MAX) and (CONUS_LON_MIN <= lon <= CONUS_LON_MAX)
        events.append({
            "eid": ev["eid"],
            "label": ev["label"],
            "wfo": ev["wfo"],
            "eventid": ev["eventid"],
            "geom": ev["geom"],
            "con": ev["con"],
            "ffe": ev["ffe"],
            "issue_utc": ev["issue_utc"],
            "expire_utc": ev["expire_utc"],
            "statuses": sorted(ev["statuses"]),
            "centroid": [lat, lon],
            "in_conus": in_conus,
        })
    return events, True


def fetch_iem_ffw_events(start_utc: datetime, end_utc: datetime) -> List[Tuple[Any, bool, bool]]:
    """Backwards-compatible wrapper returning (geometry, is_con, is_ffe) tuples."""
    evs, ok = fetch_iem_ffw_details(start_utc, end_utc)
    if not ok or evs is None:
        return []
    return [(e["geom"], e["con"], e["ffe"]) for e in evs]


def _tier_bucket_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    hits = sum(1 for x in rows if x["hit_any"])
    return {
        "hits": hits,
        "total": n,
        "hit_rate_pct": round(100.0 * hits / n, 1) if n else None,
        "mean_pred_pct": round(sum(float(x["pred_any_pct"]) for x in rows) / n, 1) if n else None,
    }


def verify_all(verbose: bool = True) -> Dict[str, Any]:
    global _IEM_CACHE, _VERIFY_DEADLINE
    _IEM_CACHE = None
    budget = int(os.environ.get("METWATCH_VERIFY_BUDGET_SEC", "0"))
    _VERIFY_DEADLINE = time.monotonic() + budget if budget > 0 else None
    if not HIST_PATH.exists():
        if verbose:
            print("No tle_recommender_history.jsonl found yet.")
        return {"status": "EMPTY"}

    now_utc = datetime.now(timezone.utc)

    # Deduplicate archived scans by base_hour_utc (keeping latest entry for each UTC hour)
    scans_by_base: Dict[str, Dict[str, Any]] = {}
    for ln in HIST_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            bh = rec.get("base_hour_utc")
            if bh:
                scans_by_base[bh] = rec
        except Exception:
            continue
    records = [scans_by_base[k] for k in sorted(scans_by_base.keys())]

    completed_cands: List[Dict[str, Any]] = []
    pending_count = 0
    retry_windows = 0
    win_cache: Dict[Tuple[str, str], Tuple[Optional[List[Dict[str, Any]]], bool]] = {}

    # Event-level CONUS FF.W ledger across all completed 0-6h Act Now windows (incl. 0-candidate hours)
    conus_events: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        bh = rec.get("base_hour_utc") or ""
        base_dt = _parse_iso(bh)
        for wid, win in (rec.get("windows") or {}).items():
            start_s, end_s = win.get("valid_start_utc"), win.get("valid_end_utc")
            if not start_s or not end_s:
                continue
            start_dt = _parse_iso(start_s)
            end_dt = _parse_iso(end_s)
            if not start_dt or not end_dt:
                continue

            is_0_6h = bool(base_dt and abs((start_dt - base_dt).total_seconds()) <= 1800)
            win_kind = "0-6h" if is_0_6h else "6-12h"
            cands = win.get("candidates") or []

            if end_dt > now_utc:
                pending_count += len(cands)
                continue

            # For 6-12h windows with 0 candidates we don't need an IEM fetch;
            # for 0-6h windows we ALWAYS fetch IEM even with 0 candidates so Missed FFWs are captured!
            if not cands and not is_0_6h:
                continue

            ckey = (start_s, end_s)
            if ckey not in win_cache:
                win_cache[ckey] = fetch_iem_ffw_details(start_dt, end_dt)
            parsed_ffws, ok = win_cache[ckey]
            if not ok or parsed_ffws is None:
                retry_windows += 1
                continue

            cand_polys: List[Tuple[Any, str]] = []
            for c in cands:
                try:
                    c_poly = shape(c["geojson"]["geometry"])
                    c_buf = c_poly.buffer(0.04)  # ~4 km half-grid-cell boundary tolerance
                except Exception:
                    continue
                tier_norm = _norm_tier(c.get("rec_tier"))
                cand_polys.append((c_buf, tier_norm))

                n_any = n_con = n_ffe = 0
                matched_labels: List[str] = []
                for ev in parsed_ffws:
                    if c_buf.intersects(ev["geom"]):
                        n_any += 1
                        matched_labels.append(ev["label"])
                        if ev["con"]:
                            n_con += 1
                        if ev["ffe"]:
                            n_ffe += 1
                ms = c.get("ml_summary") or {}
                completed_cands.append({
                    "base_hour_utc": bh,
                    "window_id": wid,
                    "window_kind": win_kind,
                    "valid_window": f"{start_s[11:16]}-{end_s[11:16]}",
                    "domain": c.get("ufvs_domain"),
                    "centroid": c.get("centroid"),
                    "rec_tier": tier_norm,
                    "pred_any_pct": ms.get("mean_any_pct", 0.0),
                    "pred_con_pct": ms.get("mean_con_pct", 0.0),
                    "pred_ffe_pct": ms.get("mean_ffe_pct", 0.0),
                    "obs_any_ffw": n_any,
                    "obs_con_ffw": n_con,
                    "obs_ffe": n_ffe,
                    "matched_wfos": matched_labels[:8],
                    "hit_any": n_any > 0,
                    "hit_con": n_con > 0,
                    "hit_ffe": n_ffe > 0,
                })

            # Update CONUS event-level POD ledger on completed 0-6h windows
            if is_0_6h:
                for ev in parsed_ffws:
                    if not ev["in_conus"]:
                        continue
                    eid = ev["eid"]
                    if eid not in conus_events:
                        conus_events[eid] = {
                            "eid": eid,
                            "label": ev["label"],
                            "wfo": ev["wfo"],
                            "eventid": ev["eventid"],
                            "issue_utc": ev["issue_utc"],
                            "expire_utc": ev["expire_utc"],
                            "centroid": ev["centroid"],
                            "is_con": ev["con"],
                            "is_ffe": ev["ffe"],
                            "best_tier": "MISSED",
                            "covering_scans": [],
                            "had_any_box_in_conus": False,
                        }
                    entry = conus_events[eid]
                    entry["is_con"] = entry["is_con"] or ev["con"]
                    entry["is_ffe"] = entry["is_ffe"] or ev["ffe"]
                    if bh and bh not in entry["covering_scans"]:
                        entry["covering_scans"].append(bh)
                    if cand_polys:
                        entry["had_any_box_in_conus"] = True

                    for c_buf, t_norm in cand_polys:
                        if c_buf.intersects(ev["geom"]):
                            if TIER_RANK.get(t_norm, 0) > TIER_RANK.get(entry["best_tier"], 0):
                                entry["best_tier"] = t_norm

    # Build Tier Calibration Stats
    rec_rows = [x for x in completed_cands if x["rec_tier"] == "ISSUE_HIGH"]
    lik_rows = [x for x in completed_cands if x["rec_tier"] == "LIKELY_MOD"]
    act_rows = [x for x in completed_cands if x["rec_tier"] in ("ISSUE_HIGH", "LIKELY_MOD")]
    wat_rows = [x for x in completed_cands if x["rec_tier"] == "MONITOR_LOW"]

    tier_stats = {
        "ISSUE_HIGH": _tier_bucket_stats(rec_rows),
        "LIKELY_MOD": _tier_bucket_stats(lik_rows),
        "ACTIONABLE": _tier_bucket_stats(act_rows),
        "MONITOR_LOW": _tier_bucket_stats(wat_rows),
        "ALL": _tier_bucket_stats(completed_cands),
    }

    # Build CONUS FF.W POD & Uncaptured / Missed FFW Ledger
    all_ev_list = sorted(conus_events.values(), key=lambda e: (e["issue_utc"], e["eid"]))
    by_best = {"ISSUE_HIGH": 0, "LIKELY_MOD": 0, "MONITOR_LOW": 0, "MISSED": 0}
    missed_events: List[Dict[str, Any]] = []
    for e in all_ev_list:
        bt = e["best_tier"]
        by_best[bt] = by_best.get(bt, 0) + 1
        if bt == "MISSED":
            e["miss_reason"] = "OUTSIDE_BOX" if e["had_any_box_in_conus"] else "NO_BOX"
            missed_events.append({
                "eid": e["eid"],
                "label": e["label"],
                "wfo": e["wfo"],
                "eventid": e["eventid"],
                "issue_utc": e["issue_utc"],
                "expire_utc": e["expire_utc"],
                "centroid": e["centroid"],
                "is_con": e["is_con"],
                "is_ffe": e["is_ffe"],
                "miss_reason": e["miss_reason"],
                "covering_hours": [h[11:16] for h in e["covering_scans"][-6:]],
            })

    n_ev = len(all_ev_list)
    cap_act = by_best["ISSUE_HIGH"] + by_best["LIKELY_MOD"]
    cap_any = cap_act + by_best["MONITOR_LOW"]
    conus_ffw_pod = {
        "total_conus_ffw": n_ev,
        "captured_actionable": cap_act,
        "captured_any": cap_any,
        "missed_count": by_best["MISSED"],
        "pod_actionable_pct": round(100.0 * cap_act / n_ev, 1) if n_ev else None,
        "pod_any_pct": round(100.0 * cap_any / n_ev, 1) if n_ev else None,
        "captured_by_tier": by_best,
        "missed_events": missed_events,
    }

    summary: Dict[str, Any] = {
        "checked_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archived_scans": len(records),
        "completed_candidates": len(completed_cands),
        "pending_candidates": pending_count,
        "retry_windows": retry_windows,
        "tier_stats": tier_stats,
        "conus_ffw_pod": conus_ffw_pod,
        "results": completed_cands,
    }
    if completed_cands:
        n = len(completed_cands)
        summary["any_ffw_hit_rate_pct"] = round(100.0 * sum(x["hit_any"] for x in completed_cands) / n, 1)
        summary["con_ffw_hit_rate_pct"] = round(100.0 * sum(x["hit_con"] for x in completed_cands) / n, 1)
        summary["ffe_hit_rate_pct"] = round(100.0 * sum(x["hit_ffe"] for x in completed_cands) / n, 1)
        summary["brier_any_ffw"] = round(
            sum(((x["pred_any_pct"] / 100.0) - (1.0 if x["hit_any"] else 0.0)) ** 2 for x in completed_cands) / n,
            4,
        )
    else:
        summary["any_ffw_hit_rate_pct"] = None
        summary["con_ffw_hit_rate_pct"] = None
        summary["ffe_hit_rate_pct"] = None
        summary["brier_any_ffw"] = None

    VERIF_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        import passive_ml_flywheel as _pmf
        _drift = _pmf.sync_tle_ledger(records, summary, verbose=verbose)
        summary["drift_monitor"] = {
            "tle_7d": _drift.get("tle_7d"),
            "tle_30d": _drift.get("tle_30d"),
            "tle_all": _drift.get("tle_all"),
        }
    except Exception as _exc:
        if verbose:
            print(f"[Flywheel] TLE ledger hook warning: {_exc}")
    VERIF_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        print("=== Tier Calibration Summary ===")
        for k in ("ISSUE_HIGH", "LIKELY_MOD", "ACTIONABLE", "MONITOR_LOW", "ALL"):
            st = tier_stats[k]
            print(f"  {k:12s}: {st['hits']:2d}/{st['total']:2d} ({st['hit_rate_pct']}% hit | mean pred {st['mean_pred_pct']}%)")
        print("\n=== CONUS FF.W POD (0-6h Completed Windows) ===")
        print(
            f"  Unique CONUS FF.W: {n_ev} | Actionable POD (REC+LIK): {cap_act}/{n_ev} ({conus_ffw_pod['pod_actionable_pct']}%) | "
            f"Any-Tier POD: {cap_any}/{n_ev} ({conus_ffw_pod['pod_any_pct']}%) | Missed: {by_best['MISSED']}"
        )
        print(f"  Captured by highest tier: {by_best}")
        if missed_events:
            print("  Uncaptured / Missed CONUS FF.W Events:")
            for m in missed_events:
                print(
                    f"    - {m['label']:10s} issued {m['issue_utc']} ({m['centroid'][0]:5.2f}N, {m['centroid'][1]:6.2f}W) "
                    f"[{m['miss_reason']}]"
                )
        else:
            print("  Uncaptured / Missed CONUS FF.W Events: None (0)")

    return summary


if __name__ == "__main__":
    try:
        verify_all(verbose=True)
    except VerificationBudgetExhausted as exc:
        print(f"VERIFICATION_PENDING: {exc}", flush=True)
        raise SystemExit(75)
