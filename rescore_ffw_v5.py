"""
rescore_ffw_v5.py
Re-scores existing mpd_benchmark_*.geojson archives using IEM addsvs=yes FFW lifecycles:
  - Tracks full (WFO, VTEC_YR, ETN) timelines chronologically (NEW, EXT, CON/COR upgrades)
  - Uses UPDATED timestamp for EXT/CON/COR actions (fixes ISSUED timestamp trap)
  - Checks both EMERGENC (2016-2019 pre-IBW FFEs) and DAMAGTAG (IBW tiers)
  - Enforces minimum areal overlap % of each FFW polygon inside the MPD polygon
  - Preserves 100% of cached PARDIG-NRT rainfall, WN3 scores, and WPC_WEB gap backfills
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from shapely.geometry import shape

import mpd_benchmark as mb

BENCH_DIR = Path("benchmark_results")
CACHE_DIR = BENCH_DIR / ".cache"
TIER_NAME = {0: "NONE", 1: "BASE", 2: "CONSIDERABLE", 3: "EMERGENCY"}


def safe_overlap_pct(mpd_geom, ffw_geom) -> float:
    """Returns % of the FFW polygon area falling inside the MPD polygon."""
    try:
        f_area = ffw_geom.area
        if f_area <= 0:
            return 100.0 if mpd_geom.intersects(ffw_geom) else 0.0
        inter = mpd_geom.intersection(ffw_geom)
    except Exception:
        try:
            mg, fg = mpd_geom.buffer(0), ffw_geom.buffer(0)
            f_area = fg.area
            if f_area <= 0:
                return 0.0
            inter = mg.intersection(fg)
        except Exception:
            return 0.0
    return (100.0 * inter.area / f_area) if not inter.is_empty else 0.0


def passes_overlap(mpd_geom, ffw_geom, min_overlap_pct: float) -> bool:
    ovlp = safe_overlap_pct(mpd_geom, ffw_geom)
    return (ovlp > 0.0) if min_overlap_pct <= 0.0 else (ovlp >= min_overlap_pct)


def fetch_ffw_lifecycles_svs(start_dt: datetime, end_dt: datetime, cache_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Fetches IEM watchwarn.py with addsvs=yes and builds:
      1. events: per-(WFO, VTEC_YR, ETN) span for preexisting-active detection
      2. actions: chronological NEW, EXT, and CON/COR IBW-upgrade actions
    """
    ffw_start = start_dt - timedelta(hours=6)
    ffw_end = end_dt + timedelta(hours=6)

    raw_by_event: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    seen_rows = set()

    for seg_s, seg_e in mb.month_slices(ffw_start, ffw_end):
        print(f"   Loading IEM FFW SVS {seg_s.strftime('%Y-%m')}...", end="\r", flush=True)
        sts = seg_s.strftime("%Y-%m-%dT%H:%MZ")
        ets = seg_e.strftime("%Y-%m-%dT%H:%MZ")
        cname = f"ffw_svs_{seg_s.strftime('%Y%m%d%H%M')}_{seg_e.strftime('%Y%m%d%H%M')}.zip"
        params = {
            "accept": "shapefile",
            "sts": sts,
            "ets": ets,
            "limit1": "yes",
            "limitps": "yes",
            "addsvs": "yes",
            "phenomena": "FF",
            "significance": "W",
        }
        raw = mb._cached_iem_zip(cache_dir / cname, mb.IEM_WWA_URL, params)
        for geom, p in mb.read_zip_shapefile(raw):
            status = str(p.get("STATUS") or "NEW").strip().upper()
            wfo = str(p.get("WFO") or "").strip()
            etn = str(p.get("ETN") or p.get("EVENTID") or "").strip().zfill(4)
            init_iss = mb.parse_utc(p.get("INIT_ISS") or p.get("ISSUED"))
            ev_exp = mb.parse_utc(p.get("EXPIRED") or p.get("POLY_END"))
            if not init_iss:
                continue
            vtec_yr = str(p.get("VTEC_YR") or init_iss.year).strip()

            # Critical fix: EXT/CON/COR issuance timestamp lives in UPDATED (or POLY_BEG), NOT ISSUED
            if status == "NEW":
                stmt_dt = mb.parse_utc(p.get("ISSUED") or p.get("POLY_BEG") or p.get("UPDATED")) or init_iss
            else:
                stmt_dt = mb.parse_utc(p.get("UPDATED") or p.get("POLY_BEG") or p.get("ISSUED")) or init_iss
            poly_end = mb.parse_utc(p.get("POLY_END") or p.get("EXPIRED")) or ev_exp or (stmt_dt + timedelta(hours=3))

            dmg = str(p.get("DAMAGTAG") or p.get("DAMAGE_TAG") or "").upper()
            emg_raw = str(p.get("EMERGENC") or p.get("IS_EMERG") or "").strip().lower()
            is_emerg = (emg_raw in ("1", "true", "t", "yes", "y")) or ("CATASTROPHIC" in dmg)
            is_consid = (not is_emerg) and ("CONSIDERABLE" in dmg)
            tier = 3 if is_emerg else (2 if is_consid else 1)

            dedup_key = (wfo, vtec_yr, etn, status, stmt_dt.strftime("%Y%m%d%H%M"), tier)
            if dedup_key in seen_rows:
                continue
            seen_rows.add(dedup_key)

            raw_by_event[(wfo, vtec_yr, etn)].append({
                "ev_key": f"{wfo}-{vtec_yr}-{etn}",
                "wfo": wfo,
                "status": status,
                "stmt_dt": stmt_dt,
                "init_iss": init_iss,
                "poly_end": poly_end,
                "ev_exp": ev_exp or poly_end,
                "tier": tier,
                "bounds": geom.bounds,
                "geom": geom,
            })

    events: List[Dict[str, Any]] = []
    actions: List[Dict[str, Any]] = []

    for (wfo, vtec_yr, etn), stmts in raw_by_event.items():
        stmts.sort(key=lambda s: (s["stmt_dt"], 0 if s["status"] == "NEW" else 1, s["tier"]))
        ev_start = min(s["init_iss"] for s in stmts)
        ev_end = max(s["ev_exp"] for s in stmts)
        first_stmt = stmts[0]
        events.append({
            "ev_key": first_stmt["ev_key"],
            "wfo": wfo,
            "issued": ev_start,
            "expired": ev_end,
            "bounds": first_stmt["bounds"],
            "geom": first_stmt["geom"],
        })

        max_tier_seen = 0
        # Deduplicate identical (status, stmt_dt) keeping highest tier
        collapsed: Dict[Tuple[str, datetime], Dict[str, Any]] = {}
        for s in stmts:
            k = (s["status"], s["stmt_dt"])
            if k not in collapsed or s["tier"] > collapsed[k]["tier"]:
                collapsed[k] = s

        for s in sorted(collapsed.values(), key=lambda x: (x["stmt_dt"], 0 if x["status"] == "NEW" else 1)):
            st = s["status"]
            t = s["tier"]
            if st == "NEW":
                actions.append({**s, "action_type": "NEW"})
                max_tier_seen = max(max_tier_seen, t)
            elif st == "EXT":
                actions.append({**s, "action_type": "EXT", "upgraded": t > max_tier_seen})
                max_tier_seen = max(max_tier_seen, t)
            elif st in ("CON", "COR"):
                if t > max_tier_seen:
                    actions.append({**s, "action_type": "UPGRADE"})
                    max_tier_seen = t

    return events, actions


def score_mpd_v5(
    events: List[Dict[str, Any]],
    actions: List[Dict[str, Any]],
    mpd_geom,
    t0: datetime,
    t1: datetime,
    min_overlap_pct: float,
) -> Dict[str, Any]:
    m_minx, m_miny, m_maxx, m_maxy = mpd_geom.bounds
    t_pre3 = t0 - timedelta(hours=3)

    preexisting_hits = prior_3h_hits = active_hits = 0
    for ev in events:
        if ev["expired"] < t_pre3 or ev["issued"] > t1:
            continue
        fx0, fy0, fx1, fy1 = ev["bounds"]
        if fx1 < m_minx or fx0 > m_maxx or fy1 < m_miny or fy0 > m_maxy:
            continue
        if not passes_overlap(mpd_geom, ev["geom"], min_overlap_pct):
            continue
        if ev["issued"] < t0 and ev["expired"] > t0:
            preexisting_hits += 1
        if t_pre3 <= ev["issued"] < t0:
            prior_3h_hits += 1
        if ev["expired"] >= t0 and ev["issued"] <= t1:
            active_hits += 1

    new_cnt = ext_cnt = upg_cnt = 0
    new_leads: List[float] = []
    credit_leads: List[float] = []
    high_leads: List[float] = []
    wfos = set()
    # Track highest IBW tier per unique event credited inside the valid window
    event_peak_tier: Dict[str, int] = {}

    for act in actions:
        at = act["stmt_dt"]
        if at < t0 or at > t1:
            continue
        fx0, fy0, fx1, fy1 = act["bounds"]
        if fx1 < m_minx or fx0 > m_maxx or fy1 < m_miny or fy0 > m_maxy:
            continue
        if not passes_overlap(mpd_geom, act["geom"], min_overlap_pct):
            continue

        lead_min = (at - t0).total_seconds() / 60.0
        atype = act["action_type"]
        tier = act["tier"]
        ek = act["ev_key"]

        if atype == "NEW":
            new_cnt += 1
            new_leads.append(lead_min)
            credit_leads.append(lead_min)
            event_peak_tier[ek] = max(event_peak_tier.get(ek, 0), tier)
            if tier >= 2:
                high_leads.append(lead_min)
            if act["wfo"]:
                wfos.add(act["wfo"])
        elif atype == "EXT":
            ext_cnt += 1
            credit_leads.append(lead_min)
            event_peak_tier[ek] = max(event_peak_tier.get(ek, 0), tier)
            if tier >= 2:
                high_leads.append(lead_min)
            if act["wfo"]:
                wfos.add(act["wfo"])
        elif atype == "UPGRADE":
            upg_cnt += 1
            event_peak_tier[ek] = max(event_peak_tier.get(ek, 0), tier)
            if tier >= 2:
                high_leads.append(lead_min)
            if act["wfo"]:
                wfos.add(act["wfo"])

    base_ev = sum(1 for v in event_peak_tier.values() if v == 1)
    cons_ev = sum(1 for v in event_peak_tier.values() if v == 2)
    emg_ev = sum(1 for v in event_peak_tier.values() if v == 3)
    max_tier_num = max(event_peak_tier.values(), default=0)
    max_tier = TIER_NAME[max_tier_num]

    new_ext_total = new_cnt + ext_cnt
    credit_total = new_cnt + ext_cnt + upg_cnt
    first_new = round(min(new_leads), 1) if new_leads else None
    first_credit = round(min(credit_leads), 1) if credit_leads else None
    first_high = round(min(high_leads), 1) if high_leads else None

    if preexisting_hits > 0:
        lead_bucket = "PREEXISTING_CAPTURED_EXT" if (ext_cnt > 0 or upg_cnt > 0) else "PREEXISTING_ACTIVE"
    elif first_credit is None:
        lead_bucket = "NO_FFW"
    elif first_credit < 60.0:
        lead_bucket = "0_TO_60M"
    elif first_credit < 180.0:
        lead_bucket = "1_TO_3H"
    else:
        lead_bucket = "GE_3H"

    return {
        "ffw_issued_count": credit_total,
        "ffw_new_count": new_cnt,
        "ffw_ext_count": ext_cnt,
        "ffw_upgrade_count": upg_cnt,
        "ffw_unique_credited_events": len(event_peak_tier),
        "ffw_active_overlap": active_hits,
        "ffw_verified": 1 if len(event_peak_tier) >= 1 else 0,
        "ffw_verified_new_only": 1 if new_cnt >= 1 else 0,
        "ffw_verified_new_ext": 1 if new_ext_total >= 1 else 0,
        "ffw_verified_any_action": 1 if len(event_peak_tier) >= 1 else 0,
        "ffw_base_count": base_ev,
        "ffw_considerable_count": cons_ev,
        "ffw_emergency_count": emg_ev,
        "ffw_max_tier": max_tier,
        "ffw_preexisting_count": preexisting_hits,
        "ffw_prior_3h_count": prior_3h_hits,
        "first_new_ffw_lead_min": first_new,
        "first_credit_ffw_lead_min": first_credit,
        "first_high_ffw_lead_min": first_high,
        "lead_bucket": lead_bucket,
        "ffw_min_overlap_pct": min_overlap_pct,
        "ffw_wfos": ",".join(sorted(wfos)),
    }


def process_file(fp: Path, min_overlap_pct: float, compare_only: bool) -> None:
    data = json.loads(fp.read_text(encoding="utf-8"))
    feats = data.get("features", [])
    if not feats:
        return
    meta = data.get("metadata", {})
    tag = meta.get("tag", fp.stem.replace("mpd_benchmark_", ""))

    t_starts = [mb.parse_utc(f["properties"].get("issue_utc")) for f in feats]
    t_ends = [mb.parse_utc(f["properties"].get("expire_utc")) for f in feats]
    start_dt = min(t for t in t_starts if t is not None)
    end_dt = max(t for t in t_ends if t is not None)

    ov_lbl = ">0% area" if min_overlap_pct <= 0 else f">={min_overlap_pct:.0f}% area"
    print(f"\n=== Re-scoring [{tag}] ({len(feats)} MPDs | overlap={ov_lbl} | compare={compare_only}) ===")
    events, actions = fetch_ffw_lifecycles_svs(start_dt, end_dt, CACHE_DIR)
    n_new = sum(1 for a in actions if a["action_type"] == "NEW")
    n_ext = sum(1 for a in actions if a["action_type"] == "EXT")
    n_upg = sum(1 for a in actions if a["action_type"] == "UPGRADE")
    print(f"   Loaded {len(events)} unique FFW events | Actions: {n_new} NEW, {n_ext} EXT, {n_upg} CON/COR upgrades")

    old_hits = old_con = old_emg = 0
    new_hits = new_hits_newonly = new_con = new_emg = tot_ext_hits = tot_upg_hits = 0

    rows: List[Dict[str, Any]] = []
    geom_by_key: Dict[Tuple[int, str], Any] = {}

    for feat in feats:
        p = dict(feat["properties"])
        geom = shape(feat["geometry"])
        t0 = mb.parse_utc(p.get("issue_utc"))
        t1 = mb.parse_utc(p.get("expire_utc"))
        if not t0 or not t1:
            continue

        # Old metrics for delta reporting
        o_emg = int(float(p.get("ffw_emergency_count") or 0))
        o_con = int(float(p.get("ffw_considerable_count") or 0))
        o_ver = int(float(p.get("ffw_verified") or 0))
        old_hits += o_ver
        old_emg += 1 if o_emg > 0 else 0
        old_con += 1 if (o_emg == 0 and o_con > 0) else 0

        # Ensure month/season present for v2 files like helene_2024
        p.setdefault("month", t0.strftime("%Y-%m"))
        p.setdefault("season", "WARM" if 5 <= t0.month <= 9 else "COOL")

        v5 = score_mpd_v5(events, actions, geom, t0, t1, min_overlap_pct=min_overlap_pct)
        p.update(v5)

        new_hits += v5["ffw_verified"]
        new_hits_newonly += v5["ffw_verified_new_only"]
        new_emg += 1 if v5["ffw_max_tier"] == "EMERGENCY" else 0
        new_con += 1 if v5["ffw_max_tier"] == "CONSIDERABLE" else 0
        tot_ext_hits += v5["ffw_ext_count"]
        tot_upg_hits += v5["ffw_upgrade_count"]

        key = (int(p["year"]), str(p["mpd_num"]).zfill(4))
        geom_by_key[key] = geom
        rows.append(p)

    n = len(rows)
    print(f"   OLD (no addsvs, any touch): Hit={100*old_hits/n:5.1f}% ({old_hits}/{n}) | Con MPDs={old_con} | FFE MPDs={old_emg}")
    print(f"   v5  (NEW only, {ov_lbl}): Hit={100*new_hits_newonly/n:5.1f}% ({new_hits_newonly}/{n})")
    print(f"   v5  (NEW+EXT+UPG, {ov_lbl}): Hit={100*new_hits/n:5.1f}% ({new_hits}/{n}) | Con MPDs={new_con} | FFE MPDs={new_emg} | EXT credits={tot_ext_hits}, FFS upgrades={tot_upg_hits}")

    if compare_only:
        if len(rows) <= 40:
            for r in rows:
                if r["ffw_ext_count"] > 0 or r["ffw_upgrade_count"] > 0:
                    print(
                        f"      MPD {r['mpd_num']} | NEW={r['ffw_new_count']:2d} EXT={r['ffw_ext_count']:2d} UPG={r['ffw_upgrade_count']:1d} | "
                        f"Tier={r['ffw_max_tier']:12s} | Bucket={r['lead_bucket']}"
                    )
        return

    meta["ffw_schema"] = "v5_addsvs_lifecycle"
    meta["ffw_min_overlap_pct"] = min_overlap_pct
    rows.sort(key=lambda r: (str(r.get("issue_utc") or ""), str(r.get("mpd_num") or "")))
    csv_p, gj_p, _ = mb.save_outputs(BENCH_DIR, tag, rows, geom_by_key, meta)
    print(f"   Saved updated v5 CSV & GeoJSON: {csv_p.name}")


def main():
    parser = argparse.ArgumentParser(description="v5 FFW Lifecycle Re-Scorer (addsvs=yes + overlap %)")
    parser.add_argument("--files", nargs="+", default=["benchmark_results/mpd_benchmark_full_*.geojson"], help="GeoJSON file(s) or glob pattern")
    parser.add_argument("--min-overlap-pct", type=float, default=0.0, help="Min %% of FFW area inside MPD (default 0.0 = any >0%% areal overlap)")
    parser.add_argument("--compare", action="store_true", help="Dry-run comparison without overwriting files")
    args = parser.parse_args()

    paths: List[Path] = []
    for pat in args.files:
        paths.extend(Path(p) for p in sorted(glob.glob(pat)))
    if not paths:
        raise SystemExit("No matching benchmark GeoJSON files found.")

    for fp in paths:
        process_file(fp, min_overlap_pct=args.min_overlap_pct, compare_only=args.compare)


if __name__ == "__main__":
    main()

