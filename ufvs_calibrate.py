"""
ufvs_calibrate.py (v5)
11-Year (2016-2026) All-Season WPC MPD Calibration & Verification Analysis (v5 FFW Lifecycle).
Separates:
  - 2016-2026 (11 yrs): Binary FFW verification (NEW vs NEW+EXT vs NEW+EXT+UPG),
    Event Roles, Proactive Lead Times, and 0.1-deg PARDIG Any-FFW thresholds
  - 2021-2026 (6 yrs, clean nationwide IBW era): Severity-tier rainfall ladder
    (NONE / BASE / CONSID / FFE) and Con+FFE optimal CSI thresholds
Exports updated v5 GeoJSONs for metwatch_web.py Case-Study Replay:
  - mpd_benchmark_high_impact_2021_2026.geojson (Con + FFE, 2021-2026)
  - mpd_benchmark_ffe_2016_2026.geojson (All FFE MPDs, 2016-2026)
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

BENCH_DIR = Path("benchmark_results")
DOMAINS = [
    "West Coast", "Southwest", "Interior Mountain West",
    "Northern Plains", "Southern Plains", "Southeast", "Northeast",
]


def _fval(v: Any) -> Optional[float]:
    if v in (None, "", "None", "nan", "NaN"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _ival(v: Any) -> int:
    f = _fval(v)
    return int(round(f)) if f is not None else 0


def load_full_years() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fp in sorted(BENCH_DIR.glob("mpd_benchmark_full_*.csv")):
        with fp.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def best_csi_threshold(vals: List[float], targets: List[int], grid: np.ndarray) -> Dict[str, Any]:
    best = {"thresh": None, "csi": -1.0, "pod": 0.0, "far": 1.0}
    v = np.array(vals, dtype=float)
    y = np.array(targets, dtype=int)
    for t in grid:
        pred = v >= t
        hits = int(np.sum(pred & (y == 1)))
        fa = int(np.sum(pred & (y == 0)))
        miss = int(np.sum((~pred) & (y == 1)))
        denom = hits + fa + miss
        csi = hits / denom if denom > 0 else 0.0
        pod = hits / (hits + miss) if (hits + miss) > 0 else 0.0
        far = fa / (hits + fa) if (hits + fa) > 0 else 0.0
        if csi > best["csi"]:
            best = {"thresh": round(float(t), 2), "csi": round(csi, 3), "pod": round(pod, 3), "far": round(far, 3)}
    return best


def export_replay_geojsons() -> None:
    hi_ibw = []
    all_ffe = []
    for fp in sorted(BENCH_DIR.glob("mpd_benchmark_full_*.geojson")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        for feat in data.get("features", []):
            p = feat.get("properties", {})
            yr = _ival(p.get("year"))
            tier = p.get("ffw_max_tier", "NONE")
            if tier == "EMERGENCY":
                all_ffe.append(feat)
            if yr >= 2021 and tier in ("EMERGENCY", "CONSIDERABLE"):
                hi_ibw.append(feat)

    if hi_ibw:
        out_hi = BENCH_DIR / "mpd_benchmark_high_impact_2021_2026.geojson"
        out_hi.write_text(
            json.dumps({
                "type": "FeatureCollection",
                "metadata": {"tag": "high_impact_2021_2026 (v5 Con+FFE)", "mpd_count": len(hi_ibw)},
                "features": hi_ibw,
            }),
            encoding="utf-8",
        )
        print(f"Exported 2021-2026 v5 High-Impact Replay GeoJSON ({len(hi_ibw)} Con+FFE MPDs): {out_hi}")

    if all_ffe:
        out_ffe = BENCH_DIR / "mpd_benchmark_ffe_2016_2026.geojson"
        out_ffe.write_text(
            json.dumps({
                "type": "FeatureCollection",
                "metadata": {"tag": "ffe_2016_2026 (v5 All FFEs)", "mpd_count": len(all_ffe)},
                "features": all_ffe,
            }),
            encoding="utf-8",
        )
        print(f"Exported 11-Year v5 FFE Replay GeoJSON ({len(all_ffe)} FFE MPDs): {out_ffe}")


def main() -> None:
    rows = load_full_years()
    if not rows:
        print("No full-year CSVs (mpd_benchmark_full_*.csv) found.")
        return

    years = sorted({_ival(r["year"]) for r in rows})
    n_all = len(rows)
    ibw_rows = [r for r in rows if _ival(r["year"]) >= 2021]

    hit_new = sum(_ival(r.get("ffw_verified_new_only", r.get("ffw_verified"))) for r in rows)
    hit_ne = sum(_ival(r.get("ffw_verified_new_ext", r.get("ffw_verified"))) for r in rows)
    hit_all = sum(_ival(r.get("ffw_verified")) for r in rows)
    tot_ext = sum(_ival(r.get("ffw_ext_count")) for r in rows)
    tot_upg = sum(_ival(r.get("ffw_upgrade_count")) for r in rows)
    tot_ffe_11y = sum(1 for r in rows if r.get("ffw_max_tier") == "EMERGENCY")

    print(f"=== WPC MPD v5 Calibration Baseline ({years[0]}-{years[-1]} | N={n_all} MPDs) ===")
    print(f"  v5 Hit Rate (NEW only)        : {100.0 * hit_new / n_all:5.1f}% ({hit_new}/{n_all})")
    print(f"  v5 Hit Rate (NEW + EXT)       : {100.0 * hit_ne / n_all:5.1f}% ({hit_ne}/{n_all}) [+{100.0 * (hit_ne - hit_new) / n_all:.2f}%]")
    print(f"  v5 Hit Rate (NEW + EXT + UPG) : {100.0 * hit_all / n_all:5.1f}% ({hit_all}/{n_all}) [EXT={tot_ext}, FFS_UPG={tot_upg}, 11y FFE MPDs={tot_ffe_11y}]")

    roles = defaultdict(int)
    for r in rows:
        roles[r.get("mpd_event_role") or "UNKNOWN"] += 1
    print(
        f"  Event Roles (11y)             : "
        f"PROACTIVE_INITIAL={roles['PROACTIVE_INITIAL']} ({100*roles['PROACTIVE_INITIAL']/n_all:.1f}%) | "
        f"REACTIVE_LATE={roles['REACTIVE_LATE']} ({100*roles['REACTIVE_LATE']/n_all:.1f}%) | "
        f"ONGOING_FOLLOWUP={roles['ONGOING_FOLLOWUP']} ({100*roles['ONGOING_FOLLOWUP']/n_all:.1f}%)"
    )

    print(f"\n--- 1. {years[0]}-{years[-1]} UFVS Domain x Season Breakdown (v5 NEW+EXT+UPG) ---")
    print(f"{'UFVS Domain':23s} | {'Seas':4s} | {'N':>4s} | {'NEW%':>5s} | {'v5Hit%':>6s} | {'FFE':>3s} | {'Med3h':>6s} | {'P90 3h':>6s}")
    print("-" * 76)
    by_dom_seas = defaultdict(list)
    for r in rows:
        by_dom_seas[(r["ufvs_domain"], r["season"])].append(r)

    for dom in DOMAINS:
        for seas in ("WARM", "COOL"):
            grp = by_dom_seas.get((dom, seas), [])
            if not grp:
                continue
            p3 = [v for v in (_fval(r.get("pardig_peak_3hr_in")) for r in grp) if v is not None]
            hn = 100.0 * sum(_ival(r.get("ffw_verified_new_only", r.get("ffw_verified"))) for r in grp) / len(grp)
            hv = 100.0 * sum(_ival(r.get("ffw_verified")) for r in grp) / len(grp)
            ffe = sum(1 for r in grp if r.get("ffw_max_tier") == "EMERGENCY")
            med3 = f'{np.median(p3):.2f}"' if p3 else "--"
            p90_3 = f'{np.percentile(p3, 90):.2f}"' if p3 else "--"
            print(f"{dom:23s} | {seas:4s} | {len(grp):4d} | {hn:4.1f}% | {hv:5.1f}% | {ffe:3d} | {med3:>6s} | {p90_3:>6s}")

    print(f"\n--- 2. {years[0]}-{years[-1]} Event Roles & Clean Proactive Lead Time (v5) ---")
    print(f"{'UFVS Domain':23s} | {'Init':>5s} | {'Late':>5s} | {'Fup':>5s} | {'Late/Ini%':>9s} | {'InitHit%':>8s} | {'MedLead':>7s} | {'>=3h%':>5s}")
    print("-" * 86)
    for dom in DOMAINS:
        drows = [r for r in rows if r["ufvs_domain"] == dom]
        init_r = [r for r in drows if r.get("mpd_event_role") == "PROACTIVE_INITIAL"]
        late_r = [r for r in drows if r.get("mpd_event_role") == "REACTIVE_LATE"]
        fup_r = [r for r in drows if r.get("mpd_event_role") == "ONGOING_FOLLOWUP"]
        leads = [
            v for v in (_fval(r.get("first_credit_ffw_lead_min") or r.get("first_new_ffw_lead_min")) for r in init_r)
            if v is not None
        ]
        starts = len(init_r) + len(late_r)
        late_share = 100.0 * len(late_r) / starts if starts else 0.0
        init_hit = 100.0 * len(leads) / len(init_r) if init_r else 0.0
        med_l = f"{np.median(leads):.0f}m" if leads else "--"
        ge3 = f"{100.0 * np.mean([v >= 180.0 for v in leads]):.1f}%" if leads else "--"
        print(f"{dom:23s} | {len(init_r):5d} | {len(late_r):5d} | {len(fup_r):5d} | {late_share:8.1f}% | {init_hit:7.1f}% | {med_l:>7s} | {ge3:>5s}")

    print(f"\n--- 3. Clean IBW Era (2021-{years[-1]} | N={len(ibw_rows)}) Median 3-Hr 0.1-Deg Rainfall by v5 FFW Tier ---")
    print(f"{'UFVS Domain':23s} | {'NONE':>13s} | {'BASE':>13s} | {'CONSID':>13s} | {'FFE':>13s}")
    print("-" * 87)
    tier_medians: Dict[str, Dict[str, Any]] = {}
    for dom in DOMAINS:
        drows = [r for r in ibw_rows if r["ufvs_domain"] == dom]
        cells = []
        tier_medians[dom] = {}
        for tier in ("NONE", "BASE", "CONSIDERABLE", "EMERGENCY"):
            vals = [v for v in (_fval(r.get("pardig_peak_3hr_in")) for r in drows if r.get("ffw_max_tier") == tier) if v is not None]
            if vals:
                med = round(float(np.median(vals)), 2)
                tier_medians[dom][tier] = {"median_3hr_in": med, "n": len(vals)}
                cells.append(f'{med:.2f}" ({len(vals)})')
            else:
                tier_medians[dom][tier] = None
                cells.append("--")
        print(f"{dom:23s} | {cells[0]:>13s} | {cells[1]:>13s} | {cells[2]:>13s} | {cells[3]:>13s}")

    print(f"\n--- 4. Optimal 0.1-Deg PARDIG Thresholds (Max CSI) by UFVS Domain ---")
    print(f"{'UFVS Domain':23s} | {'11y 3h Any-FFW (CSI/POD/FAR)':>28s} | {'IBW 3h Con+FFE (CSI/POD/FAR)':>28s}")
    print("-" * 86)
    grid3 = np.arange(0.50, 4.00, 0.25)
    grid1 = np.arange(0.25, 2.50, 0.25)
    cal_report: Dict[str, Any] = {"years_all": [years[0], years[-1]], "years_ibw": [2021, years[-1]], "domains": {}}

    for dom in DOMAINS:
        d_all = [r for r in rows if r["ufvs_domain"] == dom and _fval(r.get("pardig_peak_3hr_in")) is not None]
        d_ibw = [r for r in ibw_rows if r["ufvs_domain"] == dom and _fval(r.get("pardig_peak_3hr_in")) is not None]
        if len(d_all) < 10:
            continue

        p3_all = [float(r["pardig_peak_3hr_in"]) for r in d_all]
        p1_all = [float(r["pardig_peak_1hr_in"]) for r in d_all]
        y_any = [_ival(r.get("ffw_verified")) for r in d_all]
        b_any = best_csi_threshold(p3_all, y_any, grid3)
        b1_any = best_csi_threshold(p1_all, y_any, grid1)

        if len(d_ibw) >= 10:
            p3_ibw = [float(r["pardig_peak_3hr_in"]) for r in d_ibw]
            y_hi = [1 if r.get("ffw_max_tier") in ("CONSIDERABLE", "EMERGENCY") else 0 for r in d_ibw]
            b_hi = best_csi_threshold(p3_ibw, y_hi, grid3)
            s_hi = f"{b_hi['thresh']:.2f}\" ({b_hi['csi']:.2f}/{b_hi['pod']:.2f}/{b_hi['far']:.2f})"
        else:
            b_hi = None
            s_hi = "--"

        cal_report["domains"][dom] = {
            "n_11y": len(d_all),
            "n_ibw": len(d_ibw),
            "tier_medians_ibw": tier_medians.get(dom, {}),
            "opt_3hr_any_ffw_11y": b_any,
            "opt_1hr_any_ffw_11y": b1_any,
            "opt_3hr_con_ffe_ibw": b_hi,
        }
        s_any = f"{b_any['thresh']:.2f}\" ({b_any['csi']:.2f}/{b_any['pod']:.2f}/{b_any['far']:.2f})"
        print(f"{dom:23s} | {s_any:>28s} | {s_hi:>28s}")

    out_json = BENCH_DIR / f"ufvs_calibration_v5_{years[0]}_{years[-1]}.json"
    out_json.write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    print(f"\nSaved v5 calibration report: {out_json}")
    export_replay_geojsons()


if __name__ == "__main__":
    main()
