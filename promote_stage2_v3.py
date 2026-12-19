"""
promote_stage2_v3.py — Gate-Verified Stage 2 v3 Promotion & One-Command Rollback Utility

Modes:
  python promote_stage2_v3.py --status
  python promote_stage2_v3.py --promote          # requires PROMOTE_READY in gate report (or --force)
  python promote_stage2_v3.py --rollback         # restores latest SHA-256 verified backup atomically
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
BACKUP_ROOT = MODEL_DIR / "backups"
GATE_REPORT = ROOT / "benchmark_results" / "stage2_v21_vs_v3_gate_report.json"
TIERS = ("any_ffw", "con_ffe", "ffe")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prod_paths() -> Dict[str, Path]:
    return {t: MODEL_DIR / f"stage2_prod_{t}.joblib" for t in TIERS}


def _cand_paths() -> Dict[str, Path]:
    return {t: MODEL_DIR / f"stage2_v3_flash_hrrr_{t}.joblib" for t in TIERS}


def _inspect_suite(paths: Dict[str, Path]) -> str:
    if not all(p.exists() for p in paths.values()):
        return "MISSING"
    b_any = joblib.load(paths["any_ffw"])
    hcols = b_any.get("hydro_cols") or []
    ver = "v3.0 (FLASH+HRRR+NLCD)" if any(str(c).startswith(("urban_0p1_", "nlcd_", "flash_", "hrrr_")) for c in hcols) else "v2.1 (ETOPO5+CPC)"
    thrs = {t: round(100.0 * float(joblib.load(paths[t]).get("prob_thresh", 0.35)), 1) for t in TIERS}
    return f"{ver} | hydro_cols={len(hcols)} | thresh_pct={thrs}"


def _verify_live_scoring(expected_v3: bool) -> None:
    import metwatch_web as mw
    mw.reload_stage2_prod_bundles()
    poly = box(-97.2, 32.5, -96.5, 33.1)
    ufvs = mw.get_ufvs_calibration_context(poly)
    hctx = {
        "poly_area_km2": 4200.0, "poly_perim_km": 260.0, "poly_compactness": 0.78,
        "poly_bbox_aspect": 1.15, "poly_n_vertices": 5,
        "elev_mean_m": 180.0, "elev_max_m": 240.0, "elev_min_m": 130.0,
        "elev_relief_m": 110.0, "elev_std_m": 25.0,
        "ant_1d_mean_in": 0.6, "ant_1d_max_in": 1.2, "ant_3d_mean_in": 1.5, "ant_3d_max_in": 2.8,
        "ant_7d_mean_in": 2.4, "ant_7d_max_in": 4.1, "ant_14d_mean_in": 3.5, "ant_14d_max_in": 5.5,
        "ant_30d_mean_in": 5.0, "ant_30d_max_in": 8.0, "ant_api_in": 1.8,
        "cpc_as_of": "2026-07-15", "etopo5_ok": True,
        "flash_crest_max": np.nan, "hrrr_pwat_mm_max": np.nan,
    }
    qpf_ov = {"peak_1hr_in": 1.6, "peak_3hr_in": 2.8, "total_max_in": 3.6, "total_mean_in": 1.4, "frac_ge_1in_pct": 55.0, "duration_hr": 6.0}
    res = mw.score_stage2_prod_ml(poly, ufvs, qpf_override=qpf_ov, hydro_ctx=hctx, compute_shap=True, valid_utc="2026-07-15T23:00:00Z")
    assert res.get("status") == "READY", f"Unexpected status: {res}"
    pa, pc, pf = res["any_ffw"]["prob"], res["con_ffe"]["prob"], res["ffe"]["prob"]
    assert pa >= pc - 1e-6 and pc >= pf - 1e-6, f"Tier coherence failed: {pa}, {pc}, {pf}"
    if expected_v3:
        assert "v3.0" in res.get("model_suite", ""), f"Expected v3.0 suite label, got {res.get('model_suite')}"
    else:
        assert "v2.1" in res.get("model_suite", ""), f"Expected v2.1 suite label, got {res.get('model_suite')}"


def cmd_status() -> None:
    print("=== Stage 2 Production & Candidate Model Status ===")
    print(f"  Active Prod (models/stage2_prod_*.joblib)          : {_inspect_suite(_prod_paths())}")
    print(f"  v3 Candidate (models/stage2_v3_flash_hrrr_*.joblib): {_inspect_suite(_cand_paths())}")
    if GATE_REPORT.exists():
        rep = json.loads(GATE_REPORT.read_text(encoding="utf-8"))
        print(f"  Official Gate Report ({GATE_REPORT.name}) : verdict={rep.get('verdict')} | stage={rep.get('cand_stage')} | N={rep.get('n_rows')}")
    else:
        print(f"  Official Gate Report ({GATE_REPORT.name}) : NOT_YET_RUN (waiting for full 2020-2026 backfill)")
    bdirs = sorted(BACKUP_ROOT.glob("stage2_prod_backup_*")) if BACKUP_ROOT.exists() else []
    print(f"  Saved Backups in models/backups/                   : {len(bdirs)} ({bdirs[-1].name if bdirs else 'none'})")


def cmd_promote(force: bool) -> None:
    cands = _cand_paths()
    prods = _prod_paths()
    if not all(p.exists() for p in cands.values()):
        raise SystemExit("Candidate bundles models/stage2_v3_flash_hrrr_*.joblib not found. Run train_stage2_flash_hrrr.py --save-candidates first.")

    if not force:
        if not GATE_REPORT.exists():
            raise SystemExit(f"Missing {GATE_REPORT}. Run benchmark_v21_vs_v3_gate.py first (or pass --force).")
        rep = json.loads(GATE_REPORT.read_text(encoding="utf-8"))
        if rep.get("verdict") != "PROMOTE_READY":
            raise SystemExit(f"Gate verdict is '{rep.get('verdict')}' (requires PROMOTE_READY, or pass --force).")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    bdir = BACKUP_ROOT / f"stage2_prod_backup_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)
    manifest = {"created_utc": ts, "files": {}}
    for t, p in prods.items():
        if p.exists():
            dst = bdir / p.name
            shutil.copy2(p, dst)
            manifest["files"][p.name] = {"sha256": _sha256(dst), "bytes": dst.stat().st_size}
    (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[BACKUP] Saved SHA-256 verified production backup -> {bdir}")

    for t in TIERS:
        tmp = prods[t].with_suffix(".joblib.tmp")
        shutil.copy2(cands[t], tmp)
        tmp.replace(prods[t])
    _verify_live_scoring(expected_v3=True)
    print("[PROMOTED] Atomic swap to Stage 2 v3.0 complete & live scoring/TreeSHAP/NaN-outage verified!")


def cmd_rollback(backup_dir: str) -> None:
    bdir = Path(backup_dir) if backup_dir else (sorted(BACKUP_ROOT.glob("stage2_prod_backup_*"))[-1] if BACKUP_ROOT.exists() and list(BACKUP_ROOT.glob("stage2_prod_backup_*")) else None)
    if bdir is None or not bdir.exists():
        raise SystemExit("No backup directory found in models/backups/.")

    man_p = bdir / "manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for fn, meta in (man.get("files") or {}).items():
            bp = bdir / fn
            assert bp.exists() and _sha256(bp) == meta["sha256"], f"SHA-256 mismatch on backup {bp}"

    prods = _prod_paths()
    for t in TIERS:
        src = bdir / prods[t].name
        assert src.exists(), f"Missing {src} in backup"
        tmp = prods[t].with_suffix(".joblib.tmp")
        shutil.copy2(src, tmp)
        tmp.replace(prods[t])
    _verify_live_scoring(expected_v3=False)
    print(f"[ROLLED BACK] Restored Stage 2 v2.1 from {bdir.name} & verified live scoring!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate-Verified Stage 2 v3 Promotion & One-Command Rollback")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true", help="Inspect active prod, v3 candidate, gate verdict, and backups")
    g.add_argument("--promote", action="store_true", help="Backup prod v2.1 and atomically promote v3 candidate")
    g.add_argument("--rollback", action="store_true", help="Atomically restore prod v2.1 from backup")
    ap.add_argument("--backup-dir", default="", help="Specific backup folder for --rollback (default: latest)")
    ap.add_argument("--force", action="store_true", help="Bypass PROMOTE_READY gate check during --promote")
    args = ap.parse_args()

    if args.promote:
        cmd_promote(args.force)
    elif args.rollback:
        cmd_rollback(args.backup_dir)
    else:
        cmd_status()


if __name__ == "__main__":
    main()
