"""
backfill_stage2_flash_hrrr.py ? Resumable, Strictly Causal 2020-2026 Historical Backfill

Extracts MRMS FLASH (4 products, 1-km block-max/mean) + HRRR f00 mesoscale environment
(PWAT, NARR PWAT anomalies, MUCAPE, MUCIN, WCD, terrain-aware MFC/LLJ/steering/Corfidi,
700-hPa omega, and grid-co-located PWAT-anom x MUCAPE x forcing) for every historical
WPC MPD polygon in 2020-2026 (N=8,583), using the EXACT functions from met_hydro_features.py
to guarantee 100% train/serve parity.

Causality rules (zero look-ahead leakage):
  - HRRR f00 analysis : (issue_utc - 45 min) floored to the hour (matches live publication lag)
  - MRMS FLASH grids  : (issue_utc - 10 min) floored to 10-min mark (matches live MRMS lag)

Safe to Ctrl+C and resume anytime: writes checkpoints incrementally and skips completed keys.
Processes newest-to-oldest (2026 -> 2020) so 2025-2026 OOF benchmark years finish first.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from shapely.geometry import shape

import met_hydro_features as mhf

BENCH_DIR = Path("benchmark_results")
DEFAULT_OUT = BENCH_DIR / "stage2_flash_hrrr_2020_2026.csv"


def _parse_iso_utc(s: str) -> Optional[datetime]:
    if not s:
        return None
    s = str(s).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _causal_hrrr_dt(issue_dt: datetime) -> datetime:
    t = issue_dt - timedelta(minutes=45)
    return t.replace(minute=0, second=0, microsecond=0)


def _causal_flash_dt(issue_dt: datetime) -> datetime:
    t = issue_dt - timedelta(minutes=10)
    return t.replace(minute=(t.minute // 10) * 10, second=0, microsecond=0)


def load_mpd_polygons(years: List[int]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    # Newest year first so 2025-2026 OOF benchmark completes earliest
    for yr in sorted(years, reverse=True):
        gj_path = BENCH_DIR / f"mpd_benchmark_full_{yr}.geojson"
        if not gj_path.exists():
            print(f"[WARN] Missing {gj_path}, skipping year {yr}")
            continue
        gj = json.loads(gj_path.read_text(encoding="utf-8"))
        for ft in gj.get("features") or []:
            props = ft.get("properties") or {}
            geom = ft.get("geometry")
            if not geom:
                continue
            issue_dt = _parse_iso_utc(props.get("issue_utc", ""))
            if issue_dt is None:
                continue
            try:
                poly = shape(geom)
                if poly.is_empty:
                    continue
                if not poly.is_valid:
                    poly = poly.buffer(0)
            except Exception:
                continue
            mpd_num = int(str(props.get("mpd_num", "0")).strip())
            records.append({
                "year": int(props.get("year", yr)),
                "mpd_num": mpd_num,
                "issue_utc": props.get("issue_utc", ""),
                "issue_dt": issue_dt,
                "ufvs_domain": str(props.get("ufvs_domain", "")),
                "hrrr_dt": _causal_hrrr_dt(issue_dt),
                "flash_dt": _causal_flash_dt(issue_dt),
                "poly": poly,
            })
    return records


def load_done_keys(out_csv: Path) -> Set[Tuple[int, int]]:
    if not out_csv.exists() or out_csv.stat().st_size == 0:
        return set()
    try:
        df = _read_csv_with_spill(out_csv, usecols=["year", "mpd_num"])
        return set(zip(df["year"].astype(int), df["mpd_num"].astype(int)))
    except Exception:
        return set()


def _process_hour_bucket(
    hrrr_dt: datetime,
    bucket: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Fetches the causal HRRR f00 grid ONCE for all MPDs sharing hrrr_dt, and fetches each
    distinct 10-min MRMS FLASH timestamp in the bucket ONCE.
    """
    # Fetch HRRR f00 once for this hour
    hrrr_res = mhf.fetch_hrrr_f00_env_0p1(hrrr_dt)

    # Deduplicate FLASH timestamps inside this hour bucket
    flash_cache: Dict[datetime, Dict[str, Any]] = {}
    for rec in bucket:
        fdt = rec["flash_dt"]
        if fdt not in flash_cache:
            flash_cache[fdt] = mhf.fetch_mrms_flash_0p1(fdt)

    out_rows: List[Dict[str, Any]] = []
    for rec in bucket:
        fl_res = flash_cache[rec["flash_dt"]]
        feats = mhf.extract_polygon_flash_hrrr_features(rec["poly"], fl_res, hrrr_res)
        row: Dict[str, Any] = {
            "year": rec["year"],
            "mpd_num": rec["mpd_num"],
            "issue_utc": rec["issue_utc"],
            "hrrr_cycle_utc": hrrr_res.get("cycle_utc") or "",
            "hrrr_ok": int(bool(hrrr_res.get("ok"))),
            "flash_ok": int(bool(fl_res.get("ok"))),
            "flash_n_prods": len(fl_res.get("grids_max") or {}),
        }
        row.update(feats)
        out_rows.append(row)
    return out_rows



_PRIMARY_CSV_LOCKED = False
_SPILL_FLUSH_COUNT = 0


def _list_spill_files(out_csv: Path):
    return sorted(out_csv.parent.glob(f"{out_csv.name}.*spill"), key=lambda p: p.stat().st_mtime)


def _flush_spill_if_unlocked(out_csv: Path) -> bool:
    """Merges any sidecar .spill files back into out_csv once Windows releases a write lock."""
    global _PRIMARY_CSV_LOCKED
    spills = [p for p in _list_spill_files(out_csv) if p.exists() and p.stat().st_size > 0]
    if not spills:
        return True
    try:
        with open(out_csv, "ab") as f_chk:
            if out_csv.stat().st_size > 0:
                with open(out_csv, "rb") as f_rd:
                    f_rd.seek(-1, 2)
                    if f_rd.read(1) != b"\n":
                        f_chk.write(b"\n")
        frames = [pd.read_csv(sp) for sp in spills]
        df_sp = pd.concat(frames, ignore_index=True)
        if len(df_sp) > 0:
            hdr_now = (not out_csv.exists()) or (out_csv.stat().st_size == 0)
            df_sp.to_csv(out_csv, mode="a", header=hdr_now, index=False)
            print(f"  [SPILL-MERGED] Merged {len(df_sp)} buffered rows into {out_csv.name}", flush=True)
        for sp in spills:
            try:
                sp.unlink(missing_ok=True)
            except PermissionError:
                pass
        _PRIMARY_CSV_LOCKED = False
        return True
    except PermissionError:
        return False


def _read_csv_with_spill(out_csv: Path, **kwargs) -> pd.DataFrame:
    """Reads out_csv + any .spill sidecars in read-only mode so resume works even while write-locked."""
    _flush_spill_if_unlocked(out_csv)
    frames = []
    if out_csv.exists() and out_csv.stat().st_size > 0:
        frames.append(pd.read_csv(out_csv, **kwargs))
    for sp in _list_spill_files(out_csv):
        if sp.exists() and sp.stat().st_size > 0:
            frames.append(pd.read_csv(sp, **kwargs))
    if not frames:
        return pd.DataFrame()
    df_all = pd.concat(frames, ignore_index=True)
    if "year" in df_all.columns and "mpd_num" in df_all.columns:
        df_all = df_all.drop_duplicates(subset=["year", "mpd_num"], keep="last").reset_index(drop=True)
    return df_all


def _safe_append_df_csv(df_new: pd.DataFrame, out_csv: Path) -> None:
    """Appends to out_csv with quick backoff; streams to .spill with zero stall if out_csv stays locked."""
    global _PRIMARY_CSV_LOCKED, _SPILL_FLUSH_COUNT
    import time as _t

    if not _PRIMARY_CSV_LOCKED or (_SPILL_FLUSH_COUNT % 10 == 0):
        max_try = 1 if _PRIMARY_CSV_LOCKED else 5
        for att in range(1, max_try + 1):
            try:
                if not _flush_spill_if_unlocked(out_csv):
                    raise PermissionError("Primary CSV still locked during spill flush")
                hdr_now = (not out_csv.exists()) or (out_csv.stat().st_size == 0)
                df_new.to_csv(out_csv, mode="a", header=hdr_now, index=False)
                _PRIMARY_CSV_LOCKED = False
                return
            except PermissionError:
                if att < max_try:
                    _t.sleep(0.25 * (1.6 ** (att - 1)))

    if not _PRIMARY_CSV_LOCKED:
        _PRIMARY_CSV_LOCKED = True
        print(
            f"\n  [SPILL-MODE] {out_csv.name} is write-locked by another process; "
            f"streaming batches to {out_csv.name}.spill without delay (auto-merges when unlocked).",
            flush=True,
        )

    _SPILL_FLUSH_COUNT += 1
    spill_csv = out_csv.with_suffix(out_csv.suffix + ".spill")
    for att in range(1, 8):
        try:
            hdr_sp = (not spill_csv.exists()) or (spill_csv.stat().st_size == 0)
            df_new.to_csv(spill_csv, mode="a", header=hdr_sp, index=False)
            return
        except PermissionError:
            _t.sleep(0.2 * (1.5 ** (att - 1)))

    # Brand-new file fallback (guaranteed zero existing handles on Windows)
    shard_csv = out_csv.parent / f"{out_csv.name}.{int(_t.time() * 1000)}.spill"
    df_new.to_csv(shard_csv, mode="w", header=True, index=False)


def append_rows_csv(out_csv: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = (not out_csv.exists()) or (out_csv.stat().st_size == 0)
    _safe_append_df_csv(df_new, out_csv)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable 2020-2026 MRMS FLASH + HRRR f00 historical MPD backfill")
    ap.add_argument("--years", default="2020-2026", help="Year range (e.g. 2020-2026) or comma list (e.g. 2025,2026)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent hour buckets (keep 2-3 to be polite to IEM MTArchive)")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on MPDs for dry-run testing (0 = full run)")
    ap.add_argument("--stratified-sample", action="store_true", help="When --limit > 0, pick across multiple domains including Southwest/West")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output CSV path")
    args = ap.parse_args()

    if "-" in args.years and "," not in args.years:
        y0, y1 = [int(x) for x in args.years.split("-", 1)]
        years = list(range(y0, y1 + 1))
    else:
        years = [int(x.strip()) for x in args.years.split(",") if x.strip()]

    out_csv = Path(args.out)
    # Warm PWAT climo & HRRR LUT once on main thread before spawning workers
    assert mhf.load_pwat_daily_climo_0p1() is not None, "Missing narr_pwat_daily_climo_0p1.npz; run build_pwat_climo.py first."

    all_recs = load_mpd_polygons(years)
    done = load_done_keys(out_csv)
    todo = [r for r in all_recs if (r["year"], r["mpd_num"]) not in done]

    if args.limit > 0 and len(todo) > args.limit:
        if args.stratified_sample:
            picked: List[Dict[str, Any]] = []
            by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in todo:
                by_dom[r["ufvs_domain"]].append(r)
            doms = sorted(by_dom.keys())
            idx = 0
            while len(picked) < args.limit and doms:
                d = doms[idx % len(doms)]
                if by_dom[d]:
                    picked.append(by_dom[d].pop(0))
                else:
                    doms.remove(d)
                    continue
                idx += 1
            todo = picked
        else:
            todo = todo[: args.limit]

    # Group by causal HRRR hour (newest-to-oldest)
    buckets_map: Dict[datetime, List[Dict[str, Any]]] = defaultdict(list)
    for r in todo:
        buckets_map[r["hrrr_dt"]].append(r)
    buckets = sorted(buckets_map.items(), key=lambda kv: kv[0], reverse=True)

    print(
        f"=== Stage 2 MRMS FLASH + HRRR f00 Backfill ===\n"
        f"  Years={years} | Total MPDs={len(all_recs)} | Already Done={len(done)} | Remaining={len(todo)} ({len(buckets)} unique HRRR hours)\n"
        f"  Workers={args.workers} | Output={out_csv}"
    )
    if not buckets:
        print("[DONE] All requested MPDs are already backfilled.")
        return

    t_start = time.perf_counter()
    done_now = 0
    ok_hrrr = 0
    ok_flash = 0
    buf: List[Dict[str, Any]] = []
    flush_every = 20

    skipped_outage = 0
    ex = ThreadPoolExecutor(max_workers=max(1, args.workers))
    try:
        batch_sz = 30
        for b_idx in range(0, len(buckets), batch_sz):
            sub_buckets = buckets[b_idx : b_idx + batch_sz]
            futs = {ex.submit(_process_hour_bucket, hdt, b): (hdt, len(b)) for hdt, b in sub_buckets}
            for fut in as_completed(futs):
                hdt, n_b = futs[fut]
                try:
                    rows = fut.result()
                except Exception as e:
                    print(f"  [ERR] Hour bucket {hdt.isoformat()}: {e}", flush=True)
                    continue
                good_rows = [r for r in rows if (r["hrrr_ok"] == 1 or r["flash_ok"] == 1)]
                skipped_outage += len(rows) - len(good_rows)
                buf.extend(good_rows)
                done_now += len(good_rows)
                ok_hrrr += sum(r["hrrr_ok"] for r in good_rows)
                ok_flash += sum(r["flash_ok"] for r in good_rows)
                if len(buf) >= flush_every:
                    append_rows_csv(out_csv, buf)
                    buf.clear()
                    el = time.perf_counter() - t_start
                    rate = done_now / max(el, 1e-3)
                    rem_s = (len(todo) - done_now) / max(rate, 1e-6)
                    print(
                        f"  [{done_now:5d}/{len(todo)}] ({100.0*done_now/len(todo):5.1f}%) | "
                        f"HRRR ok={ok_hrrr}/{done_now} FLASH ok={ok_flash}/{done_now} | "
                        f"{rate*60.0:5.1f} MPDs/min | ETA={rem_s/60.0:5.1f} min | latest={hdt.strftime('%Y-%m-%d %HZ')}",
                        flush=True,
                    )
        ex.shutdown(wait=True)
    except KeyboardInterrupt:
        print("\n[PAUSED] KeyboardInterrupt received ? cancelling pending tasks & flushing completed rows...", flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
    finally:
        if buf:
            append_rows_csv(out_csv, buf)
            buf.clear()
        if skipped_outage:
            print(f"  [WARN] Skipped {skipped_outage} rows where both HRRR & FLASH failed (will retry on resume).", flush=True)

    el = time.perf_counter() - t_start
    print(
        f"\n[SUMMARY] Processed {done_now}/{len(todo)} MPDs in {el/60.0:.2f} min ({done_now/max(el,1e-3)*60.0:.1f} MPDs/min) "
        f"| HRRR ok={ok_hrrr}/{done_now} | FLASH ok={ok_flash}/{done_now} -> {out_csv}"
    )


if __name__ == "__main__":
    main()
