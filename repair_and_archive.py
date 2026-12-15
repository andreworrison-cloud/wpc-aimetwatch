import json
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Cleanly repair metwatch_web.py (strip any U+FEFF BOM)
# ---------------------------------------------------------------------------
mp = Path("metwatch_web.py")
mt = mp.read_text(encoding="utf-8-sig").replace("\ufeff", "")
if "faulthandler.enable()" not in mt:
    mt = "import faulthandler\nfaulthandler.enable()\n" + mt
mp.write_text(mt, encoding="utf-8")
print("[OK] Cleaned BOM in metwatch_web.py.")

# ---------------------------------------------------------------------------
# 2. Cleanly repair tle_qpf_engine.py (_ECCODES_LOCK + hourly JSONL archiver)
# ---------------------------------------------------------------------------
tp = Path("tle_qpf_engine.py")
tt = tp.read_text(encoding="utf-8-sig").replace("\ufeff", "")

if "import threading" not in tt:
    tt = tt.replace("import time\n", "import threading\nimport time\n", 1)

if "_ECCODES_LOCK" not in tt:
    tt = tt.replace(
        'HDR = {"User-Agent": "WPC-MetWatch-TLE-Engine/1.0"}',
        'HDR = {"User-Agent": "WPC-MetWatch-TLE-Engine/1.0"}\n_ECCODES_LOCK = threading.Lock()',
        1,
    )

# Replace entire _decode_grib2_single function cleanly by boundary
d_start = tt.index("def _decode_grib2_single(")
d_end = tt.index("def _split_grib2_messages(")
clean_decode_fn = '''def _decode_grib2_single(raw: bytes, need_latlon: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
    with _ECCODES_LOCK:
        gid = eccodes.codes_new_from_message(raw)
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            miss = float(eccodes.codes_get(gid, "missingValue"))
            vals = eccodes.codes_get_values(gid).astype(np.float64, copy=False)
            vals = np.where((vals == miss) | (~np.isfinite(vals)) | (vals < -1e-6) | (vals > 2000.0), np.nan, vals)
            meta: Dict[str, Any] = {
                "ni": ni,
                "nj": nj,
                "dataDate": int(eccodes.codes_get(gid, "dataDate")),
                "dataTime": int(eccodes.codes_get(gid, "dataTime")),
                "stepRange": str(eccodes.codes_get(gid, "stepRange")),
            }
            if need_latlon:
                lats = eccodes.codes_get_array(gid, "latitudes").astype(np.float64)
                lons = eccodes.codes_get_array(gid, "longitudes").astype(np.float64)
                lons = np.where(lons > 180.0, lons - 360.0, lons)
                meta["lats"] = lats
                meta["lons"] = lons
            return vals, meta
        finally:
            eccodes.codes_release(gid)


'''
tt = tt[:d_start] + clean_decode_fn + tt[d_end:]

# Replace entire MRMS eccodes block cleanly by boundary
m_start = tt.index("            raw = gzip.decompress(r.content)")
m_end = tt.index("            # Standard MRMS CONUS grid:")
clean_mrms_dec = '''            raw = gzip.decompress(r.content)
            with _ECCODES_LOCK:
                gid = eccodes.codes_new_from_message(raw)
                try:
                    ni = int(eccodes.codes_get(gid, "Ni"))
                    nj = int(eccodes.codes_get(gid, "Nj"))
                    lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                    lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                    if lon0 > 180.0:
                        lon0 -= 360.0
                    dt_str = f"{eccodes.codes_get(gid, 'dataDate')} {int(eccodes.codes_get(gid, 'dataTime')):04d}Z"
                    vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                finally:
                    eccodes.codes_release(gid)

'''
tt = tt[:m_start] + clean_mrms_dec + tt[m_end:]

# Add hourly JSONL history archiving
if "HIST_JSONL_PATH" not in tt:
    tt = tt.replace(
        'OUT_JSON_PATH = BENCHMARK_DIR / "tle_recommender_latest.json"',
        'OUT_JSON_PATH = BENCHMARK_DIR / "tle_recommender_latest.json"\nHIST_JSONL_PATH = BENCHMARK_DIR / "tle_recommender_history.jsonl"',
        1,
    )

if "_append_tle_history" not in tt:
    archive_helper = '''def _append_tle_history(payload: Dict[str, Any]) -> None:
    """Appends a compact hourly snapshot (without bulky heatmap cells) to tle_recommender_history.jsonl."""
    base_hr = payload.get("base_hour_utc")
    if not base_hr:
        return
    compact_wins = {}
    for wid, w in (payload.get("windows") or {}).items():
        compact_wins[wid] = {k: v for k, v in w.items() if k != "heatmap_cells"}
    rec = {
        "generated_utc": payload.get("generated_utc"),
        "base_hour_utc": base_hr,
        "runtime_sec": payload.get("runtime_sec"),
        "feeds": payload.get("feeds"),
        "windows": compact_wins,
    }
    existing_lines = []
    if HIST_JSONL_PATH.exists():
        for ln in HIST_JSONL_PATH.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if obj.get("base_hour_utc") != base_hr:
                    existing_lines.append(ln)
            except Exception:
                continue
    existing_lines.append(json.dumps(rec))
    HIST_JSONL_PATH.write_text("\\n".join(existing_lines) + "\\n", encoding="utf-8")


'''
    tt = tt.replace("def run_tle_recommender(", archive_helper + "def run_tle_recommender(", 1)
    tt = tt.replace(
        '    OUT_JSON_PATH.write_text(json.dumps(payload), encoding="utf-8")',
        '    OUT_JSON_PATH.write_text(json.dumps(payload), encoding="utf-8")\n    _append_tle_history(payload)',
        1,
    )

tp.write_text(tt, encoding="utf-8")
print("[OK] Repaired tle_qpf_engine.py (_ECCODES_LOCK + JSONL archiver).")
