import struct, zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import requests
import eccodes

HDR = {"User-Agent": "WPC-MetWatch-SoilUrban-Verify/1.0"}
now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

# 1. Verify HRRR MSTAV units & sample values
print("=== 1. HRRR MSTAV Live Decode Check ===")
for lag in range(1, 5):
    dt = now - timedelta(hours=lag)
    ymd, hh = dt.strftime("%Y%m%d"), dt.strftime("%H")
    base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf00.grib2"
    ri = requests.get(base + ".idx", headers=HDR, timeout=8)
    if not ri.ok:
        continue
    lines = ri.text.splitlines()
    for i, ln in enumerate(lines):
        if ":MSTAV:" in ln:
            b0 = int(ln.split(":")[1])
            b1 = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
            rg = requests.get(base, headers={**HDR, "Range": f"bytes={b0}-{b1}"}, timeout=15)
            gid = eccodes.codes_new_from_message(rg.content)
            try:
                units = eccodes.codes_get(gid, "units")
                miss = float(eccodes.codes_get(gid, "missingValue"))
                vals = eccodes.codes_get_values(gid)
                v = vals[(vals != miss) & np.isfinite(vals) & (vals >= 0) & (vals <= 200)]
                print(f"  HRRR {ymd} {hh}Z MSTAV | {len(rg.content)/1024:.0f} KB | units='{units}' | min={v.min():.2f}, p50={np.median(v):.2f}, p90={np.percentile(v,90):.2f}, max={v.max():.2f}")
            finally:
                eccodes.codes_release(gid)
            break
    break

# 2. Verify MRLC NLCD 2021 Imperviousness decode (ArcGrid or uncompressed/deflate GeoTIFF)
print("\n=== 2. MRLC NLCD 2021 Imperviousness Decode Check ===")
u_arc = (
    "https://www.mrlc.gov/geoserver/mrlc_display/wcs?service=WCS&version=1.0.0&request=GetCoverage"
    "&coverage=mrlc_display:NLCD_2021_Impervious_L48&crs=EPSG:4326&bbox=-126,24,-66,50&width=600&height=260&format=ArcGrid"
)
ra = requests.get(u_arc, headers=HDR, timeout=15)
print(f"  ArcGrid attempt: HTTP {ra.status_code} | {ra.headers.get('Content-Type','')} | {len(ra.content)/1024:.1f} KB")
if ra.ok and b"ncols" in ra.content[:120].lower():
    print("  ArcGrid head:", ra.text[:140].replace("\n", " | "))
else:
    u_tif = u_arc.replace("format=ArcGrid", "format=GeoTIFF")
    rt = requests.get(u_tif, headers=HDR, timeout=15)
    b = rt.content
    endian = "<" if b[:2] == b"II" else ">"
    ifd_off = struct.unpack(endian + "I", b[4:8])[0]
    n_ent = struct.unpack(endian + "H", b[ifd_off:ifd_off + 2])[0]
    tags = {}
    for k in range(n_ent):
        off = ifd_off + 2 + k * 12
        tag, typ, cnt, val = struct.unpack(endian + "HHII", b[off:off + 12])
        if typ == 3 and cnt == 1:
            val = struct.unpack(endian + "H", b[off + 8:off + 10])[0]
        tags[tag] = (typ, cnt, val)
    print(f"  GeoTIFF tags: W={tags.get(256)} H={tags.get(257)} BPS={tags.get(258)} Comp={tags.get(259)} SPP={tags.get(277)} StripOff={tags.get(273)} StripBC={tags.get(279)} TileW={tags.get(322)}")

# 3. Print exact tle_qpf_engine.py anchors around candidate building & return payload
print("\n=== 3. tle_qpf_engine.py Insertion Anchors ===")
lines = Path("tle_qpf_engine.py").read_text(encoding="utf-8").splitlines()
for i, ln in enumerate(lines, 1):
    if any(k in ln for k in ("def _evaluate_window(", "cpc_ant_7d_in", "def run_tle_recommender(", "mrms1, mrms3 =")):
        print(f"  L{i:4d}: {ln}")
