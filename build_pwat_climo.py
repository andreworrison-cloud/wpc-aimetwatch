"""
build_pwat_climo.py ? One-time builder for NARR 32-km Daily PWAT Climatology on the 0.1-deg CONUS grid.
Outputs benchmark_results/narr_pwat_daily_climo_0p1.npz (shape 366 x 260 x 600, mm) for both
the Stage 2 MPD ML suite and Days 1-5 AI-ERO anomaly workflows.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import requests
from scipy.spatial import cKDTree

import tle_qpf_engine as tqe

NARR_LTM_URL = "https://psl.noaa.gov/thredds/fileServer/Datasets/NARR/Derived/monolevel/pr_wtr.day.ltm.nc"
RAW_NC_PATH = Path("benchmark_results") / "narr_pr_wtr_day_ltm_raw.nc"
OUT_NPZ_PATH = Path("benchmark_results") / "narr_pwat_daily_climo_0p1.npz"


def download_narr_ltm() -> Path:
    RAW_NC_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_NC_PATH.exists() and RAW_NC_PATH.stat().st_size > 100_000_000:
        print(f"[CACHE] Using existing {RAW_NC_PATH} ({RAW_NC_PATH.stat().st_size / 1e6:.1f} MB)")
        return RAW_NC_PATH
    print(f"[DL] Downloading NARR 32-km daily PWAT climatology (~131 MB)...")
    with requests.get(NARR_LTM_URL, stream=True, timeout=120, headers={"User-Agent": "WPC-MetWatch/1.0"}) as r:
        r.raise_for_status()
        tmp = RAW_NC_PATH.with_suffix(".nc.part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(RAW_NC_PATH)
    print(f"[OK] Saved {RAW_NC_PATH} ({RAW_NC_PATH.stat().st_size / 1e6:.1f} MB)")
    return RAW_NC_PATH


def open_nc_any(path: Path):
    import xarray as xr
    last_err = None
    for eng in (None, "netcdf4", "h5netcdf", "scipy"):
        try:
            kw = {"decode_times": False}
            if eng is not None:
                kw["engine"] = eng
            return xr.open_dataset(path, **kw)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not open {path} with xarray (install netCDF4 or h5netcdf): {last_err}")


def build_0p1_climo() -> Path:
    nc_path = download_narr_ltm()
    ds = open_nc_any(nc_path)
    try:
        vname = "pr_wtr" if "pr_wtr" in ds.data_vars else list(ds.data_vars)[0]
        arr = np.asarray(ds[vname].values, dtype=np.float32)  # (365 or 366, ny, nx), kg/m2 == mm
        lat_k = "lat" if "lat" in ds.coords or "lat" in ds else "latitude"
        lon_k = "lon" if "lon" in ds.coords or "lon" in ds else "longitude"
        lats = np.asarray(ds[lat_k].values, dtype=np.float64)
        lons = np.asarray(ds[lon_k].values, dtype=np.float64)
        lons = np.where(lons > 180.0, lons - 360.0, lons)
    finally:
        ds.close()

    if lats.ndim == 1 and lons.ndim == 1:
        lons2, lats2 = np.meshgrid(lons, lats)
    else:
        lats2, lons2 = lats, lons

    # Nearest-neighbor projection onto tle_qpf_engine's exact (260, 600) 0.1-deg CONUS grid
    cos_ref = np.cos(np.radians(38.0))
    src_pts = np.column_stack([lats2.ravel(), lons2.ravel() * cos_ref])
    tree = cKDTree(src_pts)
    glon2, glat2 = np.meshgrid(tqe.LON_CENTERS, tqe.LAT_CENTERS)
    dst_pts = np.column_stack([glat2.ravel(), glon2.ravel() * cos_ref])
    _, nn_idx = tree.query(dst_pts, workers=-1)

    n_days = arr.shape[0]
    flat = arr.reshape(n_days, -1)
    proj = flat[:, nn_idx].reshape(n_days, tqe.NY, tqe.NX).astype(np.float32)
    proj = np.where(np.isfinite(proj) & (proj > 0.5) & (proj < 100.0), proj, np.nan)

    # Ensure 366-day calendar (index 0 = Jan 1 ... index 365 = Dec 31 leap)
    if n_days == 365:
        proj366 = np.empty((366, tqe.NY, tqe.NX), dtype=np.float32)
        proj366[:59] = proj[:59]
        proj366[59] = 0.5 * (proj[58] + proj[59])  # Feb 29 interpolated
        proj366[60:] = proj[59:]
    else:
        proj366 = proj[:366]

    # Store compact float16 (~25 MB compressed) + remove raw 131 MB temp file only if user prefers (keep for now)
    np.savez_compressed(
        OUT_NPZ_PATH,
        pwat_mean_mm=proj366.astype(np.float16),
        lat_centers=tqe.LAT_CENTERS.astype(np.float32),
        lon_centers=tqe.LON_CENTERS.astype(np.float32),
        source="NOAA PSL NARR 32km Daily LTM (pr_wtr.day.ltm.nc)",
    )
    print(f"[OK] Built {OUT_NPZ_PATH} ({OUT_NPZ_PATH.stat().st_size / 1e6:.2f} MB) | shape={proj366.shape}")
    # Sanity check: Dec 17 (DOY 351 -> idx 350) over Fort Lauderdale (26.1N, -80.15W) and Denver (39.7N, -105.0W)
    for lbl, la, lo in [("Fort Lauderdale Dec 17", 26.1, -80.15), ("Denver Dec 17", 39.7, -105.0), ("Fort Lauderdale Aug 15", 26.1, -80.15)]:
        doy_idx = 350 if "Dec" in lbl else 226
        yi = int(np.argmin(np.abs(tqe.LAT_CENTERS - la)))
        xi = int(np.argmin(np.abs(tqe.LON_CENTERS - lo)))
        mm = float(proj366[doy_idx, yi, xi])
        print(f"  Climo check {lbl:<24s}: {mm:.1f} mm ({mm/25.4:.2f}\")")
    return OUT_NPZ_PATH


if __name__ == "__main__":
    build_0p1_climo()
