"""
metwatch_web.py (v3)
Platform-independent, zero-GCP WPC MetWatch AI Flash Flood Co-Pilot.
- Live MetWatch Mode: WPC Dark Reference cartography, live NEXRAD/MRMS/ERO/MPD/WWA,
  candidate MPD LAT...LON/sketch evaluation, RFC Gridded FFG, NIFC burn scars, WeatherNext 3.
- Case-Study Replay Mode: Pauses & hides live feeds cleanly; renders archived MPDs with
  strict severity Z-order (FFE=Magenta > Considerable=Red > Base=Orange > None=Gray),
  date/season/UFVS/tier filters, MPD # search, single-MPD Focus Mode, and Prev/Next stepping.
"""
from __future__ import annotations
import faulthandler
faulthandler.enable()

import json
import re
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
try:
    import obstore
except ImportError:
    obstore = None
import requests
import xarray as xr
try:
    import zarr
except ImportError:
    zarr = None
from shapely.geometry import Point, Polygon, mapping, shape

HOST = "127.0.0.1"
PORT = 8765
HTTP_TIMEOUT = 15
HEADERS = {"User-Agent": "(WPC-MetWatch-Pilot, weather.gov)"}

_GIS_HTTP_CACHE: Dict[str, Tuple[float, Any]] = {}
_GIS_CACHE_LOCK = threading.Lock()


def _resilient_gis_get(url: str, **kwargs: Any) -> requests.Response:
    is_gis = any(h in str(url) for h in ("mapservices.weather.noaa.gov", "arcgis.com", "wpc_data.geojson"))
    if not is_gis:
        return requests.get(url, **kwargs)
    params = kwargs.get("params") or {}
    norm_items = tuple(sorted((str(k), str(v)) for k, v in params.items() if str(k) not in ("t", "_", "ts")))
    ckey = f"{url}?{norm_items}"
    last_exc: Optional[Exception] = None
    last_resp: Optional[requests.Response] = None
    for attempt in range(2):
        try:
            r = requests.get(url, **kwargs)
            last_resp = r
            if r.ok:
                txt = r.text.lstrip()
                bad = False
                if txt.startswith("{"):
                    try:
                        js = r.json()
                        if isinstance(js, dict) and "error" in js and "features" not in js and "results" not in js:
                            bad = True
                    except Exception:
                        bad = True
                if not bad:
                    with _GIS_CACHE_LOCK:
                        _GIS_HTTP_CACHE[ckey] = (time.time(), r)
                    return r
        except Exception as exc:
            last_exc = exc
        if attempt == 0:
            time.sleep(1.0)
    with _GIS_CACHE_LOCK:
        cached = _GIS_HTTP_CACHE.get(ckey)
    if cached and (time.time() - cached[0]) <= 2700.0:
        return cached[1]
    if last_resp is not None:
        return last_resp
    if last_exc is not None:
        raise last_exc
    return requests.get(url, **kwargs)


RFC_FFG_URL = "https://mapservices.weather.noaa.gov/raster/rest/services/precip/rfc_gridded_ffg/MapServer/identify"
WPC_DASHBOARD_GEOJSON = "https://andreworrison-cloud.github.io/wpc-hydro-dashboard/wpc_data.geojson"
WPC_ERO_FALLBACK_URL = "https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer/0/query"
NOAA_WWA_URL = "https://mapservices.weather.noaa.gov/eventdriven/rest/services/WWA/watch_warn_adv/MapServer/1/query"
NIFC_URL = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Interagency_Perimeters/FeatureServer/0/query"

BENCHMARK_DIR = Path("benchmark_results")
_WN3_STATUS: Dict[str, Any] = {"checked_at": 0.0, "active": False, "note": "Not checked yet"}
_WN3_DS_CACHE: Dict[str, Any] = {"opened_at": 0.0, "prefix": None, "init_dt": None, "ds": None}
_WN3_SLAB_LOCK = threading.Lock()
_WN3_SLAB_CACHE: Dict[str, Any] = {"init_tag": None, "init_dt": None, "data": None}
_WN3_CACHE_DIR = Path("grib_cache") / "wn3"


# ---------------------------------------------------------------------------
# Geospatial & Live Diagnostic Helpers
# ---------------------------------------------------------------------------
def parse_latlon(raw_text: str) -> Polygon:
    match = re.search(r"LAT\.\.\.LON\s+([\d\s]+)", raw_text, flags=re.IGNORECASE)
    tokens = (match.group(1) if match else raw_text).split()
    coords: List[Tuple[float, float]] = []
    for tok in tokens:
        if len(tok) == 8 and tok.isdigit():
            lat = int(tok[:4]) / 100.0
            lon_raw = int(tok[4:]) / 100.0
            lon = -(100.0 + lon_raw) if (lat >= 50.5 or lon_raw < 62.0) else -lon_raw
            coords.append((lon, lat))
    if len(coords) < 3:
        raise ValueError("Provide at least 3 valid 8-digit WPC LAT...LON tokens.")
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return Polygon(coords)


def interior_sample_points(poly: Polygon, grid_n: int = 2) -> List[Tuple[float, float]]:
    pts = [(poly.centroid.x, poly.centroid.y)]
    minx, miny, maxx, maxy = poly.bounds
    for x in np.linspace(minx, maxx, grid_n + 2)[1:-1]:
        for y in np.linspace(miny, maxy, grid_n + 2)[1:-1]:
            if poly.contains(Point(x, y)):
                pts.append((float(x), float(y)))
    return pts


def _query_single_ffg_point(lon: float, lat: float, extent: str) -> Dict[str, float]:
    params = {
        "f": "json",
        "geometry": f"{lon:.4f},{lat:.4f}",
        "geometryType": "esriGeometryPoint",
        "sr": "4326",
        "layers": "all:3,7,11",
        "tolerance": 2,
        "mapExtent": extent,
        "imageDisplay": "400,400,96",
        "returnGeometry": "false",
    }
    vals: Dict[str, float] = {}
    r = requests.get(RFC_FFG_URL, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    for item in r.json().get("results", []):
        lid = item.get("layerId")
        attrs = item.get("attributes", {})
        raw = attrs.get("Service Pixel Value") or attrs.get("Classify.Pixel Value")
        try:
            val_in = float(raw) / 25.4
        except (TypeError, ValueError):
            continue
        if not (0.05 <= val_in <= 25.0):
            continue
        if lid == 3:
            vals["1hr"] = val_in
        elif lid == 7:
            vals["3hr"] = val_in
        elif lid == 11:
            vals["6hr"] = val_in
    return vals


_FFG_META_CACHE: Dict[str, Any] = {"ts": 0.0, "valid_utc": None}


def _get_rfc_ffg_valid_utc() -> Optional[str]:
    now_ts = time.time()
    if _FFG_META_CACHE["valid_utc"] and (now_ts - _FFG_META_CACHE["ts"]) < 900:
        return _FFG_META_CACHE["valid_utc"]
    base = RFC_FFG_URL.rsplit("/identify", 1)[0]
    for lid in (2, 6, 10):
        try:
            r = requests.get(
                f"{base}/{lid}/query",
                params={"where": "1=1", "outFields": "*", "returnGeometry": "false", "resultRecordCount": 5, "f": "json"},
                headers=HEADERS,
                timeout=6,
            )
            if not r.ok:
                continue
            feats = r.json().get("features") or []
            best_dt = None
            for ft in feats:
                attrs = ft.get("attributes") or {}
                for k, v in attrs.items():
                    kl = k.lower()
                    if v is None or not any(tok in kl for tok in ("valid", "issue", "filedate", "time", "date")):
                        continue
                    dt = None
                    if isinstance(v, (int, float)) and v > 1e11:
                        dt = datetime.fromtimestamp(v / 1000.0, tz=timezone.utc)
                    elif isinstance(v, str) and len(v) >= 10:
                        try:
                            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                        except Exception:
                            dt = None
                    if dt and (best_dt is None or dt > best_dt):
                        best_dt = dt
            if best_dt is not None:
                val = best_dt.strftime("%Y-%m-%d %H:%MZ")
                _FFG_META_CACHE.update({"ts": now_ts, "valid_utc": val})
                return val
        except Exception:
            continue
    return _FFG_META_CACHE["valid_utc"]


def check_rfc_ffg(poly: Polygon) -> Dict[str, Any]:
    pts = interior_sample_points(poly, grid_n=3)
    minx, miny, maxx, maxy = poly.bounds
    extent = f"{minx - 0.5},{miny - 0.5},{maxx + 0.5},{maxy + 0.5}"
    buckets: Dict[str, List[float]] = {"1hr": [], "3hr": [], "6hr": []}

    with ThreadPoolExecutor(max_workers=10) as ex:
        f_valid = ex.submit(_get_rfc_ffg_valid_utc)
        futs = [ex.submit(_query_single_ffg_point, lon, lat, extent) for lon, lat in pts]
        for fut in futs:
            try:
                res = fut.result()
                for k, v in res.items():
                    buckets[k].append(v)
            except Exception:
                continue
        try:
            valid_utc = f_valid.result()
        except Exception:
            valid_utc = None

    out: Dict[str, Any] = {
        "sampled_points": len(pts),
        "valid_points": max((len(v) for v in buckets.values()), default=0),
        "valid_utc": valid_utc or "Live NOAA Mosaic",
    }
    for k, vals in buckets.items():
        out[f"ffg_{k}_min_in"] = round(float(np.min(vals)), 2) if vals else None
        out[f"ffg_{k}_mean_in"] = round(float(np.mean(vals)), 2) if vals else None
    return out


def check_wpc_day1_ero(poly: Polygon) -> List[str]:
    minx, miny, maxx, maxy = poly.bounds
    params = {
        "where": "1=1",
        "geometry": f"{minx},{miny},{maxx},{maxy}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "outlook,dn,valid_time",
        "outSR": "4326",
        "f": "geojson",
    }
    try:
        r = _resilient_gis_get(WPC_ERO_FALLBACK_URL, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        cats = []
        for feat in r.json().get("features", []):
            geom = feat.get("geometry")
            if geom and poly.intersects(shape(geom)):
                props = feat.get("properties", {})
                cats.append(str(props.get("outlook") or props.get("dn") or "ERO"))
        return sorted(set(cats)) or ["NONE"]
    except Exception as exc:
        return [f"Unavailable ({type(exc).__name__})"]


def check_nifc_burn_scars(poly: Polygon, min_acres: float = 500.0) -> Dict[str, Any]:
    minx, miny, maxx, maxy = poly.bounds
    params = {
        "where": f"poly_GISAcres >= {min_acres}",
        "geometry": f"{minx},{miny},{maxx},{maxy}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "poly_IncidentName,poly_GISAcres,attr_PercentContained",
        "outSR": "4326",
        "f": "geojson",
    }
    try:
        r = _resilient_gis_get(NIFC_URL, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        hits = []
        scars_geojson = []
        for feat in r.json().get("features", []):
            geom = feat.get("geometry")
            if geom and poly.intersects(shape(geom)):
                p = feat.get("properties", {})
                hits.append({
                    "name": p.get("poly_IncidentName", "Unknown"),
                    "acres": round(float(p.get("poly_GISAcres") or 0.0), 1),
                })
                scars_geojson.append(feat)
        hits.sort(key=lambda x: x["acres"], reverse=True)
        return {
            "count": len(hits),
            "top_scars": hits[:6],
            "geojson": {"type": "FeatureCollection", "features": scars_geojson},
        }
    except Exception as exc:
        return {"count": 0, "top_scars": [], "error": str(exc), "geojson": {"type": "FeatureCollection", "features": []}}


def _load_or_build_wn3_conus_slab(init_dt: datetime, ds: Any) -> Optional[Dict[str, Any]]:
    """Loads or builds a compressed CONUS 0.1-deg (+1h..+24h) slab for sub-10ms polygon queries."""
    init_tag = init_dt.strftime("%Y%m%d_%H")
    with _WN3_SLAB_LOCK:
        if _WN3_SLAB_CACHE.get("init_tag") == init_tag and _WN3_SLAB_CACHE.get("data") is not None:
            return _WN3_SLAB_CACHE["data"]

        _WN3_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        npz_path = _WN3_CACHE_DIR / f"wn3_conus_0p1_{init_tag}Z.npz"
        if npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as z:
                    slab = {k: z[k] for k in z.files}
                    slab["base_var"] = str(slab["base_var"].item()) if "base_var" in slab else "experimental_tp_1hr"
                _WN3_SLAB_CACHE.update({"init_tag": init_tag, "init_dt": init_dt, "data": slab})
                return slab
            except Exception:
                try:
                    npz_path.unlink(missing_ok=True)
                except Exception:
                    pass

        lat_c = "lat_0p1" if "lat_0p1" in ds.coords else ("lat" if "lat" in ds.coords else "latitude")
        lon_c = "lon_0p1" if "lon_0p1" in ds.coords else ("lon" if "lon" in ds.coords else "longitude")
        use_360 = bool(float(ds[lon_c].max()) > 180.0)
        lat_asc = bool(float(ds[lat_c][0]) < float(ds[lat_c][-1]))
        lat_sl = slice(22.0, 52.0) if lat_asc else slice(52.0, 22.0)
        lon_sl = slice(230.0, 298.0) if use_360 else slice(-130.0, -62.0)

        base = "experimental_tp_1hr" if "experimental_tp_1hr_p90" in ds.data_vars else "total_precipitation_1hr"
        want_vars = [
            v for v in (
                f"{base}_mean",
                f"{base}_p50",
                f"{base}_p75",
                f"{base}_p90",
                "imerg_tp_1hr_p90",
                "temperature_2m_p50",
            )
            if v in ds.data_vars
        ]
        n_slab_leads = min(24, int(ds.sizes.get("lead_time", 48)))
        sub = ds[want_vars].sel({lat_c: lat_sl, lon_c: lon_sl}).isel(lead_time=slice(0, n_slab_leads)).load()

        lats_1d = np.asarray(sub[lat_c].values, dtype=np.float32)
        lons_raw = np.asarray(sub[lon_c].values, dtype=np.float32)
        lons_wgs = (((lons_raw + 180.0) % 360.0) - 180.0).astype(np.float32) if use_360 else lons_raw

        save_dict: Dict[str, Any] = {
            "lats": lats_1d,
            "lons_wgs": lons_wgs,
            "base_var": np.array(base),
        }
        for vn in want_vars:
            save_dict[vn] = np.asarray(sub[vn].values, dtype=np.float32)

        tmp_npz = _WN3_CACHE_DIR / f".tmp_{init_tag}_{int(time.time() * 1000)}.npz"
        try:
            np.savez(tmp_npz, **save_dict)
            tmp_npz.replace(npz_path)
            # Prune older cached slabs, keeping the 3 most recent hourly cycles
            old_slabs = sorted(_WN3_CACHE_DIR.glob("wn3_conus_0p1_*Z.npz"), reverse=True)
            for old_f in old_slabs[3:]:
                old_f.unlink(missing_ok=True)
        except Exception:
            tmp_npz.unlink(missing_ok=True)

        slab_mem = dict(save_dict)
        slab_mem["base_var"] = base
        _WN3_SLAB_CACHE.update({"init_tag": init_tag, "init_dt": init_dt, "data": slab_mem})
        return slab_mem


def check_weathernext3_qpf(
    poly: Polygon,
    force_recheck: bool = False,
    valid_start_utc: Optional[datetime] = None,
    window_hours: int = 6,
) -> Dict[str, Any]:
    from shapely.geometry import Point
    from shapely.prepared import prep

    now_ts = time.time()
    if not force_recheck and (now_ts - _WN3_STATUS["checked_at"] < 600) and not _WN3_STATUS["active"]:
        return {"status": "PENDING", "detail": _WN3_STATUS["note"]}

    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    ds = None
    init_dt = None

    if (
        not force_recheck
        and _WN3_DS_CACHE.get("ds") is not None
        and (now_ts - float(_WN3_DS_CACHE.get("opened_at", 0.0)) < 600.0)
    ):
        ds = _WN3_DS_CACHE["ds"]
        init_dt = _WN3_DS_CACHE["init_dt"]
    else:
        try:
            probe = obstore.store.GCSStore(
                bucket="weathernext3_statistics_spatial",
                prefix="weathernext_3_0_0_statistics/zarr",
            )
            probe.list_with_delimiter()
            _WN3_STATUS.update({"checked_at": now_ts, "active": True, "note": "Allowlist active"})
        except Exception as exc:
            msg = str(exc)
            note = (
                "Waiting on Google WeatherNext 3 allowlist (HTTP 403)"
                if ("403" in msg or "Forbidden" in msg)
                else msg[:140]
            )
            _WN3_STATUS.update({"checked_at": now_ts, "active": False, "note": note})
            return {"status": "PENDING", "detail": note}

        chosen_prefix = None
        for lag_h in range(4, 24):
            cand_dt = now_utc - timedelta(hours=lag_h)
            year_dir = f"{cand_dt.year}_to_present" if cand_dt.year >= 2026 else str(cand_dt.year)
            pref = f"weathernext_3_0_0_statistics/zarr/{year_dir}/{cand_dt.strftime('%Y%m%d_%H')}hr_01_preds/predictions.zarr"
            try:
                st = obstore.store.GCSStore(bucket="weathernext3_statistics_spatial", prefix=pref)
                obstore.head(st, "zarr.json")
                chosen_prefix, init_dt = pref, cand_dt
                break
            except Exception:
                continue

        if not chosen_prefix or init_dt is None:
            return {"status": "ACTIVE_NO_RECENT_RUN", "detail": "Allowlist active, no run found in last 24h."}

        if _WN3_DS_CACHE.get("prefix") == chosen_prefix and _WN3_DS_CACHE.get("ds") is not None:
            ds = _WN3_DS_CACHE["ds"]
            _WN3_DS_CACHE["opened_at"] = now_ts
        else:
            st = obstore.store.GCSStore(bucket="weathernext3_statistics_spatial", prefix=chosen_prefix)
            ds = xr.open_zarr(zarr.storage.ObjectStore(st), chunks={})
            _WN3_DS_CACHE.update({"opened_at": now_ts, "prefix": chosen_prefix, "init_dt": init_dt, "ds": ds})

    t_start = valid_start_utc.astimezone(timezone.utc) if isinstance(valid_start_utc, datetime) else now_utc
    n_leads = int(ds.sizes.get("lead_time", 48))
    win_h = max(1, int(window_hours))
    diff_h = max(0, int(round((t_start - init_dt).total_seconds() / 3600.0)))
    if diff_h >= n_leads:
        return {
            "status": "OUT_OF_RANGE",
            "init_utc": init_dt.strftime("%Y-%m-%dT%H:00Z"),
            "detail": f"Requested window +{diff_h}h exceeds +{n_leads}h hourly horizon.",
        }
    idx_start = diff_h
    idx_end = min(n_leads, idx_start + win_h)
    lead_lo_h = idx_start
    lead_hi_h = idx_end

    minx, miny, maxx, maxy = poly.bounds
    pad = 0.12
    in_conus = (miny >= 22.2 and maxy <= 51.8 and minx >= -129.8 and maxx <= -62.2)

    arrays: Dict[str, np.ndarray] = {}
    cache_mode = "ZARR_DIRECT"
    base = "experimental_tp_1hr" if "experimental_tp_1hr_p90" in ds.data_vars else "total_precipitation_1hr"

    slab = _load_or_build_wn3_conus_slab(init_dt, ds) if (in_conus and idx_end <= 24) else None
    if slab is not None and f"{slab['base_var']}_p90" in slab and idx_end <= int(slab[f"{slab['base_var']}_p90"].shape[0]):
        base = slab["base_var"]
        all_lats = slab["lats"]
        all_lons = slab["lons_wgs"]
        iy = np.where((all_lats >= miny - pad) & (all_lats <= maxy + pad))[0]
        ix = np.where((all_lons >= minx - pad) & (all_lons <= maxx + pad))[0]
        if len(iy) == 0:
            iy = np.array([int(np.argmin(np.abs(all_lats - 0.5 * (miny + maxy))))])
        if len(ix) == 0:
            ix = np.array([int(np.argmin(np.abs(all_lons - 0.5 * (minx + maxx))))])
        lats_1d = all_lats[iy].astype(float)
        lons_wgs = all_lons[ix].astype(float)
        for vn in (f"{base}_mean", f"{base}_p50", f"{base}_p75", f"{base}_p90", "imerg_tp_1hr_p90", "temperature_2m_p50"):
            if vn in slab:
                arrays[vn] = np.asarray(slab[vn][idx_start:idx_end, :, :][:, iy, :][:, :, ix], dtype=float)
        cache_mode = "CONUS_SLAB"
    else:
        lat_c = "lat_0p1" if "lat_0p1" in ds.coords else ("lat" if "lat" in ds.coords else "latitude")
        lon_c = "lon_0p1" if "lon_0p1" in ds.coords else ("lon" if "lon" in ds.coords else "longitude")
        use_360 = bool(float(ds[lon_c].max()) > 180.0)
        lat_lo, lat_hi = max(-90.0, miny - pad), min(90.0, maxy + pad)
        lat_asc = bool(float(ds[lat_c][0]) < float(ds[lat_c][-1]))
        lat_slice = slice(lat_lo, lat_hi) if lat_asc else slice(lat_hi, lat_lo)
        if use_360:
            lon_lo = max(0.0, (minx % 360.0) - pad)
            lon_hi = min(359.99, (maxx % 360.0) + pad)
        else:
            lon_lo, lon_hi = minx - pad, maxx + pad

        want_vars = [v for v in (f"{base}_mean", f"{base}_p50", f"{base}_p75", f"{base}_p90", "imerg_tp_1hr_p90", "temperature_2m_p50") if v in ds.data_vars]
        sub = ds[want_vars].sel({lat_c: lat_slice, lon_c: slice(lon_lo, lon_hi)}).isel(lead_time=slice(idx_start, idx_end)).load()
        if sub.sizes.get(lat_c, 0) == 0 or sub.sizes.get(lon_c, 0) == 0:
            cx = (0.5 * (minx + maxx)) % 360.0 if use_360 else 0.5 * (minx + maxx)
            cy = 0.5 * (miny + maxy)
            pt_ds = ds[want_vars].sel({lat_c: cy, lon_c: cx}, method="nearest").isel(lead_time=slice(idx_start, idx_end)).load()
            sub = pt_ds.expand_dims({lat_c: [float(pt_ds[lat_c].values)], lon_c: [float(pt_ds[lon_c].values)]}).transpose("lead_time", lat_c, lon_c)
        lats_1d = np.asarray(sub[lat_c].values, dtype=float)
        lons_1d = np.asarray(sub[lon_c].values, dtype=float)
        lons_wgs = ((lons_1d + 180.0) % 360.0) - 180.0 if use_360 else lons_1d
        for vn in want_vars:
            arrays[vn] = np.asarray(sub[vn].values, dtype=float)

    p_buf = prep(poly.buffer(0.08))
    mask2d = np.array([[p_buf.contains(Point(float(x), float(y))) for x in lons_wgs] for y in lats_1d], dtype=bool)
    if not np.any(mask2d):
        mask2d[:] = True

    m2in = 39.3700787
    def _masked_in(vname: str) -> np.ndarray:
        return np.where(mask2d[None, :, :], arrays[vname] * m2in, np.nan)

    def _safe_max(arr: np.ndarray) -> float:
        return round(float(np.nanmax(arr)), 2) if np.any(np.isfinite(arr)) else 0.0

    def _safe_mean(arr: np.ndarray) -> float:
        return round(float(np.nanmean(arr)), 2) if np.any(np.isfinite(arr)) else 0.0

    mean_a = _masked_in(f"{base}_mean")
    p50_a = _masked_in(f"{base}_p50") if f"{base}_p50" in arrays else mean_a
    p75_a = _masked_in(f"{base}_p75")
    p90_a = _masked_in(f"{base}_p90")

    def max_roll3(a: np.ndarray) -> float:
        if a.shape[0] < 3:
            tot = np.where(mask2d, np.nansum(a, axis=0), np.nan)
            return _safe_max(tot)
        rolls = [np.where(mask2d, np.nansum(a[i : i + 3], axis=0), np.nan) for i in range(a.shape[0] - 2)]
        return _safe_max(np.asarray(rolls))

    tot_mean_2d = np.where(mask2d, np.nansum(mean_a, axis=0), np.nan)
    tot_p50_2d = np.where(mask2d, np.nansum(p50_a, axis=0), np.nan)
    tot_p75_2d = np.where(mask2d, np.nansum(p75_a, axis=0), np.nan)
    tot_p90_2d = np.where(mask2d, np.nansum(p90_a, axis=0), np.nan)

    max_3h_mean = max_roll3(mean_a)
    max_3h_p50 = max_roll3(p50_a)
    max_3h_p75 = max_roll3(p75_a)
    max_3h_p90 = max_roll3(p90_a)
    max_6h_mean = _safe_max(tot_mean_2d)
    max_6h_p90 = _safe_max(tot_p90_2d)

    out_res: Dict[str, Any] = {
        "status": "ACTIVE",
        "cache_mode": cache_mode,
        "init_utc": init_dt.strftime("%Y-%m-%dT%H:00Z"),
        "valid_leads": f"+{lead_lo_h}h to +{lead_hi_h}h ({t_start.strftime('%H:%MZ')}–{(t_start + timedelta(hours=idx_end - idx_start)).strftime('%H:%MZ')})",
        "precip_head": "PARDIG (experimental_tp_1hr)" if base == "experimental_tp_1hr" else base,
        "n_grid_cells": int(np.sum(mask2d)),
        "max_1hr_p90_in": _safe_max(p90_a),
        "max_3hr_mean_in": max_3h_mean,
        "max_3hr_p50_in": max_3h_p50,
        "max_3hr_p75_in": max_3h_p75,
        "max_3hr_p90_in": max_3h_p90,
        "max_6hr_mean_in": max_6h_mean,
        "max_6hr_p50_in": _safe_max(tot_p50_2d),
        "max_6hr_p75_in": _safe_max(tot_p75_2d),
        "max_6hr_p90_in": max_6h_p90,
        "areal_6hr_mean_in": _safe_mean(tot_mean_2d),
        "area_ge_1in_pct": round(100.0 * float(np.sum(np.isfinite(tot_p90_2d) & (tot_p90_2d >= 1.0))) / max(1, int(np.sum(mask2d))), 1),
        "area_ge_2in_pct": round(100.0 * float(np.sum(np.isfinite(tot_p90_2d) & (tot_p90_2d >= 2.0))) / max(1, int(np.sum(mask2d))), 1),
        "active_precip_hrs": int(sum(1 for h in range(p90_a.shape[0]) if np.any(np.isfinite(p90_a[h]) & (p90_a[h] >= 0.10)))),
        "spread_3hr_in": round(max(0.0, max_3h_p90 - max_3h_mean), 2),
        "spread_6hr_in": round(max(0.0, max_6h_p90 - max_6h_mean), 2),
    }

    if "imerg_tp_1hr_p90" in arrays:
        out_res["imerg_max_3hr_p90_in"] = max_roll3(_masked_in("imerg_tp_1hr_p90"))

    if "temperature_2m_p50" in arrays:
        t2_c = np.where(mask2d[None, :, :], arrays["temperature_2m_p50"] - 273.15, np.nan)
        valid_t = np.isfinite(t2_c)
        if np.any(valid_t):
            liq_frac = round(100.0 * float(np.mean(t2_c[valid_t] >= 0.5)), 1)
            out_res["t2m_p50_min_c"] = round(float(np.nanmin(t2_c)), 1)
            out_res["t2m_p50_mean_c"] = round(float(np.nanmean(t2_c)), 1)
            out_res["liquid_frac_pct"] = liq_frac
            out_res["precip_phase"] = "RAIN" if liq_frac >= 85.0 else ("SNOW_COLD" if liq_frac <= 20.0 else "MIX_RAIN_SNOW")

    return out_res


def fetch_live_national_layers() -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    out: Dict[str, Any] = {
        "updated_utc": now_utc.strftime("%b %d, %H%MZ"),
        "ero_day1": {"type": "FeatureCollection", "features": []},
        "mpd_active": {"type": "FeatureCollection", "features": []},
        "hydro_alerts": {"type": "FeatureCollection", "features": []},
    }

    got_ero = False
    try:
        r_wpc = _resilient_gis_get(f"{WPC_DASHBOARD_GEOJSON}?t={int(time.time())}", headers=HEADERS, timeout=HTTP_TIMEOUT)
        if r_wpc.ok:
            feats = r_wpc.json().get("features", [])
            ero_feats = [f for f in feats if f.get("properties", {}).get("dataType") == "ERO"]
            mpd_feats = []
            for f in feats:
                p = f.get("properties", {})
                if p.get("dataType") != "MPD":
                    continue
                vend = p.get("valid_end_utc")
                if vend:
                    try:
                        if datetime.fromisoformat(vend.replace("Z", "+00:00")) <= now_utc:
                            continue
                    except Exception:
                        pass
                mpd_feats.append(f)
            out["ero_day1"] = {"type": "FeatureCollection", "features": ero_feats}
            out["mpd_active"] = {"type": "FeatureCollection", "features": mpd_feats}
            got_ero = True
    except Exception:
        pass

    if not got_ero:
        try:
            r_ero = _resilient_gis_get(
                WPC_ERO_FALLBACK_URL,
                params={"where": "1=1", "outFields": "outlook,dn,valid_time,issue_time", "outSR": "4326", "f": "geojson"},
                headers=HEADERS,
                timeout=HTTP_TIMEOUT,
            )
            if r_ero.ok:
                out["ero_day1"] = r_ero.json()
        except Exception:
            pass

    try:
        where = "prod_type IN ('Flash Flood Warning', 'Flood Warning', 'Flood Advisory', 'Flood Watch', 'Flash Flood Watch')"
        r_wwa = _resilient_gis_get(
            NOAA_WWA_URL,
            params={"where": where, "outFields": "prod_type,wfo,expiration,url", "returnGeometry": "true", "f": "geojson", "t": int(time.time())},
            headers=HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        if r_wwa.ok:
            data = r_wwa.json()
            feats = [f for f in data.get("features", []) if f.get("geometry") and f.get("properties", {}).get("prod_type")]
            out["hydro_alerts"] = {"type": "FeatureCollection", "features": feats}
    except Exception:
        pass

    # Official WPC Days 1-5 ERO (NOAA MapServer layers 0..4) for side-by-side comparison
    ero_days: Dict[str, Any] = {str(d): {"type": "FeatureCollection", "features": []} for d in range(1, 6)}
    if out["ero_day1"].get("features"):
        ero_days["1"] = out["ero_day1"]

    def _pull_wpc_ero_day(day_num: int):
        lyr = day_num - 1
        u = f"https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer/{lyr}/query"
        try:
            r = _resilient_gis_get(
                u,
                params={"where": "1=1", "outFields": "outlook,valid_time,issue_time,start_time,end_time", "outSR": "4326", "f": "geojson", "t": int(time.time())},
                headers=HEADERS,
                timeout=HTTP_TIMEOUT,
            )
            if r.ok:
                gj = r.json()
                if isinstance(gj, dict) and isinstance(gj.get("features"), list):
                    return day_num, gj
        except Exception:
            pass
        return day_num, None

    with ThreadPoolExecutor(max_workers=5) as ex:
        for dnum, gj in ex.map(_pull_wpc_ero_day, range(1, 6)):
            if gj is not None:
                ero_days[str(dnum)] = gj
    out["ero_days"] = ero_days
    if not out["ero_day1"].get("features") and ero_days["1"].get("features"):
        out["ero_day1"] = ero_days["1"]

    return out


def list_benchmark_files() -> List[Dict[str, Any]]:
    if not BENCHMARK_DIR.exists():
        return []
    out = []
    for fp in BENCHMARK_DIR.glob("mpd_benchmark_*.geojson"):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            meta = data.get("metadata", {})
            end_u = str(meta.get("end_utc", ""))
            start_u = str(meta.get("start_utc", ""))
            cnt = int(meta.get("mpd_count", len(data.get("features", []))))
            out.append({
                "file": fp.name,
                "tag": meta.get("tag", fp.stem.replace("mpd_benchmark_", "")),
                "mpd_count": cnt,
                "start_utc": start_u,
                "end_utc": end_u,
                "_is_full": 1 if "full" in fp.name.lower() else 0,
            })
        except Exception:
            continue
    out.sort(key=lambda x: (x["end_utc"][:10], x["_is_full"], x["mpd_count"]), reverse=True)
    for item in out:
        item.pop("_is_full", None)
    return out


# ---------------------------------------------------------------------------
# Hourly 12-Member (6-HRRR + 6-RRFS) TLE Recommender State & Background Worker
# ---------------------------------------------------------------------------
_TLE_LOCK = threading.Lock()
_TLE_STATE: Dict[str, Any] = {
    "data": None,
    "running": False,
    "last_error": None,
    "last_loaded_ts": 0.0,
}


import os as _os_web

LOCAL_STATE_DIR = Path(__file__).resolve().parent / "grib_cache" / "local_state"
_IS_CI_WEB = _os_web.environ.get("GITHUB_ACTIONS", "").lower() == "true"


def _local_wn3_ready() -> bool:
    try:
        import wn3_engine as _w3e
        return bool(_w3e.wn3_available())
    except Exception:
        return False


def _load_tle_from_disk() -> Optional[Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    for fp in (LOCAL_STATE_DIR / "tle_recommender_latest.json", BENCHMARK_DIR / "tle_recommender_latest.json"):
        if fp.exists():
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("windows"):
                    cands.append(d)
            except Exception:
                pass
    if not cands:
        return None
    cands.sort(
        key=lambda d: (
            str(d.get("base_hour_utc") or ""),
            1 if (d.get("feeds") or {}).get("wn3_active") else 0,
            str(d.get("generated_utc") or ""),
        ),
        reverse=True,
    )
    return cands[0]


def _run_tle_refresh_worker(reason: str = "manual") -> None:
    import sys
    import time as _time
    with _TLE_LOCK:
        if _TLE_STATE["running"]:
            return
        _TLE_STATE["running"] = True
        _TLE_STATE["last_error"] = None
    try:
        import tle_qpf_engine as tqe
        suite_lbl = "15-member HRRR+RRFS+WN3" if _local_wn3_ready() else "12-member HRRR+RRFS"
        print(f"[TLE] Starting {suite_lbl} scan ({reason})...")
        payload = tqe.run_tle_recommender(verbose=True, mw_mod=sys.modules[__name__])
        with _TLE_LOCK:
            _TLE_STATE["data"] = payload
            _TLE_STATE["last_loaded_ts"] = _time.time()
            _TLE_STATE["last_error"] = None
    except Exception as exc:
        print(f"[TLE] Refresh error: {exc}")
        with _TLE_LOCK:
            _TLE_STATE["last_error"] = str(exc)
    finally:
        with _TLE_LOCK:
            _TLE_STATE["running"] = False


def get_tle_recommender_state(trigger_refresh: bool = False) -> Dict[str, Any]:
    import time as _time
    with _TLE_LOCK:
        disk = _load_tle_from_disk()
        if disk is not None:
            cur = _TLE_STATE["data"]
            if cur is None or (
                str(disk.get("base_hour_utc") or ""),
                1 if (disk.get("feeds") or {}).get("wn3_active") else 0,
                str(disk.get("generated_utc") or ""),
            ) > (
                str(cur.get("base_hour_utc") or ""),
                1 if (cur.get("feeds") or {}).get("wn3_active") else 0,
                str(cur.get("generated_utc") or ""),
            ):
                _TLE_STATE["data"] = disk
                _TLE_STATE["last_loaded_ts"] = _time.time()
        running = _TLE_STATE["running"]
        data = _TLE_STATE["data"]
        err = _TLE_STATE["last_error"]

    if trigger_refresh and not running:
        threading.Thread(target=_run_tle_refresh_worker, args=("manual",), daemon=True).start()
        running = True
    elif data is None and not running:
        threading.Thread(target=_run_tle_refresh_worker, args=("startup_missing",), daemon=True).start()
        running = True

    return {
        "running": running,
        "last_error": err,
        "payload": data,
    }


def start_tle_hourly_scheduler() -> None:
    """Loads cached TLE JSON immediately, auto-upgrades 12m CI snapshots to 15m WN3 locally, and refreshes hourly."""
    import time as _time
    from datetime import timezone as _tz
    disk = _load_tle_from_disk()
    stale = True
    needs_wn3_upgrade = False
    if disk is not None:
        with _TLE_LOCK:
            _TLE_STATE["data"] = disk
            _TLE_STATE["last_loaded_ts"] = _time.time()
        try:
            gen_dt = datetime.strptime(disk["generated_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_tz.utc)
            age_min = (datetime.now(_tz.utc) - gen_dt).total_seconds() / 60.0
            now_bh = datetime.now(_tz.utc).replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00Z")
            stale = (age_min >= 55.0) or (str(disk.get("base_hour_utc") or "") != now_bh and datetime.now(_tz.utc).minute >= 5)
            has_wn3 = bool((disk.get("feeds") or {}).get("wn3_active"))
            needs_wn3_upgrade = (not has_wn3) and _local_wn3_ready()
            print(f"[TLE] Loaded cached scan ({age_min:.1f} min old; wn3={has_wn3}; stale={stale}; upgrade_wn3={needs_wn3_upgrade}).")
        except Exception:
            stale = True

    def _loop():
        if stale or needs_wn3_upgrade:
            why = "startup_wn3_upgrade" if (needs_wn3_upgrade and not stale) else "startup_stale"
            _run_tle_refresh_worker(why)
        while True:
            _time.sleep(3600)
            _run_tle_refresh_worker("hourly_auto")

    threading.Thread(target=_loop, daemon=True).start()


def load_benchmark_geojson(filename: str) -> Dict[str, Any]:
    if not re.fullmatch(r"mpd_benchmark_[A-Za-z0-9_.-]+\.geojson", filename):
        raise ValueError("Invalid benchmark filename")
    fp = BENCHMARK_DIR / filename
    if not fp.exists():
        raise FileNotFoundError(f"Benchmark not found: {filename}")
    return json.loads(fp.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Embedded WPC-Styled Web Dashboard
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<!-- EARLY_GH_PAGES_ROUTER_START -->
<script>
(function() {
  const isStatic = Boolean(
    window.__STATIC_MODE__ ||
    window.__IS_STATIC_MODE__ ||
    location.hostname.endsWith("github.io") ||
    location.protocol === "file:"
  );
  if (!isStatic || window.__EARLY_STATIC_FETCH__) return;
  window.__EARLY_STATIC_FETCH__ = true;
  window.__STATIC_MODE__ = true;
  window.__IS_STATIC_MODE__ = true;

  // Hide manual Refresh / Verify Now buttons on GitHub Pages only (kept intact on local server)
  const st = document.createElement("style");
  st.id = "gh-pages-hide-manual-btns";
  st.textContent = "#tleRefreshBtn, #eroRefreshBtn, .gh-static-hidden { display: none !important; }";
  (document.head || document.documentElement).appendChild(st);

  function hideStaticManualButtons(root) {
    const scope = root || document;
    scope.querySelectorAll("button").forEach(function(btn) {
      const id = btn.id || "";
      const raw = (btn.textContent || "").replace(/\s+/g, " ").trim();
      const clean = raw.replace(/^[^A-Za-z0-9]+|[^A-Za-z0-9]+$/g, "").trim();
      if (
        id === "tleRefreshBtn" ||
        id === "eroRefreshBtn" ||
        /^(Refresh(\s+(TLE|ERO|Now|Live|Data))?|Verify\s+Now)$/i.test(clean)
      ) {
        btn.classList.add("gh-static-hidden");
        btn.style.setProperty("display", "none", "important");
      }
      const oc = btn.getAttribute("onclick") || "";
      if (
        !btn.dataset.localOnlyApplied && (
          id === "drawBtn" ||
          oc.includes("evaluateLatLon") ||
          oc.includes("toggleDrawMode") ||
          oc.includes("evaluateCurrent") ||
          oc.includes("runMlWhatIf") ||
          oc.includes("applyUfvsPreset")
        )
      ) {
        btn.dataset.localOnlyApplied = "1";
        btn.disabled = true;
        btn.setAttribute("aria-disabled", "true");
        btn.style.opacity = "0.42";
        btn.style.cursor = "not-allowed";
        btn.style.filter = "grayscale(0.35)";
        btn.title = "Local Server Only ? run python metwatch_web.py for interactive evaluation & What-If tools.";
      }
    });

    const ll = document.getElementById("latlonInput");
    if (ll && !ll.dataset.localOnlyApplied) {
      ll.dataset.localOnlyApplied = "1";
      ll.disabled = true;
      ll.style.opacity = "0.48";
      ll.style.cursor = "not-allowed";
      ll.placeholder = "Local Server Only ? run python metwatch_web.py to evaluate custom LAT...LON polygons.";
      ll.title = "Local Server Only ? GitHub Pages serves static snapshots only.";
      const card = ll.closest(".card");
      const h2 = card ? card.querySelector("h2") : null;
      if (h2 && !h2.querySelector(".gh-local-only-pill")) {
        const badge = document.createElement("span");
        badge.className = "gh-local-only-pill";
        badge.textContent = "Local Server Only";
        badge.style.cssText = "float:right;font-size:9px;font-weight:700;padding:1px 6px;border-radius:4px;background:rgba(255,212,59,0.14);border:1px solid rgba(255,212,59,0.42);color:#ffd43b;letter-spacing:0.3px;text-transform:uppercase;";
        h2.appendChild(badge);
      }
    }

    ["mlP1", "mlP3", "mlTot", "mlF1", "mlDur", "mlPre"].forEach(function(iid) {
      const inp = document.getElementById(iid);
      if (inp && !inp.dataset.localOnlyApplied) {
        inp.dataset.localOnlyApplied = "1";
        inp.disabled = true;
        inp.style.opacity = "0.45";
        inp.style.cursor = "not-allowed";
        inp.title = "Local Server Only ? interactive What-If scoring requires python metwatch_web.py.";
      }
    });
  }
  window.__applyStaticLocalOnlyUI = hideStaticManualButtons;

  const rawFetch = window.fetch.bind(window);

  function resolveStaticSpec(urlStr) {
    let p = String(urlStr || "").split("?")[0];
    try {
      if (p.startsWith("http://") || p.startsWith("https://")) {
        const u = new URL(p);
        if (u.origin !== location.origin) return null;
        p = u.pathname;
      }
    } catch (_e) {}

    if (p.includes("/api/tle_verification")) {
      return { path: "./data/tle_verification_summary.json", wrapState: false };
    }
    if (p.includes("/api/ml_drift")) {
      return { path: "./data/ml_drift_summary.json", wrapState: false };
    }
    if (p.includes("/api/tle")) {
      return { path: "./data/tle_latest.json", wrapState: true };
    }
    if (p.includes("/api/ai_ero")) {
      return { path: "./data/ai_ero_latest.json", wrapState: true };
    }
    if (p.includes("/api/live_layers")) {
      return { path: "./data/live_layers_snapshot.json", wrapState: false };
    }
    const bmSub = p.indexOf("/api/benchmarks/");
    if (bmSub !== -1) {
      return { path: "./data/benchmarks/" + p.slice(bmSub + "/api/benchmarks/".length), wrapState: false };
    }
    if (p.endsWith("/api/benchmarks")) {
      return { path: "./data/benchmarks_index.json", wrapState: false };
    }
    return null;
  }

  window.fetch = async function(input, init) {
    const urlStr = typeof input === "string" ? input : (input && input.url ? input.url : "");
    const spec = resolveStaticSpec(urlStr);
    if (!spec) {
      if (urlStr.includes("/api/evaluate") || urlStr.includes("/api/ml_predict")) {
        return new Response(JSON.stringify({
          error: "Interactive polygon evaluation & ML What-If require the local Python server (metwatch_web.py)."
        }), { status: 400, headers: { "Content-Type": "application/json" } });
      }
      return rawFetch(input, init);
    }

    const sep = spec.path.includes("?") ? "&" : "?";
    const resp = await rawFetch(spec.path + sep + "_ts=" + Date.now(), { cache: "no-store" });
    const ctype = (resp.headers && resp.headers.get("content-type")) || "";
    if (!resp.ok || ctype.includes("text/html")) {
      return new Response(JSON.stringify({
        error: "Snapshot not found (" + resp.status + "): " + spec.path,
        running: false,
        static_snapshot: true,
        payload: null,
        features: []
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (!spec.wrapState) return resp;
    const data = await resp.json();
    const wrapped = (data && Object.prototype.hasOwnProperty.call(data, "payload"))
      ? data
      : { running: false, static_snapshot: true, payload: data };
    return new Response(JSON.stringify(wrapped), {
      status: 200,
      headers: { "Content-Type": "application/json" }
    });
  };

  document.addEventListener("DOMContentLoaded", function() {
    const pill = document.getElementById("runtimeModePill");
    if (pill) {
      pill.textContent = "GH PAGES SNAPSHOT";
      pill.className = "mode-pill static";
    }
    hideStaticManualButtons(document);
    if (typeof MutationObserver !== "undefined" && document.body) {
      new MutationObserver(function(muts) {
        for (let i = 0; i < muts.length; i++) {
          const added = muts[i].addedNodes;
          for (let j = 0; j < added.length; j++) {
            const n = added[j];
            if (n && n.nodeType === 1) {
              if (n.tagName === "BUTTON") {
                hideStaticManualButtons(n.parentNode || document);
              } else if (n.querySelector && n.querySelector("button")) {
                hideStaticManualButtons(n);
              }
            }
          }
        }
      }).observe(document.body, { childList: true, subtree: true });
    }
  });
})();
</script>
<!-- EARLY_GH_PAGES_ROUTER_END -->
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>WPC MetWatch AI Flash Flood Co-Pilot</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Arial, "Segoe UI", sans-serif; background: #0b1117; color: #eef5fb; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 395px; background: #101720; border-right: 1px solid rgba(111,211,255,0.22); display: flex; flex-direction: column; padding: 12px; overflow-y: auto; gap: 10px; z-index: 1000; }
  #map { flex: 1; position: relative; background: #25282b; }
  .map-title {
    position: absolute; top: 10px; left: 50%; transform: translateX(-50%); z-index: 1000;
    background: rgba(8, 15, 22, 0.90); color: #f5fbff; padding: 6px 14px; border-radius: 6px;
    border: 1px solid rgba(111, 211, 255, 0.35); font-size: 13.5px; letter-spacing: 0.2px;
    pointer-events: none; white-space: nowrap; box-shadow: 0 3px 12px rgba(0,0,0,0.45);
  }
  .brand-kicker { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #6fd3ff; }
  h1 { font-size: 16px; margin: 2px 0 0; color: #f5fbff; }
  .sub { font-size: 11px; color: #96adbe; margin-top: 2px; }
  .card { background: rgba(15, 25, 36, 0.92); border: 1px solid rgba(127, 215, 255, 0.18); border-radius: 7px; padding: 10px; }
  .card h2 { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.07em; color: #7fd7ff; margin: 0 0 8px 0; }
  textarea { width: 100%; height: 58px; background: #09111a; color: #eef5fb; border: 1px solid rgba(127,215,255,0.28); border-radius: 5px; padding: 7px; font-family: Consolas, monospace; font-size: 11.5px; resize: vertical; }
  select, input[type="date"], input[type="text"] {
    width: 100%; background: #09111a; color: #eef5fb; border: 1px solid rgba(127,215,255,0.28);
    border-radius: 5px; padding: 5px 7px; font-size: 11.5px;
  }
  input[type="date"]::-webkit-calendar-picker-indicator { filter: invert(0.85); }
  .row { display: flex; gap: 6px; margin-top: 6px; flex-wrap: wrap; align-items: center; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 6px; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; text-align: center; }
  .grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; text-align: center; margin-top: 6px; }
  button { background: #1c7c54; color: #fff; border: 1px solid rgba(255,255,255,0.15); border-radius: 5px; padding: 6px 10px; font-size: 11.5px; font-weight: 700; cursor: pointer; }
  button:hover { filter: brightness(1.12); }
  button.sec { background: #192635; border: 1px solid rgba(127,215,255,0.28); color: #dcebf7; }
  button.warn { background: #b56c00; }
  .metric { background: #09111a; border: 1px solid rgba(255,255,255,0.08); border-radius: 5px; padding: 6px 4px; }
  .metric .lbl { font-size: 9px; color: #91a6b6; font-weight: 700; }
  .metric .val { font-size: 15px; font-weight: 800; color: #7fd7ff; margin-top: 2px; }
  .metric .subv { font-size: 9px; color: #8ea5b6; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700; }
  .b-emg { background: #5a005a; color: #ff80ff; border: 1px solid #ff00ff; }
  .b-con { background: #5e1414; color: #ff8080; border: 1px solid #ff2222; }
  .b-base { background: #573300; color: #ffc266; border: 1px solid #ff9800; }
  .b-none { background: #263238; color: #b0bec5; border: 1px solid #78909c; }
  .b-ok { background: #184a2c; color: #7ee787; }
  .b-pend { background: #4a3510; color: #ffd666; }
  .b-alert { background: #5e1a20; color: #ff8585; }
  .kv { font-size: 11px; display: flex; justify-content: space-between; padding: 3.5px 0; border-bottom: 1px solid rgba(255,255,255,0.06); gap: 8px; }
  .kv:last-child { border-bottom: none; }
  .toggle-list { display: grid; grid-template-columns: 1fr 1fr; gap: 5px 8px; font-size: 11px; }
  .toggle-list label { display: flex; align-items: center; gap: 6px; cursor: pointer; color: #d8e7f2; }
  .toggle-list input { accent-color: #6fd3ff; margin: 0; }
  .tier-dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; flex-shrink: 0; }
  #status { font-size: 10.5px; color: #9fb8ca; margin-top: 5px; }
  .scar-item { font-size: 11px; padding: 2px 0; color: #ffbe6b; }
  .tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }
  .tab-btn { background: #162230; border: 1px solid rgba(127,215,255,0.28); color: #9fc2d9; padding: 7px 8px; font-size: 11.5px; font-weight: 700; border-radius: 5px; cursor: pointer; }
  .tab-btn.active { background: #1e4b6e; color: #fff; border-color: #6fd3ff; }

  .ws-tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin-top: 8px; }
  .tab-btn { font-weight: 700; letter-spacing: 0.02em; transition: all 0.15s ease; }
  .tab-btn.active { box-shadow: 0 0 0 1px rgba(111,211,255,0.45), 0 3px 10px rgba(0,0,0,0.35); }
  .mode-pill { display:inline-flex; align-items:center; gap:5px; font-size:9.5px; font-weight:700; padding:2px 7px; border-radius:999px; letter-spacing:0.05em; text-transform:uppercase; }
  .mode-pill.live { background:rgba(46,160,67,0.2); color:#6ee787; border:1px solid rgba(46,160,67,0.45); }
  .mode-pill.static { background:rgba(227,179,65,0.18); color:#f2cc60; border:1px solid rgba(227,179,65,0.45); }
  .verif-jump-bar { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:8px; padding:6px 8px; background:rgba(9,17,26,0.85); border:1px solid rgba(111,211,255,0.25); border-radius:6px; cursor:pointer; font-size:10.5px; color:#b8dff5; }
  .verif-jump-bar:hover { border-color:#6fd3ff; background:rgba(22,42,62,0.9); }
  .ero-day-strip { display:grid; grid-template-columns:repeat(5, 1fr); gap:5px; margin-top:6px; }
  .ero-day-btn { display:flex; flex-direction:column; align-items:center; gap:2px; padding:6px 3px; background:#0d1722; border:1px solid rgba(127,215,255,0.22); border-radius:6px; color:#c8dcea; cursor:pointer; font-size:10px; }
  .ero-day-btn:hover { border-color:#6fd3ff; background:#152536; }
  .ero-day-btn.active { background:#183a56; border-color:#6fd3ff; color:#fff; box-shadow:0 0 0 1px rgba(111,211,255,0.4); }
  .ero-day-btn .d-lbl { font-weight:800; font-size:10.5px; }
  .ero-day-btn .d-dt { font-size:8.5px; color:#8fb2cc; }
  .ero-tier-pill { display:inline-block; padding:1px 6px; border-radius:999px; font-size:8.5px; font-weight:800; letter-spacing:0.04em; }
  .tier-NONE { background:#1e2a36; color:#8da3b5; }
  .tier-MRGL { background:rgba(46,160,67,0.28); color:#7ee787; border:1px solid #2ea043; }
  .tier-SLGT { background:rgba(227,179,65,0.25); color:#f7d469; border:1px solid #e3b341; }
  .tier-MDT  { background:rgba(248,81,73,0.26); color:#ff8b85; border:1px solid #f85149; }
  .tier-HIGH { background:rgba(255,77,255,0.25); color:#ff9cff; border:1px solid #ff4dff; }
  .ero-peak-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-top:6px; }
  .ero-peak-box { background:#09111a; border:1px solid rgba(255,255,255,0.09); border-radius:6px; padding:6px 7px; cursor:pointer; transition:border-color 0.15s; }
  .ero-peak-box:hover { border-color:#6fd3ff; }
  .ero-peak-box .pk-m { font-size:9px; color:#8fb2cc; font-weight:700; text-transform:uppercase; }
  .ero-peak-box .pk-v { font-size:15px; font-weight:800; color:#7fd7ff; margin-top:1px; }
  .ero-peak-box .pk-c { font-size:9px; color:#7e98ac; }
  .ero-corridor { background:#0a131d; border:1px solid rgba(127,215,255,0.2); border-left:3px solid #6fd3ff; border-radius:6px; padding:8px 9px; margin-top:7px; cursor:pointer; }
  .ero-corridor:hover { border-color:#6fd3ff; background:#101e2d; }
  .ero-flag { display:inline-block; padding:2px 6px; border-radius:4px; font-size:9px; font-weight:800; margin-right:4px; margin-top:4px; }
  .ero-flag.upside { background:rgba(255,140,0,0.22); color:#ffbe6b; border:1px solid rgba(255,153,0,0.55); }
  .ero-flag.disp   { background:rgba(163,113,247,0.22); color:#d2b4ff; border:1px solid rgba(163,113,247,0.55); }
  .ero-q-row { display:grid; grid-template-columns:76px 1fr; gap:6px; align-items:center; font-size:10px; margin-top:4px; }
  .ero-bar-bg { height:7px; background:#162331; border-radius:999px; overflow:hidden; }
  .ero-bar-fg { height:100%; border-radius:999px; }

  .leg-row { display:flex; align-items:center; gap:5px; cursor:pointer; user-select:none; padding:1px 0; }
  .leg-row:hover { color:#ffffff; }
  .leg-row input[type="checkbox"] { margin:0; width:12px; height:12px; accent-color:#6fd3ff; cursor:pointer; }
  .leg-row.off { opacity:0.45; }

  .ero-cbar-wrap { margin-top:6px; padding-top:5px; border-top:1px solid rgba(255,255,255,0.12); }
  .ero-cbar-grid { display:grid; grid-template-columns:repeat(5, 1fr); gap:2px; margin-top:4px; }
  .ero-cbar-cell { display:flex; flex-direction:column; align-items:center; gap:2px; }
  .ero-cbar-sw { width:100%; height:8px; border-radius:2px; border:1px solid rgba(255,255,255,0.18); }
  .ero-cbar-lbl { font-size:8.5px; color:#c8dcea; font-weight:700; line-height:1.1; white-space:nowrap; }

  .tier-SUB { background:rgba(56,139,253,0.22); color:#79c0ff; border:1px solid #388bfd; }
  .mpd-pill { display:inline-block; padding:1px 5px; border-radius:4px; font-size:8px; font-weight:800; letter-spacing:0.03em; margin-top:2px; }
  .mpd-QUIET { background:#18232e; color:#7f96a8; }
  .mpd-MONITOR { background:rgba(46,160,67,0.25); color:#7ee787; border:1px solid rgba(46,160,67,0.55); }
  .mpd-LIKELY_MPD { background:rgba(240,136,62,0.26); color:#ffa657; border:1px solid rgba(240,136,62,0.65); }
  .mpd-MULTI_MPD { background:rgba(248,81,73,0.28); color:#ff8b85; border:1px solid rgba(248,81,73,0.7); }
  
  .shift-badge { display:inline-block; margin-top:4px; padding:2px 7px; border-radius:4px; font-size:9.5px; font-weight:800; letter-spacing:0.04em; background:rgba(111,211,255,0.16); color:#7fd7ff; border:1px solid rgba(111,211,255,0.45); }

  .ero-desk-grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:5px; margin-top:7px; text-align:center; }




  .replay-list { max-height: 210px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; margin-top: 6px; }
  .replay-item { background: #09111a; border: 1px solid rgba(255,255,255,0.08); border-left: 3.5px solid #78909c; border-radius: 4px; padding: 5px 8px; cursor: pointer; font-size: 11px; }
  .replay-item:hover { background: #142230; }
  .replay-item.selected { background: #1b3146; border-color: rgba(111,211,255,0.55); }
  .replay-item.emg { border-left-color: #ff00ff; }
  .replay-item.con { border-left-color: #ff2222; }
  .replay-item.base { border-left-color: #ff9800; }
  .replay-item.none { border-left-color: #78909c; }
  .mode-banner { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 6px 8px; border-radius: 5px; background: rgba(255, 193, 7, 0.10); border: 1px solid rgba(255, 193, 7, 0.35); font-size: 11px; color: #ffe082; }
  .mode-banner label { display: flex; align-items: center; gap: 6px; cursor: pointer; font-weight: 700; }
  .mode-banner input { accent-color: #ffd54f; margin: 0; }
  .ufvs-domain-tooltip {
    padding: 4px 7px; border: 1px solid rgba(111,211,255,0.75); border-radius: 4px;
    background: rgba(8,23,35,0.94); color: #f5fbff; font-size: 10px; font-weight: 800; white-space: nowrap;
  }
  .leaflet-popup-pane { z-index: 7000 !important; }
  .leaflet-tooltip-pane { z-index: 6500 !important; }
  .cursor-box {
    background: rgba(8, 15, 22, 0.90); color: #e8f5ff; padding: 4px 9px;
    border: 1px solid rgba(111,211,255,0.32); border-radius: 5px; font: 11px Consolas, monospace;
  }
  .legend-box {
    background: rgba(8, 15, 22, 0.92); color: #eef5fb; padding: 8px 10px; border-radius: 6px;
    border: 1px solid rgba(111,211,255,0.30); font-size: 10.5px; line-height: 1.55; min-width: 185px;
  }
  .sw { display: inline-block; width: 13px; height: 10px; margin-right: 6px; vertical-align: middle; border: 1px solid rgba(255,255,255,0.45); }
  .fld-lbl { font-size: 9.5px; color: #91a6b6; display: block; margin-bottom: 2px; font-weight: 700; text-transform: uppercase; }

.grid3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.grid3 > div { min-width: 0; }
.card input[type="number"] {
  width: 100%;
  min-width: 0;
  box-sizing: border-box;
  background: #0b1622;
  color: #e8f2fa;
  border: 1px solid #2b445e;
  border-radius: 4px;
  padding: 4px 6px;
  font-size: 12px;
}

.draw-mode .leaflet-interactive,
.draw-mode .leaflet-marker-icon {
  pointer-events: none !important;
}

/* --- Hourly TLE Recommender & Decluttered Replay Styles --- */
.tle-win-tabs { display:flex; gap:5px; margin:6px 0; }
.tle-win-btn { flex:1; padding:5px 6px; font-size:11px; font-weight:700; border-radius:4px; border:1px solid rgba(111,211,255,0.28); background:#0c1826; color:#9fb8ca; cursor:pointer; }
.tle-win-btn.active { background:#123452; color:#ffffff; border-color:#4fc3f7; box-shadow:0 0 0 1px rgba(79,195,247,0.35); }
.tle-cand { background:#09131e; border:1px solid rgba(255,255,255,0.11); border-left:3px solid #4fc3f7; border-radius:5px; padding:7px 8px; margin-top:7px; }
.tle-cand.tier-ISSUE_HIGH { border-left-color:#ff33cc; background:#150d1c; }
.tle-cand.tier-LIKELY_MOD { border-left-color:#ff9800; background:#17130c; }
.tle-cand-hdr { display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:4px; }
.tle-pill { font-size:9.5px; font-weight:800; padding:2px 6px; border-radius:3px; letter-spacing:0.3px; }
.tle-pill.ISSUE_HIGH { background:#ff2288; color:#fff; }
.tle-pill.LIKELY_MOD { background:#ff9800; color:#111; }
.tle-pill.MONITOR_LOW { background:#23415a; color:#b8e6ff; }
.tle-status-tag { font-size:9.5px; font-weight:700; color:#ffd666; }
.tle-mini-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; margin:5px 0; }
.tle-mini-box { background:#060c14; border:1px solid rgba(255,255,255,0.07); border-radius:4px; padding:4px 5px; text-align:center; }
.tle-mini-box .l { font-size:9px; color:#8ba6bc; }
.tle-mini-box .v { font-size:12.5px; font-weight:800; color:#eef7ff; }
.tle-mini-box .s { font-size:9px; color:#7ea0b8; }
.tle-meta-line { font-size:10.5px; color:#b5cadb; line-height:1.35; margin:3px 0; }
.tle-mem-tbl { width:100%; border-collapse:collapse; font-size:9.8px; margin-top:4px; }
.tle-mem-tbl th, .tle-mem-tbl td { padding:2px 4px; border-bottom:1px solid rgba(255,255,255,0.06); text-align:right; }
.tle-mem-tbl th:first-child, .tle-mem-tbl td:first-child { text-align:left; }
details.adv-drawer { margin-top:8px; border:1px solid rgba(255,255,255,0.1); border-radius:5px; background:#09111a; padding:6px 8px; }
details.adv-drawer > summary { cursor:pointer; font-size:11px; font-weight:700; color:#8fd3ff; list-style:none; display:flex; justify-content:space-between; align-items:center; }
details.adv-drawer > summary::-webkit-details-marker { display:none; }
.adv-badge { font-size:9.5px; padding:1px 6px; border-radius:9px; background:#1c3247; color:#bfe6ff; font-weight:700; }
.adv-badge.hot { background:#ff9800; color:#111; }

.tle-flags { display:flex; flex-wrap:wrap; gap:4px; margin:4px 0 2px 0; }
.tle-flag { font-size:9.3px; font-weight:700; padding:2px 6px; border-radius:3px; border:1px solid rgba(255,255,255,0.12); background:#0c1a28; color:#b9d4e8; }
.tle-flag.hot { background:#3a1220; border-color:#ff4d88; color:#ff9ec0; }
.tle-flag.warm { background:#2e1f0a; border-color:#ff9800; color:#ffd180; }
.tle-flag.cool { background:#0c2638; border-color:#38bdf8; color:#bae6fd; }
.tle-flag.mute { background:#0d1620; border-color:rgba(255,255,255,0.1); color:#8fa8bc; }

.verif-drawer { margin-top:8px; padding-top:6px; border-top:1px solid rgba(255,255,255,0.08); }
.verif-drawer summary { cursor:pointer; font-size:10.5px; font-weight:700; color:#8fd3ff; display:flex; justify-content:space-between; align-items:center; }
.verif-tbl { width:100%; border-collapse:collapse; margin-top:6px; font-size:9.5px; }
.verif-tbl th, .verif-tbl td { padding:3px 4px; border-bottom:1px solid rgba(255,255,255,0.07); text-align:left; }
.verif-tbl th { color:#8fa8bc; font-weight:600; }
.v-hit { color:#34d399; font-weight:700; }
.v-miss { color:#f87171; font-weight:700; }
#mpdDraftBox { width:100%; min-height:220px; margin-top:6px; background:#07111b; color:#d8ecf8; border:1px solid #23415c; border-radius:4px; padding:7px; font-family:Consolas,monospace; font-size:10.2px; line-height:1.35; resize:vertical; display:none; box-sizing:border-box; }
</style>
</head>
<body>
  <div id="sidebar">
    <div>
      <div class="brand-kicker">NOAA WPC MetWatch Pilot</div>
      <h1>AI Flash Flood Co-Pilot</h1>
      <div class="sub">Platform-Independent Web Prototype (WPC Dark Reference)</div>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-top:4px;"><div id="status" style="margin:0;">Syncing live national feeds...</div><span id="runtimeModePill" class="mode-pill live">LIVE</span></div>
      <div class="tabs">
        <button class="tab-btn active" id="tabBtnLive" onclick="switchTab('live')">0&ndash;12h MPD</button>
        <button class="tab-btn" id="tabBtnEro" onclick="switchTab('ero')">Days 1&ndash;5 ERO</button>
        <button class="tab-btn" id="tabBtnReplay" onclick="switchTab('replay')">Verif &amp; Replay</button>
      </div>
    </div>

    <!-- ================= LIVE METWATCH TAB ================= -->
    <div id="tab-live" style="display:flex;flex-direction:column;gap:10px;">
      <div class="card" style="border-color:rgba(79,195,247,0.38);">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <h2 style="margin:0;">0. Hourly TLE MPD Recommender</h2>
          <button class="sec" id="tleRefreshBtn" style="flex:0 0 auto;padding:3px 8px;font-size:10.5px;" onclick="refreshTleRecommender(true)">Refresh TLE</button>
        </div>
        <div id="tleFeedMeta" style="font-size:10px;color:#8fb2cc;margin-top:4px;">Loading 6-HRRR + 6-RRFS TLE + WPC FFG + MRMS...</div>
        <div class="tle-win-tabs">
          <button class="tle-win-btn active" id="tleBtn06" onclick="selectTleWindow('ACT_NOW_0_6H')">0&ndash;6 hr Act Now</button>
          <button class="tle-win-btn" id="tleBtn612" onclick="selectTleWindow('PRE_STAGE_6_12H')">6&ndash;12 hr Pre-Stage</button>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:10.5px;color:#b8d0e0;margin-bottom:2px;">
          <label style="display:flex;align-items:center;gap:5px;cursor:pointer;">
            <input type="checkbox" id="chk-tleOverlay" checked onchange="renderTleOnMap()" style="margin:0;accent-color:#4fc3f7;" />
            Show TLE Heatmap &amp; Candidates
          </label>
          <span id="tleValidSpan" style="color:#6fd3ff;font-weight:700;">--</span>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:10px;color:#b8d0e0;margin-bottom:3px;">
          <label style="display:flex;align-items:center;gap:5px;cursor:pointer;">
            <input type="checkbox" id="chk-lcOverlay" checked onchange="renderTleOnMap()" style="margin:0;accent-color:#ffca28;" />
            LightningCast v2 Contours (GOES ABI+MRMS)
          </label>
          <span id="lcMetaSpan" style="color:#ffd54f;font-weight:700;">--</span>
        </div>
        <div id="lcTierLegendBox" style="margin:3px 0 5px 0;padding:4px 6px;background:#071019;border:1px solid rgba(255,202,40,0.18);border-radius:4px;font-size:9.6px;color:#b8d4ea;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px;">
            <span><b style="color:#ffe082;">LightningCast v2 (60-min CI):</b></span>
            <span style="color:#7fa6c4;font-size:9px;">ABI Parallax-Aligned</span>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <span><span style="display:inline-block;width:12px;border-top:1.6px dashed #fff176;vertical-align:3px;margin-right:3px;"></span>10%</span>
            <span><span style="display:inline-block;width:12px;border-top:2px solid #ffca28;vertical-align:3px;margin-right:3px;"></span>30%</span>
            <span><span style="display:inline-block;width:12px;border-top:2.2px solid #ff6d00;vertical-align:3px;margin-right:3px;"></span>50%</span>
            <span><span style="display:inline-block;width:12px;border-top:2.5px solid #ff1744;vertical-align:3px;margin-right:3px;"></span>70%</span>
            <span><span style="display:inline-block;width:12px;border-top:2.8px solid #e040fb;vertical-align:3px;margin-right:3px;"></span>90%</span>
          </div>
        </div>
        <div style="margin:5px 0 4px 0;padding:5px 6px;background:#071019;border:1px solid rgba(255,255,255,0.08);border-radius:4px;font-size:9.8px;color:#9fb8ca;">
          <div style="margin-bottom:3px;"><b style="color:#d4ecff;">Map Shading:</b> % of TLE members &ge;75% FFG (&ge;0.5&quot;) or heavy rain (3h&ge;1.5&quot; / 6h&ge;2.25&quot;)</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <span><span style="display:inline-block;width:9px;height:9px;background:#ffd54f;border-radius:2px;vertical-align:-1px;margin-right:3px;"></span>20&ndash;34%</span>
            <span><span style="display:inline-block;width:9px;height:9px;background:#ff9100;border-radius:2px;vertical-align:-1px;margin-right:3px;"></span>35&ndash;54%</span>
            <span><span style="display:inline-block;width:9px;height:9px;background:#ff2e2e;border-radius:2px;vertical-align:-1px;margin-right:3px;"></span>55&ndash;74%</span>
            <span><span style="display:inline-block;width:9px;height:9px;background:#ff17b8;border-radius:2px;vertical-align:-1px;margin-right:3px;"></span>&ge;75%</span>
          </div>
        </div>
        <div id="tleQueueBox" style="font-size:11px;color:#9fb8ca;margin-top:4px;">Scanning CONUS...</div>
        <div class="verif-jump-bar" onclick="switchTab('replay')" title="Open full FF.W Verification Scorecard & Missed FFW Ledger"><span id="tleVerifMiniBadge">FF.W Calibration Ledger: syncing...</span><span style="color:#6fd3ff;font-weight:700;">Open &rarr;</span></div>
        <div id="mlDriftMiniBadge" style="margin-top:6px;padding:5px 8px;border-radius:6px;background:rgba(15,28,42,0.72);border:1px solid rgba(143,168,188,0.22);font-size:10px;color:#b8d0e2;" title="Rolling 30-day passive ML flywheel calibration & drift monitor">30d ML Drift: syncing...</div>
      </div>
      <div class="card">
        <h2>1. Candidate MPD Polygon</h2>
        <textarea id="latlonInput" placeholder="Paste WPC LAT...LON string here..."></textarea>
        <div class="row">
          <button onclick="evaluateLatLon()">Evaluate LAT...LON</button>
          <button class="sec" id="drawBtn" onclick="toggleDrawMode()">Sketch on Map</button>
          <button class="sec" onclick="clearEvaluation()">Clear</button>
        </div>
        <div id="drawHint" style="font-size:10.5px; color:#ffd666; margin-top:6px; display:none;">
          Click 3+ vertices on the map, then click <b>Finish &amp; Evaluate</b>.
        </div>
      </div>

      <div class="card">
        <h2>2. NWS RFC Gridded FFG (Min / Mean)</h2>
        <div class="grid3">
          <div class="metric"><div class="lbl">1-HR FFG</div><div class="val" id="ffg1">--</div><div class="subv" id="ffg1m">mean --</div></div>
          <div class="metric"><div class="lbl">3-HR FFG</div><div class="val" id="ffg3">--</div><div class="subv" id="ffg3m">mean --</div></div>
          <div class="metric"><div class="lbl">6-HR FFG</div><div class="val" id="ffg6">--</div><div class="subv" id="ffg6m">mean --</div></div>
        </div>
        <div class="kv" style="margin-top:6px;"><span>FFG Valid / Samples</span><strong id="ffgMetaVal">--</strong></div>
      </div>

      <div class="card" style="padding:8px 10px;">
        <details id="wn3Details">
          <summary style="cursor:pointer;list-style:none;display:flex;justify-content:space-between;align-items:center;font-size:11.5px;font-weight:700;color:#8fd3ff;letter-spacing:0.3px;">
            <span>3. WEATHERNEXT 3 AI QPF (0&ndash;6 HR)</span>
            <span id="wn3StatusPill" class="adv-badge">PENDING</span>
          </summary>
          <div id="wn3Box" style="font-size:11.5px;margin-top:7px;">Click <b>Evaluate</b> to check WeatherNext 3.</div>
          <div class="row" style="margin-top:6px;">
            <button class="sec" onclick="evaluateCurrent(true)" id="wn3RecheckBtn">Refresh WN3 QPF</button>
          </div>
        </details>
      </div>

      <div class="card">
        <h2>4. Stage 2 ML 3-Tier Risk (2016&ndash;2026 Prod)</h2>
        <div class="grid3">
          <div class="metric">
            <div class="lbl">P(ANY FFW)</div>
            <div class="val" id="mlAnyVal">--</div>
            <div class="subv" id="mlAnySub">@37%</div>
          </div>
          <div class="metric">
            <div class="lbl">P(CON+FFE)</div>
            <div class="val" id="mlConVal">--</div>
            <div class="subv" id="mlConSub">@37%</div>
          </div>
          <div class="metric">
            <div class="lbl">P(FFE)</div>
            <div class="val" id="mlFfeVal">--</div>
            <div class="subv" id="mlFfeSub">@14%</div>
          </div>
        </div>
        <div class="kv" style="margin-top:6px;"><span>Input Source</span><strong id="mlSrcVal" style="color:#6fd3ff;">--</strong></div>
        <div class="kv"><span>Live FFW / Active MPD</span><strong id="mlActFfwVal">--</strong></div>
        <div class="kv"><span>Area / ETOPO5 Relief</span><strong id="mlTopoVal">--</strong></div>
        <div class="kv"><span>CPC 1d / 7d / API</span><strong id="mlCpcVal">--</strong></div>
        <div class="kv" style="align-items:flex-start;gap:8px;margin-top:3px;"><span>Top ML Drivers</span><div id="mlDriversVal" style="text-align:right;font-size:10.5px;line-height:1.4;color:#cbd5e1;">--</div></div>
        <div style="margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.08);">
          <span class="fld-lbl">Interactive What-If QPF (0.1&deg; Scale)</span>
          <div class="grid3" style="margin-top:4px;">
            <div><span class="fld-lbl">1-Hr Peak"</span><input type="number" id="mlP1" step="0.1" min="0" value="0.9" onchange="runMlWhatIf()" /></div>
            <div><span class="fld-lbl">3-Hr Peak"</span><input type="number" id="mlP3" step="0.1" min="0" value="1.6" onchange="runMlWhatIf()" /></div>
            <div><span class="fld-lbl">Total Max"</span><input type="number" id="mlTot" step="0.1" min="0" value="2.0" onchange="runMlWhatIf()" /></div>
          </div>
          <div class="grid3" style="margin-top:4px;">
            <div><span class="fld-lbl">Area &ge;1"%</span><input type="number" id="mlF1" step="5" min="0" max="100" value="35" onchange="runMlWhatIf()" /></div>
            <div><span class="fld-lbl">Dur (hr)</span><input type="number" id="mlDur" step="0.5" min="1" max="12" value="5" onchange="runMlWhatIf()" /></div>
            <div><span class="fld-lbl">Active FFW</span><input type="number" id="mlPre" step="1" min="0" max="20" value="0" onchange="runMlWhatIf()" /></div>
          </div>
          <div class="row" style="margin-top:6px;">
            <button onclick="runMlWhatIf()">Score QPF</button>
            <button class="sec" onclick="applyUfvsPreset('BASE')">Base</button>
            <button class="sec" onclick="applyUfvsPreset('CONSIDERABLE')">Consid</button>
            <button class="sec" onclick="applyUfvsPreset('EMERGENCY')">FFE</button>
          </div>
        </div>
      </div>
      <div class="card">
        <h2>5. Polygon Context, UFVS Ladder &amp; Scars</h2>
        <div class="kv"><span>UFVS Domain (Season)</span><strong id="ufvsDomVal" style="color:#6fd3ff;">--</strong></div>
        <div class="kv"><span>Centroid (Lat, Lon)</span><strong id="centroidVal">--</strong></div>
        <div style="margin:6px 0 4px 0;">
          <span class="fld-lbl" id="ufvsLadHdr">UFVS 3-Hr 0.1&deg; Rainfall Ladder (2021&ndash;2026 IBW Medians)</span>
          <div class="grid4" style="margin-top:4px;">
            <div class="metric"><div class="lbl" style="color:#b0bec5;">NONE</div><div class="val" style="color:#90a4ae;font-size:12px;" id="uLadNone">--</div></div>
            <div class="metric"><div class="lbl" style="color:#ffc266;">BASE</div><div class="val" style="color:#ff9800;font-size:12px;" id="uLadBase">--</div></div>
            <div class="metric"><div class="lbl" style="color:#ff8080;">CONSID</div><div class="val" style="color:#ff2222;font-size:12px;" id="uLadCon">--</div></div>
            <div class="metric"><div class="lbl" style="color:#ff80ff;">FFE</div><div class="val" style="color:#ff00ff;font-size:12px;" id="uLadFfe">--</div></div>
          </div>
        </div>
        <div class="kv"><span>Optimal 3-Hr CSI (Any / Con+)</span><strong id="uThreshVal">--</strong></div>
        <div class="kv"><span>Active Day 1 ERO</span><strong id="eroVal">--</strong></div>
        <div class="kv"><span>NIFC Burn Scars (&ge;500 ac)</span><strong id="scarCountVal">--</strong></div>
        <div id="scarList" style="margin-top:4px;"></div>
        <div style="margin-top:8px;padding-top:7px;border-top:1px solid rgba(255,255,255,0.08);">
          <div class="row">
            <button onclick="generateMpdDraft()" style="font-size:10.5px;">Threat &amp; Tag Brief</button>
            <button class="sec" id="copyMpdBtn" onclick="copyMpdDraft()" style="font-size:10.5px;display:none;">Copy</button>
            <button class="sec" id="clearMpdBtn" onclick="clearMpdDraft()" style="font-size:10.5px;display:none;">Hide</button>
          </div>
          <textarea id="mpdDraftBox" readonly></textarea>
        </div>
      </div>

      <div class="card">
        <h2>6. Live Meteorological &amp; Hazard Layers</h2>
        <div class="toggle-list">
          <label><input type="checkbox" id="chk-radar" checked onchange="setLiveLayerPref('radar', this.checked)"> NEXRAD Radar</label>
          <label><input type="checkbox" id="chk-mrms1h" onchange="setLiveLayerPref('mrms1h', this.checked)"> MRMS 1-Hr QPE</label>
          <label><input type="checkbox" id="chk-mrms24h" onchange="setLiveLayerPref('mrms24h', this.checked)"> MRMS 24-Hr QPE</label>
          <label><input type="checkbox" id="chk-ero" checked onchange="setLiveLayerPref('ero', this.checked)"> Day 1 ERO</label>
          <label><input type="checkbox" id="chk-activeMpd" checked onchange="setLiveLayerPref('activeMpd', this.checked)"> Active MPDs</label>
          <label><input type="checkbox" id="chk-warnings" checked onchange="setLiveLayerPref('warnings', this.checked)"> Hydro Alerts</label>
          <label><input type="checkbox" id="chk-watches" checked onchange="setLiveLayerPref('watches', this.checked)"> Hydro Watches</label>
          <label><input type="checkbox" id="chk-scars" onchange="syncScarsVisibility()"> NIFC Burn Scars</label>
        </div>
        <div style="margin-top:8px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.08);">
          <div class="kv"><span>Active WPC MPDs</span><strong id="mpdCount">--</strong></div>
          <div class="kv"><span>Active Hydro Warnings/Adv</span><strong id="ffwCount">--</strong></div>
          <div class="kv"><span>Last Refresh (UTC)</span><strong id="lastRef">--</strong></div>
          <div class="row"><button class="sec" onclick="refreshLiveLayers()">Refresh Live Feeds</button></div>
        </div>
      </div>
    </div><!-- /tab-live -->

    <!-- ================= CASE-STUDY REPLAY TAB ================= -->
    <div id="tab-ero" style="display:none;flex-direction:column;gap:10px;">
      <div class="card" style="border-color:rgba(111,211,255,0.42);">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
          <h2 style="margin:0;">Days 1&ndash;5 Bias-Aware AI ERO (82-Mem)</h2>
          <button class="sec" id="eroRefreshBtn" style="flex:0 0 auto;padding:3px 8px;font-size:10.5px;" onclick="refreshAiEro(true)">Refresh</button>
        </div>
        <div id="eroCycleMeta" style="font-size:10px;color:#8fb2cc;margin-top:5px;line-height:1.45;">Loading 51m EC-AIFS-ENS + 31m NOAA AIGEFS...</div>
        <div style="font-size:9.5px;color:#9cb8cc;margin-top:4px;padding:4px 6px;background:#09111a;border-radius:5px;border:1px solid rgba(127,215,255,0.16);">
          <b>Calibration:</b> EC-AIFS/AIFS-ENS anchors spatial corridor geometry; NOAA AIGFS/AIGEFS boosts upper-tail QPF amplitude inside confirmed corridors.
        </div>
        <div class="ero-day-strip" id="eroDayStrip"></div>
      </div>

      <div class="card">
        <div style="display:flex;align-items:center;justify-content:space-between;">
          <h2 style="margin:0;">Selected Window: <span id="eroWinTitle" style="color:#fff;">Day 1</span></h2>
          <span id="eroWinValid" style="font-size:10px;color:#6fd3ff;font-weight:700;">--</span>
        </div>
        <div class="ero-desk-grid" id="eroDeskSummary">
          <div class="metric"><div class="lbl">ERO 1ST-GUESS</div><div class="val" id="eroSumProb">--</div><div class="subv" id="eroSumTier">--</div></div>
          <div class="metric"><div class="lbl">FFW PROXY</div><div class="val" id="eroSumFfw">--</div><div class="subv" id="eroSum6h">6h p75 --</div></div>
          <div class="metric"><div class="lbl">MPD NEED</div><div class="val" id="eroSumMpd">--</div><div class="subv" id="eroSumMpdTier">--</div></div>
        </div>
        <div class="row" style="margin-top:8px;justify-content:space-between;">
          <label style="font-size:10.5px;color:#d8eaf7;display:flex;align-items:center;gap:4px;">
            <input type="checkbox" id="chk-eroPolys" checked onchange="renderAiEroOnMap()" style="margin:0;accent-color:#6fd3ff;"> ERO Contours
          </label>
          <label style="font-size:10.5px;color:#d8eaf7;display:flex;align-items:center;gap:4px;">
            <input type="checkbox" id="chk-eroHeat" checked onchange="renderAiEroOnMap()" style="margin:0;accent-color:#6fd3ff;"> Smooth Shading
          </label>
          <label style="font-size:10.5px;color:#d8eaf7;display:flex;align-items:center;gap:4px;">
            <input type="checkbox" id="chk-eroPeaks" checked onchange="renderAiEroOnMap()" style="margin:0;accent-color:#6fd3ff;"> Peak Pins
          </label>
        </div>
        <div class="grid2" style="margin-top:7px;">
          <div>
            <div style="font-size:9.5px;color:#8fb2cc;margin-bottom:2px;">Heatmap Metric</div>
            <select id="eroMetricSel" onchange="renderAiEroOnMap();updateLegend();">
              <option value="score" selected>ERO First-Guess (40km FFG Prob %)</option>
              <option value="ffw_prob">FFW Proxy Prob (6h Rate + Urban %)</option>
              <option value="mpd_need">MPD Need Score (0&ndash;100 Desk Index)</option>
              <option value="p2">Calibrated Prob &ge; 2.0&quot; (%)</option>
              <option value="aifs_p75">EC-AIFS-ENS p75 QPF (in)</option>
              <option value="aigefs_p75">NOAA AIGEFS p75 QPF (in)</option>
          <option value="wn3_p75">WeatherNext 3 Liquid p75 (24h QPF)</option>
            </select>
          </div>
          <div>
            <div style="font-size:9.5px;color:#8fb2cc;margin-bottom:2px;">Opacity: <span id="eroOpLbl">55%</span></div>
            <input type="range" id="eroOpacity" min="15" max="90" value="55" oninput="document.getElementById('eroOpLbl').textContent=this.value+'%';renderAiEroOnMap();" style="width:100%;accent-color:#6fd3ff;margin-top:5px;">
          </div>
        </div>
      </div>

      <div class="card">
        <h2>CONUS Land-Masked 24-hr Peak QPF (Click to Zoom)</h2>
        <div class="ero-peak-grid" id="eroPeakGrid"></div>
      </div>

      <div class="card">
        <h2>Bias-Aware Focus Corridors (<span id="eroCorrCount">0</span>)</h2>
        <div id="eroCorridorsList" style="font-size:11px;color:#8fb2cc;">Loading focus corridors...</div>
      </div>

      <div class="card">
        <h2>Optional Background Overlays (ERO View)</h2>
        <div style="font-size:9.5px;color:#8fb2cc;margin-bottom:5px;">All 0&ndash;12h operational layers are hidden by default in Days 1&ndash;5 ERO mode. Toggle any reference overlay below:</div>
        <div class="toggle-list">
          <label><input type="checkbox" id="chk-eroBgWpcEro" onchange="setEroBgPref('ero', this.checked)"> Official WPC ERO (D1&ndash;D5)</label>
          <label><input type="checkbox" id="chk-eroBgMpd" onchange="setEroBgPref('activeMpd', this.checked)"> Active WPC MPDs</label>
          <label><input type="checkbox" id="chk-eroBgWarn" onchange="setEroBgPref('warnings', this.checked)"> Active FFWs / Flood Alerts</label>
          <label><input type="checkbox" id="chk-eroBgWatch" onchange="setEroBgPref('watches', this.checked)"> Flood Watches</label>
          <label><input type="checkbox" id="chk-eroBgRadar" onchange="setEroBgPref('radar', this.checked)"> NEXRAD Radar</label>
          <label><input type="checkbox" id="chk-eroBgMrms24" onchange="setEroBgPref('mrms24h', this.checked)"> MRMS 24-Hr QPE</label>
          <label><input type="checkbox" id="chk-eroBgScars" onchange="setEroBgPref('scars', this.checked)"> NIFC Burn Scars</label>
        </div>
      </div>
    </div>

    <div id="tab-replay" style="display:none;flex-direction:column;gap:10px;">
      <div class="card" id="verifWorkspaceCard" style="border-color:rgba(110,231,135,0.38);">
        <h2>Live TLE Verification &amp; Calibration Ledger</h2>
        <details class="verif-drawer" id="tleVerifDrawer" open>
          <summary><span id="tleVerifSummary">FF.W Verification Scorecard (loading...)</span></summary>
          <div style="margin-top:6px;">
            <div class="grid3">
              <div class="metric"><div class="lbl">REC+LIK HIT</div><div class="val" id="vHitAny" style="font-size:14px;">--</div><div class="subv" id="vCompSub">0 done</div></div>
              <div class="metric"><div class="lbl">CONUS FFW POD</div><div class="val" id="vHitCon" style="font-size:14px;">--</div><div class="subv" id="vPendSub">0 FFW</div></div>
              <div class="metric"><div class="lbl">BRIER (ANY)</div><div class="val" id="vBrier" style="font-size:14px;">--</div><div class="subv" id="vScansSub">0 scans</div></div>
            </div>
            <div id="vTierStrip" style="font-size:9.5px;color:#b8d0e2;margin-top:5px;line-height:1.35;"></div>
            <div id="vDriftStrip" style="font-size:9.5px;color:#9fc5de;margin-top:4px;line-height:1.35;"></div>
            <div class="row" style="margin-top:4px;justify-content:space-between;align-items:center;">
              <span id="vCheckedMeta" style="font-size:9.5px;color:#8fa8bc;">IEM FF.W archive</span>
              <button class="sec" id="vRefreshBtn" style="padding:3px 7px;font-size:10px;" onclick="refreshTleVerification(true)">Verify Now</button>
            </div>
            <div id="vTableBox" style="max-height:165px;overflow-y:auto;"></div>
            <div id="vMissedBox" style="margin-top:6px;"></div>
          </div>
        </details>
      </div>

      <div class="mode-banner">
        <label><input type="checkbox" id="pauseLiveChk" checked onchange="syncLiveVisibility()"> Pause &amp; Hide Live MetWatch</label>
        <span id="liveStateTag" style="font-size:10px;opacity:0.9;">LIVE OFF</span>
      </div>

      <div class="card">
        <h2>1. Case-Study Archive</h2>
        <span class="fld-lbl">Year / Benchmark Archive</span>
        <select id="benchSelect" onchange="loadSelectedBenchmark()"><option value="">Scanning benchmark_results/...</option></select>

        <div class="grid2" style="margin-top:6px;">
          <div>
            <span class="fld-lbl">Search MPD #</span>
            <div style="display:flex;gap:3px;">
              <input type="text" id="mpdSearch" placeholder="e.g. 1600" style="flex:1;min-width:0;" oninput="handleMpdSearch(false)" onkeydown="if(event.key==='Enter'){event.preventDefault();handleMpdSearch(true);}" />
              <button class="sec" style="flex:0 0 auto;padding:4px 7px;" onclick="handleMpdSearch(true)">Go</button>
              <button class="sec" style="flex:0 0 auto;padding:4px 6px;" title="Clear search" onclick="clearMpdSearch()">&times;</button>
            </div>
          </div>
          <div>
            <span class="fld-lbl">UFVS Domain</span>
            <select id="ufvsFilter" onchange="renderReplayLayer()">
              <option value="ALL">All Domains</option>
              <option value="West Coast">West Coast</option>
              <option value="Southwest">Southwest</option>
              <option value="Interior Mountain West">Interior Mtn West</option>
              <option value="Northern Plains">Northern Plains</option>
              <option value="Southern Plains">Southern Plains</option>
              <option value="Southeast">Southeast</option>
              <option value="Northeast">Northeast</option>
              <option value="Other / OCONUS">Other / OCONUS</option>
            </select>
          </div>
        </div>

        <div style="margin-top:7px;">
          <span class="fld-lbl">FFW Verification Tiers</span>
          <div class="toggle-list" style="margin-top:4px;">
            <label><input type="checkbox" id="tier-emg" checked onchange="renderReplayLayer()"><span class="tier-dot" style="background:#ff00ff;"></span> FFE</label>
            <label><input type="checkbox" id="tier-con" checked onchange="renderReplayLayer()"><span class="tier-dot" style="background:#ff2222;"></span> Considerable</label>
            <label><input type="checkbox" id="tier-base" checked onchange="renderReplayLayer()"><span class="tier-dot" style="background:#ff9800;"></span> Base FFW</label>
            <label><input type="checkbox" id="tier-none" checked onchange="renderReplayLayer()"><span class="tier-dot" style="background:#78909c;"></span> No FFW</label>
          </div>
        </div>

        <details class="adv-drawer" id="advReplayDetails">
          <summary>
            <span>Advanced Filters &amp; ML Audit</span>
            <span class="adv-badge" id="advFilterBadge">0 active</span>
          </summary>

          <div style="margin-top:7px;">
            <span class="fld-lbl">Stage 2 ML Hindcast (Obs PARDIG &middot; LOYO)</span>
            <select id="mlFilter" onchange="renderReplayLayer()">
              <option value="ALL">All Stage 2 ML Scores</option>
              <option value="ANY_ALERT">ML Any-FFW Alert (&ge;37%)</option>
              <option value="CON_ALERT">ML High-Impact Con+FFE (&ge;37%)</option>
              <option value="FFE_ALERT">ML FFE Risk Alert (&ge;14%)</option>
              <option value="FFE_EXTREME">ML Extreme FFE Risk (&ge;20%)</option>
              <option value="ML_MISS_HIGH">Audit: Obs Con+/FFE Missed by ML (&lt;37%)</option>
              <option value="ML_FA_HIGH">Audit: ML High-Impact False Alarm (&ge;37%)</option>
            </select>
          </div>

          <div class="grid2" style="margin-top:6px;">
            <div>
              <span class="fld-lbl">From Date (UTC)</span>
              <input type="date" id="dateFrom" onchange="renderReplayLayer()" />
            </div>
            <div>
              <span class="fld-lbl">To Date (UTC)</span>
              <input type="date" id="dateTo" onchange="renderReplayLayer()" />
            </div>
          </div>

          <div class="grid2" style="margin-top:6px;">
            <div>
              <span class="fld-lbl">Season / Tag</span>
              <select id="seasonTagFilter" onchange="renderReplayLayer()">
                <option value="ALL">All Seasons &amp; Tags</option>
                <option value="WARM">Warm (May&ndash;Sep)</option>
                <option value="COOL">Cool (Oct&ndash;Apr)</option>
                <option value="LIKELY">Tag: LIKELY</option>
                <option value="POSSIBLE">Tag: POSSIBLE</option>
              </select>
            </div>
            <div>
              <span class="fld-lbl">Event Role</span>
              <select id="roleFilter" onchange="renderReplayLayer()">
                <option value="ALL">All Roles</option>
                <option value="PROACTIVE_INITIAL">Proactive Initial</option>
                <option value="REACTIVE_LATE">Reactive Late</option>
                <option value="ONGOING_FOLLOWUP">Follow-Up</option>
                <option value="HAS_EXT">FFW EXT (&gt;0)</option>
                <option value="HAS_UPG">FFS Upgrade (&gt;0)</option>
              </select>
            </div>
          </div>

          <div style="margin-top:6px;">
            <span class="fld-lbl">Fill Opacity: <span id="opacVal">16%</span></span>
            <input type="range" id="replayOpacity" min="0" max="50" step="2" value="16" style="width:100%;" oninput="updateReplayOpacity(this.value)" />
          </div>

          <div class="row" style="margin-top:6px;">
            <label style="font-size:11px;display:flex;align-items:center;gap:5px;cursor:pointer;color:#ffd666;font-weight:700;">
              <input type="checkbox" id="focusOnlyChk" onchange="renderReplayLayer()" style="accent-color:#ffd666;margin:0;" /> Show Selected MPD Only
            </label>
          </div>
        </details>

        <div class="row" style="margin-top:8px;">
          <button class="sec" onclick="stepReplay(-1)">&larr; Prev</button>
          <button class="sec" onclick="stepReplay(1)">Next &rarr;</button>
          <button class="sec" onclick="resetReplayFilters()">Reset All</button>
          <button class="sec" onclick="loadBenchmarkList()">Reload</button>
        </div>
      </div>

      <div class="card">
        <h2>2. Filtered Summary</h2>
        <div class="grid3">
          <div class="metric"><div class="lbl">MPDs</div><div class="val" id="repCount">--</div><div class="subv" id="repLikely">likely --</div></div>
          <div class="metric"><div class="lbl">FFW HIT %</div><div class="val" id="repHit">--</div><div class="subv" id="repFfwTot">0 FFWs</div></div>
          <div class="metric"><div class="lbl">PEAK 3-HR</div><div class="val" id="repPeak3">--</div><div class="subv" id="repAvg3">avg --</div></div>
        </div>
        <div class="grid4">
          <div class="metric"><div class="lbl" style="color:#ff80ff;">FFE MPDs</div><div class="val" style="color:#ff00ff;font-size:13px;" id="cntEmg">0</div></div>
          <div class="metric"><div class="lbl" style="color:#ff8080;">CONSID</div><div class="val" style="color:#ff2222;font-size:13px;" id="cntCon">0</div></div>
          <div class="metric"><div class="lbl" style="color:#ffc266;">BASE</div><div class="val" style="color:#ff9800;font-size:13px;" id="cntBase">0</div></div>
          <div class="metric"><div class="lbl" style="color:#b0bec5;">ZERO</div><div class="val" style="color:#90a4ae;font-size:13px;" id="cntNone">0</div></div>
        </div>
        <div id="repV5Bar" style="margin-top:6px;font-size:10.5px;color:#9fb8ca;display:flex;justify-content:space-between;background:#09111a;padding:5px 7px;border-radius:4px;border:1px solid rgba(255,255,255,0.06);">
          <span id="repRolesLbl">Init -- | Late -- | Fup --</span>
          <span id="repLeadLbl" style="color:#6fd3ff;font-weight:700;">Init Lead: --</span>
        </div>
      </div>

      <div class="card">
        <h2>3. Selected MPD Scorecard</h2>
        <div id="repDetail" style="font-size:11.5px;color:#9fb8ca;">Click an MPD polygon on the map or list below.</div>
      </div>

      <div class="card">
        <h2>4. Filtered MPDs (<span id="listCountLbl">0</span>)</h2>
        <div id="replayList" class="replay-list"></div>
      </div>
    </div><!-- /tab-replay -->

    <!-- ================= SHARED BASEMAP & GEOGRAPHY ================= -->
    <div class="card">
      <h2>Map Cartography &amp; Reference (Shared)</h2>
      <select id="basemapSelect" onchange="switchBasemap(this.value)">
        <option value="wpc-dark" selected>WPC Dark Reference (Default)</option>
        <option value="esri-dark">Esri Dark Gray</option>
        <option value="black-canvas">WPC Black Canvas</option>
        <option value="esri-light">Esri Light Gray</option>
        <option value="usgs-topo">USGS Topographic</option>
        <option value="esri-imagery">Esri World Imagery (Satellite)</option>
        <option value="osm">OpenStreetMap</option>
      </select>
      <div class="toggle-list" style="margin-top:8px;">
        <label><input type="checkbox" checked onchange="toggleRefLayer('cities', this.checked)"> Major Cities</label>
        <label><input type="checkbox" checked onchange="toggleRefLayer('states', this.checked)"> State Names</label>
        <label><input type="checkbox" onchange="toggleRefLayer('counties', this.checked)"> Counties (z&ge;5)</label>
        <label><input type="checkbox" onchange="toggleRefLayer('urban', this.checked)"> Urban Areas (z&ge;5)</label>
        <label><input type="checkbox" onchange="toggleRefLayer('ufvs', this.checked)"> UFVS Domains</label>
      </div>
    </div>
  </div>

  <div id="map">
    <div class="map-title" id="mapTitle"><strong>WPC MetWatch — AI Flash Flood Decision Support (LIVE)</strong></div>
  </div>

<script>
const map = L.map("map", {
  zoomControl: true,
  zoomDelta: 1,
  zoomSnap: 0.5,
  wheelPxPerZoomLevel: 60,
  center: [39.8283, -98.5795],
  zoom: 5
});

// Strict operational Z-index panes (including 4-tier Replay Z-order: FFE > Considerable > Base > None)
[
  ["wpcDarkBase", 180, true],
  ["mapReferenceBase", 230, true],
  ["watches", 410, false],
  ["ero", 420, false],
  ["mpd", 430, false],
  ["candidateMpd", 432, false],
  ["replayNone", 435, false],
  ["replayBase", 436, false],
  ["replayConsid", 437, false],
  ["replayEmerg", 438, false],
  ["replayHi", 439, false],
  ["warnings", 450, false],
  ["floodWarnings", 451, false],
  ["flashFloodWarnings", 452, false],
  ["mapReference", 575, true],
  ["ufvsDomains", 590, false],
  ["labels", 600, true]
].forEach(([name, z, noPtr]) => {
  map.createPane(name);
  map.getPane(name).style.zIndex = z;
  if (noPtr) map.getPane(name).style.pointerEvents = "none";
});

// --- WPC DARK REFERENCE CARTOGRAPHY ---
const WPC_DARK_COUNTRIES_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_admin_0_countries.geojson";
const WPC_DARK_PLACES_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_populated_places_simple.geojson";
const TIGER_CURRENT_URL = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Current/MapServer";

function isUSFeature(f) {
  const p = f?.properties || {};
  return p.ADM0_A3 === "USA" || p.SOV_A3 === "US1" || p.ADMIN === "United States of America";
}

const wpcDarkCountryPolys = L.geoJSON(null, {
  pane: "wpcDarkBase",
  interactive: false,
  style: f => ({
    color: isUSFeature(f) ? "#5e6670" : "#4a5058",
    weight: isUSFeature(f) ? 0.85 : 0.7,
    opacity: 0.82,
    fillColor: isUSFeature(f) ? "#050608" : "#17191c",
    fillOpacity: 1.0
  })
});
const wpcDarkReferenceBase = L.layerGroup([wpcDarkCountryPolys]);
const blackCanvasBase = L.layerGroup();

const esriDarkBase = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", { maxNativeZoom: 16, maxZoom: 19, attribution: "&copy; Esri" });
const esriDarkLabels = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { pane: "labels", maxNativeZoom: 16, maxZoom: 19 });
const esriLightBase = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", { maxNativeZoom: 16, maxZoom: 19, attribution: "&copy; Esri" });
const esriLightLabels = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { pane: "labels", maxNativeZoom: 16, maxZoom: 19 });
const usgsTopo = L.tileLayer("https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}", { maxNativeZoom: 16, maxZoom: 20, attribution: "USGS The National Map" });
const esriImagery = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", { maxZoom: 19, attribution: "Tiles &copy; Esri" });
const osmBase = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "&copy; OpenStreetMap" });

const BASEMAPS = {
  "wpc-dark": { layer: wpcDarkReferenceBase, border: "white", bg: "#25282b", ref: null },
  "esri-dark": { layer: esriDarkBase, border: "white", bg: "", ref: esriDarkLabels },
  "black-canvas": { layer: blackCanvasBase, border: "white", bg: "#050608", ref: null },
  "esri-light": { layer: esriLightBase, border: "black", bg: "", ref: esriLightLabels },
  "usgs-topo": { layer: usgsTopo, border: "black", bg: "", ref: null },
  "esri-imagery": { layer: esriImagery, border: "white", bg: "", ref: null },
  "osm": { layer: osmBase, border: "black", bg: "", ref: null }
};

const whiteBorders = L.geoJSON(null, { style: { color: "rgba(255,255,255,0.80)", weight: 1.4, fillOpacity: 0 }, pane: "labels", interactive: false });
const blackBorders = L.geoJSON(null, { style: { color: "rgba(0,0,0,0.80)", weight: 1.4, fillOpacity: 0 }, pane: "labels", interactive: false });

fetch("https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json")
  .then(r => r.json()).then(d => { whiteBorders.addData(d); blackBorders.addData(d); }).catch(() => {});
fetch(WPC_DARK_COUNTRIES_URL)
  .then(r => r.json()).then(d => wpcDarkCountryPolys.addData(d)).catch(() => {});

function makeRefLabel(text, opts = {}) {
  const safe = String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const dot = opts.dot ? '<span style="font-size:10px;margin-right:3px;">&#8226;</span>' : "";
  return L.divIcon({
    className: "", iconSize: [140, 16], iconAnchor: [0, 8],
    html: `<div style="white-space:nowrap;pointer-events:none;color:${opts.color || "#cfd5db"};font:${opts.weight || 600} ${opts.size || "10.5px"}/1.05 Arial,sans-serif;text-transform:${opts.transform || "none"};letter-spacing:${opts.spacing || "0.02em"};text-shadow:-1px -1px 1px #050608,1px -1px 1px #050608,-1px 1px 1px #050608,1px 1px 1px #050608;opacity:0.92;">${dot}${safe}</div>`
  });
}

const citiesLayer = L.layerGroup().addTo(map);
const stateNamesLayer = L.layerGroup().addTo(map);
let cityFeatures = [], stateFeatures = [];

function refreshCities() {
  citiesLayer.clearLayers();
  if (!map.hasLayer(citiesLayer) || !cityFeatures.length) return;
  const z = map.getZoom();
  const minPop = z <= 4 ? 2000000 : z === 5 ? 750000 : z === 6 ? 250000 : z === 7 ? 100000 : 0;
  cityFeatures.forEach(f => {
    const p = f.properties || {}, c = f.geometry?.coordinates;
    if (!c || c.length < 2) return;
    const pop = Number(p.POP_MAX ?? p.pop_max ?? 0) || 0;
    const isCap = Boolean(Number(p.ADM0CAP ?? 0)) || Boolean(Number(p.WORLDCITY ?? 0));
    if (pop < minPop && !(isCap && z >= 4)) return;
    const name = p.NAMEPAR || p.NAME || p.NAMEASCII;
    if (!name) return;
    L.marker([c[1], c[0]], { pane: "labels", interactive: false, icon: makeRefLabel(name, { size: z >= 7 ? "11px" : "10px", weight: isCap ? 700 : 600, color: isCap ? "#f0f2f4" : "#c7cdd2", dot: true }) }).addTo(citiesLayer);
  });
}
function refreshStateNames() {
  stateNamesLayer.clearLayers();
  if (!map.hasLayer(stateNamesLayer) || !stateFeatures.length) return;
  const z = map.getZoom();
  stateFeatures.forEach(f => {
    const a = f.attributes || {};
    const lat = Number(a.CENTLAT), lon = Number(a.CENTLON);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    const label = z >= 7 ? (a.BASENAME || a.NAME || a.STUSAB) : (a.STUSAB || a.BASENAME);
    if (!label) return;
    L.marker([lat, lon], { pane: "labels", interactive: false, icon: makeRefLabel(label, { size: z >= 7 ? "11px" : "10px", weight: 700, color: "#eef1f4", transform: z >= 7 ? "none" : "uppercase", spacing: z >= 7 ? "0.01em" : "0.06em" }) }).addTo(stateNamesLayer);
  });
}
fetch(WPC_DARK_PLACES_URL).then(r => r.json()).then(d => { cityFeatures = d.features || []; refreshCities(); }).catch(() => {});
fetch(`${TIGER_CURRENT_URL}/80/query?where=1%3D1&outFields=STUSAB,BASENAME,NAME,CENTLAT,CENTLON&returnGeometry=false&f=json`)
  .then(r => r.json()).then(d => { stateFeatures = d.features || []; refreshStateNames(); }).catch(() => {});

function makeTigerViewportLayer(layerId, opts) {
  const g = L.geoJSON(null, { pane: opts.pane, interactive: false, style: opts.style });
  let ctrl = null, timer = null;
  const load = () => {
    if (!map.hasLayer(g)) return;
    const z = map.getZoom();
    if (z < opts.minZoom) { g.clearLayers(); return; }
    if (ctrl) ctrl.abort();
    ctrl = new AbortController();
    const b = map.getBounds().pad(0.08);
    const off = z <= 5 ? 0.05 : z === 6 ? 0.025 : z === 7 ? 0.0125 : 0.005;
    const url = `${TIGER_CURRENT_URL}/${layerId}/query?where=1%3D1&outFields=OBJECTID&returnGeometry=true&outSR=4326&f=geojson&geometry=${b.getWest()},${b.getSouth()},${b.getEast()},${b.getNorth()}&geometryType=esriGeometryEnvelope&inSR=4326&spatialRel=esriSpatialRelIntersects&maxAllowableOffset=${off}`;
    fetch(url, { signal: ctrl.signal }).then(r => r.json()).then(d => { if (map.hasLayer(g)) { g.clearLayers(); g.addData(d); } }).catch(() => {});
  };
  const queue = () => { clearTimeout(timer); timer = setTimeout(load, 140); };
  g.on("add", queue);
  map.on("moveend zoomend", queue);
  return g;
}
const countiesLayer = makeTigerViewportLayer(82, { pane: "mapReference", minZoom: 5, style: { color: "rgba(190,195,200,0.65)", weight: 0.75, opacity: 0.75, fillOpacity: 0 } });
const urbanLayer = makeTigerViewportLayer(88, { pane: "mapReferenceBase", minZoom: 5, style: { color: "rgba(130,205,230,0.75)", weight: 0.65, fillColor: "#4f9db8", fillOpacity: 0.30 } });

const UFVS_DOMAINS = [
  { label: "West Coast", west: -125.0, east: -117.0, south: 32.0, north: 49.0 },
  { label: "Southwest", west: -117.0, east: -104.0, south: 28.0, north: 42.0 },
  { label: "Interior Mountain West", west: -117.0, east: -104.0, south: 42.0, north: 49.0 },
  { label: "Northern Plains", west: -104.0, east: -85.0, south: 38.0, north: 49.0 },
  { label: "Southern Plains", west: -104.0, east: -90.0, south: 24.0, north: 38.0 },
  { label: "Southeast", west: -90.0, east: -75.0, south: 24.0, north: 38.0 },
  { label: "Northeast", west: -85.0, east: -66.0, south: 38.0, north: 49.0 }
];
const ufvsLayer = L.layerGroup(UFVS_DOMAINS.map(d =>
  L.rectangle([[d.south, d.west], [d.north, d.east]], { pane: "ufvsDomains", color: "#6fd3ff", weight: 1.5, opacity: 0.85, dashArray: "7 5", fill: false })
    .bindTooltip(d.label, { sticky: true, direction: "top", className: "ufvs-domain-tooltip" })
));

// --- LIVE OPERATIONAL LAYERS ---
const radarLayer = L.tileLayer.wms("https://mesonet.agron.iastate.edu/cgi-bin/wms/nexrad/n0q.cgi", { layers: "nexrad-n0q-900913", format: "image/png", transparent: true, opacity: 0.72, attribution: "IEM NEXRAD" });
const mrms1hLayer = L.tileLayer.wms("https://mesonet.agron.iastate.edu/cgi-bin/wms/us/mrms_nn.cgi", { layers: "mrms_p1h", format: "image/png", transparent: true, opacity: 0.68, attribution: "IEM / NCEP MRMS" });
const mrms24hLayer = L.tileLayer.wms("https://mesonet.agron.iastate.edu/cgi-bin/wms/us/mrms_nn.cgi", { layers: "mrms_p24h", format: "image/png", transparent: true, opacity: 0.68, attribution: "IEM / NCEP MRMS" });

const eroLayer = L.geoJSON(null, {
  pane: "ero",
  style: f => {
    const c = String(f.properties?.OUTLOOK || f.properties?.outlook || "").toUpperCase();
    const col = c.includes("HIGH") ? "#FF00FF" : (c.includes("MDT") || c.includes("MODERATE")) ? "#FF0000" : (c.includes("SLGT") || c.includes("SLIGHT")) ? "#FFFF00" : "#00ff00";
    return { color: col, weight: 2, fillOpacity: 0.15 };
  },
  onEachFeature: (f, l) => l.bindPopup(`<b>WPC Day 1 ERO</b><br/>Category: ${f.properties?.OUTLOOK || f.properties?.outlook || "Risk"}`)
});
const activeMpdLayer = L.geoJSON(null, {
  pane: "mpd",
  style: f => {
    const s = JSON.stringify(f.properties || {}).toUpperCase();
    const col = s.includes("LIKELY") ? "#C77DFF" : s.includes("POSSIBLE") ? "#0000FF" : "#ff00ff";
    return { color: col, weight: 3, dashArray: "5, 5", fillOpacity: 0.10 };
  },
  onEachFeature: (f, l) => {
    const p = f.properties || {};
    l.bindTooltip(`<b>Active MPD ${p.mpd_number || ""}</b><br/>${p.mpd_tag || ""}`, { sticky: true, direction: "top" });
  }
});

function alertColor(ev) {
  if (ev === "Flash Flood Warning") return "#ff2222";
  if (ev === "Flood Warning") return "#00c853";
  if (ev === "Flood Advisory") return "#90ee90";
  if (ev === "Flood Watch" || ev === "Flash Flood Watch") return "#2e8b57";
  return "#999";
}
const mkAlertLayer = pane => L.geoJSON(null, {
  pane,
  style: f => ({ color: alertColor(f.properties?.prod_type), weight: 2, opacity: 1, fillOpacity: 0.22 }),
  onEachFeature: (f, l) => {
    const p = f.properties || {};
    l.bindPopup(`<b>${p.prod_type || "Hydro Alert"}</b><br/>WFO ${p.wfo || "NWS"}<br/><small>Expires: ${p.expiration || ""}</small>`);
  }
});
const floodAdvLayer = mkAlertLayer("warnings");
const floodWarnLayer = mkAlertLayer("floodWarnings");
const ffwLayer = mkAlertLayer("flashFloodWarnings");
const warningsGroup = L.layerGroup([floodAdvLayer, floodWarnLayer, ffwLayer]);
const watchesLayer = mkAlertLayer("watches");

const candidateMpdLayer = L.geoJSON(null, { pane: "candidateMpd", style: { color: "#00e5ff", weight: 3, dashArray: "7,4", fillColor: "#00e5ff", fillOpacity: 0.12 } });
const scarLayer = L.geoJSON(null, {
  pane: "candidateMpd",
  style: { color: "#ff5b3a", weight: 2.2, fillColor: "#ff8a00", fillOpacity: 0.22 },
  onEachFeature: (f, l) => l.bindPopup(`<b>NIFC Burn Scar:</b> ${f.properties?.poly_IncidentName}<br/>Acres: ${Math.round(f.properties?.poly_GISAcres || 0).toLocaleString()}`)
});

const LIVE_LAYERS = {
  radar: radarLayer, mrms1h: mrms1hLayer, mrms24h: mrms24hLayer,
  ero: eroLayer, activeMpd: activeMpdLayer, warnings: warningsGroup, watches: watchesLayer,
  candidateMpd: candidateMpdLayer, scars: scarLayer
};
const livePrefs = { radar: true, mrms1h: false, mrms24h: false, ero: true, activeMpd: true, warnings: true, watches: true, candidateMpd: true, scars: true };

const REF_LAYERS = { cities: citiesLayer, states: stateNamesLayer, counties: countiesLayer, urban: urbanLayer, ufvs: ufvsLayer };

// Activate default basemap
let currentBaseKey = "wpc-dark";
wpcDarkReferenceBase.addTo(map);
whiteBorders.addTo(map);
map.getContainer().style.backgroundColor = "#25282b";

function switchBasemap(key) {
  const prev = BASEMAPS[currentBaseKey];
  if (prev) {
    if (map.hasLayer(prev.layer)) map.removeLayer(prev.layer);
    if (prev.ref && map.hasLayer(prev.ref)) map.removeLayer(prev.ref);
  }
  if (map.hasLayer(whiteBorders)) map.removeLayer(whiteBorders);
  if (map.hasLayer(blackBorders)) map.removeLayer(blackBorders);
  const next = BASEMAPS[key] || BASEMAPS["wpc-dark"];
  currentBaseKey = key;
  next.layer.addTo(map);
  if (next.ref) next.ref.addTo(map);
  map.getContainer().style.backgroundColor = next.bg || "";
  if (next.border === "white") whiteBorders.addTo(map);
  else if (next.border === "black") blackBorders.addTo(map);
}

function toggleRefLayer(key, on) {
  const lyr = REF_LAYERS[key];
  if (!lyr) return;
  if (on && !map.hasLayer(lyr)) { lyr.addTo(map); if (key === "cities") refreshCities(); if (key === "states") refreshStateNames(); }
  else if (!on && map.hasLayer(lyr)) map.removeLayer(lyr);
}

function setLiveLayerPref(key, on) {
  livePrefs[key] = on;
  syncLiveVisibility();
}

map.on("zoomend", () => { refreshCities(); refreshStateNames(); });

// Bottom-left Cursor Lat/Lon & Bottom-right Mode-Aware Legend
const coordCtrl = L.control({ position: "bottomleft" });
coordCtrl.onAdd = () => {
  const d = L.DomUtil.create("div", "cursor-box");
  d.id = "cursorCoords"; d.textContent = "Cursor: move over map";
  return d;
};
coordCtrl.addTo(map);
map.on("mousemove", e => {
  const el = document.getElementById("cursorCoords");
  if (el) el.textContent = `Lat ${e.latlng.lat.toFixed(3)}, Lon ${e.latlng.lng.toFixed(3)} | z${map.getZoom()}`;
});

let legendDiv = null;
const legCtrl = L.control({ position: "bottomright" });
legCtrl.onAdd = () => { legendDiv = L.DomUtil.create("div", "legend-box"); return legendDiv; };
legCtrl.addTo(map);

// Separate background overlay prefs for Days 1-5 ERO mode (all OFF by default for a clean map)
const eroBgPrefs = { radar: false, mrms1h: false, mrms24h: false, ero: false, activeMpd: false, warnings: false, watches: false, candidateMpd: false, scars: false };

function setEroBgPref(key, on) {
  eroBgPrefs[key] = Boolean(on);
  const idMap = {
    ero: "chk-eroBgWpcEro", activeMpd: "chk-eroBgMpd", warnings: "chk-eroBgWarn",
    watches: "chk-eroBgWatch", radar: "chk-eroBgRadar", mrms24h: "chk-eroBgMrms24", scars: "chk-eroBgScars"
  };
  const el = document.getElementById(idMap[key]);
  if (el) el.checked = Boolean(on);
  syncLiveVisibility();
}

function toggleKeyLiveLayer(key, on) {
  livePrefs[key] = Boolean(on);
  const idMap = {
    radar: "chk-radar", mrms1h: "chk-mrms1h", mrms24h: "chk-mrms24h",
    ero: "chk-ero", activeMpd: "chk-activeMpd", warnings: "chk-warnings",
    watches: "chk-watches", candidateMpd: "chk-candidateMpd", scars: "chk-scars"
  };
  const el = document.getElementById(idMap[key]);
  if (el) el.checked = Boolean(on);
  syncLiveVisibility();
}

function toggleKeyTle(on) {
  const el = document.getElementById("chk-tleOverlay");
  if (el) el.checked = Boolean(on);
  if (typeof renderTleOnMap === "function") renderTleOnMap();
  if (typeof renderOfficialWpcEroForDay === "function") renderOfficialWpcEroForDay();
  updateLegend();
}

function toggleKeyEroControl(chkId, on) {
  const el = document.getElementById(chkId);
  if (el) el.checked = Boolean(on);
  if (typeof renderAiEroOnMap === "function") renderAiEroOnMap();
  updateLegend();
}

function updateLegend() {
  if (!legendDiv) return;
  const lcChkEl = document.getElementById('chk-lcOverlay');
  const lcOn = lcChkEl ? lcChkEl.checked : true;
  if (activeTab === "replay") {
    legendDiv.innerHTML = `
      <div style="font-weight:700;color:#7fd7ff;margin-bottom:4px;">Case-Study Replay Key</div>
      <div><span class="sw" style="background:#ff00ff;"></span>Catastrophic FFW (FFE)</div>
      <div><span class="sw" style="background:#ff2222;"></span>Considerable FFW</div>
      <div><span class="sw" style="background:#ff9800;"></span>Base FFW</div>
      <div><span class="sw" style="background:transparent;border:2px dashed #78909c;"></span>No FFW Issued (0)</div>
      <div><span class="sw" style="background:transparent;border:2px solid #ffffff;"></span>Selected MPD</div>
    `;
  } else if (activeTab === "ero") {
    const pOn = document.getElementById("chk-eroPolys")?.checked ?? true;
    const hOn = document.getElementById("chk-eroHeat")?.checked ?? true;
    const pkOn = document.getElementById("chk-eroPeaks")?.checked ?? true;
    const wpcOn = Boolean(eroBgPrefs.ero);
    const metric = document.getElementById("eroMetricSel")?.value || "score";
    const cbarSpecs = {
      score: {
        title: "Heatmap: ERO First-Guess (40km FFG %)",
        note: "Blue = non-zero FFG potential (2.5&ndash;4.9%)",
        stops: [
          { col: "#388bfd", lbl: "2.5-4.9%" },
          { col: "#2ea043", lbl: "5-14%" },
          { col: "#e3b341", lbl: "15-39%" },
          { col: "#f85149", lbl: "40-69%" },
          { col: "#ff4dff", lbl: "70%+" },
        ],
      },
      ffw_prob: {
        title: "Heatmap: FFW Proxy Prob (%)",
        note: "6h AIGEFS burst vs 6h FFG + NLCD urban",
        stops: [
          { col: "#388bfd", lbl: "2.5-9%" },
          { col: "#2ea043", lbl: "10-24%" },
          { col: "#e3b341", lbl: "25-44%" },
          { col: "#f85149", lbl: "45-69%" },
          { col: "#ff4dff", lbl: "70%+" },
        ],
      },
      mpd_need: {
        title: "Heatmap: MPD Need Score (0&ndash;100)",
        note: "Rate + footprint + 6h training index",
        stops: [
          { col: "#388bfd", lbl: "18-23" },
          { col: "#2ea043", lbl: "24-47" },
          { col: "#f0883e", lbl: "48-71" },
          { col: "#f85149", lbl: "72-84" },
          { col: "#ff4dff", lbl: "85+" },
        ],
      },
      p2: {
        title: "Heatmap: Calibrated Prob &ge; 2.0&quot; (%)",
        note: "AIFS spatial anchor &times; AIGEFS tail",
        stops: [
          { col: "#388bfd", lbl: "5-9%" },
          { col: "#2ea043", lbl: "10-24%" },
          { col: "#e3b341", lbl: "25-44%" },
          { col: "#f85149", lbl: "45-69%" },
          { col: "#ff4dff", lbl: "70%+" },
        ],
      },
      aifs_p75: {
        title: "Heatmap: EC-AIFS-ENS p75 24h QPF",
        note: "51-member 75th percentile (inches)",
        stops: [
          { col: "#388bfd", lbl: "0.5&quot;" },
          { col: "#2ea043", lbl: "0.75&quot;" },
          { col: "#e3b341", lbl: "1.5&quot;" },
          { col: "#f85149", lbl: "2.5&quot;" },
          { col: "#ff4dff", lbl: "4.0&quot;+" },
        ],
      },
      aigefs_p75: {
        title: "Heatmap: NOAA AIGEFS p75 24h QPF",
        note: "31-member 75th percentile (inches)",
        stops: [
          { col: "#388bfd", lbl: "0.5&quot;" },
          { col: "#2ea043", lbl: "0.75&quot;" },
          { col: "#e3b341", lbl: "1.5&quot;" },
          { col: "#f85149", lbl: "2.5&quot;" },
          { col: "#ff4dff", lbl: "4.0&quot;+" },
        ],
      },
    };
    const cb = cbarSpecs[metric] || cbarSpecs.score;
    const cbarHtml = cb.stops.map(s =>
      `<div class="ero-cbar-cell"><div class="ero-cbar-sw" style="background:${s.col};"></div><div class="ero-cbar-lbl">${s.lbl}</div></div>`
    ).join("");
    legendDiv.innerHTML = `
      <div style="font-weight:700;color:#7fd7ff;margin-bottom:4px;">Days 1&ndash;5 AI ERO Key (Click to Toggle)</div>
      <div style="font-size:9.5px;color:#9fb8ca;margin-bottom:4px;">Contours: 40km Prob &ge; FFG + NLCD Urban</div>
      <div><span class="sw" style="background:rgba(56,139,253,0.35);border:2px dashed #388bfd;"></span>Non-Zero (2.5&ndash;4.9%)</div>
      <div><span class="sw" style="background:rgba(46,160,67,0.35);border:2px dashed #2ea043;"></span>MRGL (&ge;5%)</div>
      <div><span class="sw" style="background:rgba(227,179,65,0.35);border:2px solid #e3b341;"></span>SLGT (&ge;15%)</div>
      <div><span class="sw" style="background:rgba(248,81,73,0.35);border:2px solid #f85149;"></span>MDT (&ge;40%)</div>
      <div><span class="sw" style="background:rgba(255,77,255,0.35);border:2px solid #ff4dff;"></span>HIGH (&ge;70%)</div>
      <div class="ero-cbar-wrap" style="${hOn ? '' : 'opacity:0.45;'}">
        <div style="font-size:10px;font-weight:700;color:#7fd7ff;">${cb.title}</div>
        <div style="font-size:9px;color:#9fb8ca;">${cb.note}</div>
        <div class="ero-cbar-grid">${cbarHtml}</div>
      </div>
      <div style="margin-top:6px;padding-top:5px;border-top:1px solid rgba(255,255,255,0.12);">
        <label class="leg-row ${pOn ? '' : 'off'}"><input type="checkbox" ${pOn ? 'checked' : ''} onchange="toggleKeyEroControl('chk-eroPolys', this.checked)"> AI ERO Contours</label>
        <label class="leg-row ${hOn ? '' : 'off'}"><input type="checkbox" ${hOn ? 'checked' : ''} onchange="toggleKeyEroControl('chk-eroHeat', this.checked)"> Smooth Color Shading</label>
        <label class="leg-row ${pkOn ? '' : 'off'}"><input type="checkbox" ${pkOn ? 'checked' : ''} onchange="toggleKeyEroControl('chk-eroPeaks', this.checked)"> <span class="sw" style="background:#6fd3ff;border-radius:50%;"></span>AIFS / <span class="sw" style="background:#f2cc60;border-radius:50%;"></span>AIGEFS Peaks</label>
        <label class="leg-row ${wpcOn ? '' : 'off'}"><input type="checkbox" ${wpcOn ? 'checked' : ''} onchange="setEroBgPref('ero', this.checked)"> Official WPC ERO (D1&ndash;D5)</label>
      </div>
    `;
  } else {
    const tleOn = document.getElementById("chk-tleOverlay")?.checked ?? true;
    const mkRow = (key, swHtml, label) => {
      const on = Boolean(livePrefs[key]);
      return `<label class="leg-row ${on ? '' : 'off'}"><input type="checkbox" ${on ? 'checked' : ''} onchange="toggleKeyLiveLayer('${key}', this.checked)">${swHtml}${label}</label>`;
    };
    legendDiv.innerHTML = `
      <div style="font-weight:700;color:#7fd7ff;margin-bottom:4px;">WPC Operational Key (Click to Toggle)</div>
      <label class="leg-row ${tleOn ? '' : 'off'}"><input type="checkbox" ${tleOn ? 'checked' : ''} onchange="toggleKeyTle(this.checked)"><span class="sw" style="background:transparent;border:2px dashed #ff2299;"></span>TLE Candidate MPD</label>
      <label class="leg-row ${lcOn ? '' : 'off'}"><input type="checkbox" ${lcOn ? 'checked' : ''} onchange="toggleKeyLc(this.checked)"><span class="sw" style="background:transparent;border:2px solid #ff6d00;"></span>LightningCast v2 (10&ndash;90%)</label>
      ${mkRow('candidateMpd', '<span class="sw" style="background:transparent;border:2px dashed #00e5ff;"></span>', 'Evaluator MPD Box')}
      ${mkRow('activeMpd', '<span class="sw" style="background:transparent;border:2px dashed #C77DFF;"></span>', 'Active MPDs (Likely / Poss)')}
      ${mkRow('warnings', '<span class="sw" style="background:#ff2222;"></span>', 'FFW / Flood Alerts')}
      ${mkRow('watches', '<span class="sw" style="background:#2e8b57;"></span>', 'Flood Watches')}
      ${mkRow('ero', '<span class="sw" style="background:rgba(46,160,67,0.35);border:1.5px solid #2ea043;"></span>', 'Official WPC Day 1 ERO')}
      ${mkRow('radar', '<span class="sw" style="background:#4fc3f7;"></span>', 'NEXRAD Radar')}
      ${mkRow('scars', '<span class="sw" style="background:#ff8a00;border-color:#ff5b3a;"></span>', 'NIFC Burn Scars')}
      <div style="margin-top:6px;padding-top:5px;border-top:1px solid rgba(255,255,255,0.12);font-weight:700;color:#7fd7ff;">TLE Exceedance Prob</div>
      <div style="font-size:9.5px;color:#9fb8ca;margin-bottom:3px;">% mem &ge;75% FFG or hvy rain</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:2px 8px;">
        <div><span class="sw" style="background:#ffd54f;"></span>20&ndash;34%</div>
        <div><span class="sw" style="background:#ff9100;"></span>35&ndash;54%</div>
        <div><span class="sw" style="background:#ff2e2e;"></span>55&ndash;74%</div>
        <div><span class="sw" style="background:#ff17b8;"></span>&ge;75%</div>
      </div>
    `;
  }
}

// --- TAB & LIVE ISOLATION CONTROLLER ---
let activeTab = "live";
let liveRefreshTimer = null;

function isLivePaused() {
  if (activeTab === "ero") return true;
  return activeTab === "replay" && document.getElementById("pauseLiveChk").checked;
}

function syncLiveVisibility() {
  if (typeof syncTleMapVisibility === "function") {
    const _showTle = (activeTab === "live") || (activeTab === "replay" && !document.getElementById("pauseLiveChk")?.checked);
    syncTleMapVisibility(_showTle);
  }
  const paused = isLivePaused();
  Object.entries(LIVE_LAYERS).forEach(([k, lyr]) => {
    const shouldShow = (activeTab === "ero")
      ? (k === "ero" ? false : Boolean(eroBgPrefs[k]))
      : (!paused && Boolean(livePrefs[k]));
    if (shouldShow && !map.hasLayer(lyr)) lyr.addTo(map);
    else if (!shouldShow && map.hasLayer(lyr)) map.removeLayer(lyr);
  });

  // Show Replay layers ONLY in Replay workspace
  if (activeTab === "replay") {
    if (!map.hasLayer(replayLayer)) replayLayer.addTo(map);
    if (!map.hasLayer(replayHighlight)) replayHighlight.addTo(map);
  } else {
    if (map.hasLayer(replayLayer)) map.removeLayer(replayLayer);
    if (map.hasLayer(replayHighlight)) map.removeLayer(replayHighlight);
  }

  const tag = document.getElementById("liveStateTag");
  if (tag) {
    tag.textContent = paused ? "LIVE OFF" : "LIVE ON";
    tag.style.color = paused ? "#ffe082" : "#7ee787";
  }

  const titleEl = document.getElementById("mapTitle");
  if (titleEl) {
    if (activeTab === "replay") {
      titleEl.innerHTML = `<strong>WPC MetWatch &mdash; Verification &amp; Historical MPD Replay${paused ? " (Live Feeds Off)" : " (+ Live Overlay)"}</strong>`;
    } else if (activeTab === "ero") {
      titleEl.innerHTML = `<strong>WPC MetWatch &mdash; Days 1&ndash;5 Bias-Aware 82-Member AI ERO</strong>`;
    } else {
      titleEl.innerHTML = `<strong>WPC MetWatch &mdash; 0&ndash;12 hr AI Flash Flood Decision Support (LIVE)</strong>`;
    }
  }

  const needLiveLoop = (!paused) || (activeTab === "ero");
  if (!needLiveLoop && liveRefreshTimer) {
    clearInterval(liveRefreshTimer);
    liveRefreshTimer = null;
  } else if (needLiveLoop && !liveRefreshTimer) {
    liveRefreshTimer = setInterval(refreshLiveLayers, 300000);
  }
  updateLegend();
}

function switchTab(which) {
  activeTab = which;
  const isLive = which === "live";
  const isEro = which === "ero";
  const isReplay = which === "replay";
  document.getElementById("tab-live").style.display = isLive ? "flex" : "none";
  const eroEl = document.getElementById("tab-ero");
  if (eroEl) eroEl.style.display = isEro ? "flex" : "none";
  document.getElementById("tab-replay").style.display = isReplay ? "flex" : "none";
  document.getElementById("tabBtnLive").classList.toggle("active", isLive);
  const eroBtn = document.getElementById("tabBtnEro");
  if (eroBtn) eroBtn.classList.toggle("active", isEro);
  document.getElementById("tabBtnReplay").classList.toggle("active", isReplay);
  if (!isLive && drawing) toggleDrawMode();
  syncLiveVisibility();
  if (typeof syncAiEroVisibility === "function") syncAiEroVisibility(isEro);
  if (!isReplay && typeof replayLayer !== "undefined" && replayLayer && map.hasLayer(replayLayer)) {
    map.removeLayer(replayLayer);
  }
  if (isReplay) {
    if (!replayData) loadBenchmarkList();
    else renderReplayLayer();
    refreshTleVerification(false);

  async function refreshMlDrift() {
    const mini = document.getElementById("mlDriftMiniBadge");
    const strip = document.getElementById("vDriftStrip");
    try {
      const r = await fetch("/api/ml_drift", { cache: "no-store" });
      if (!r.ok) return;
      const d = await r.json();
      if (!d || d.error) return;
      const t30 = d.tle_30d || {};
      const st = String(t30.status || "NOMINAL");
      const n = t30.n_candidates != null ? t30.n_candidates : 0;
      const brier = t30.brier_any != null ? Number(t30.brier_any).toFixed(3) : "--";
      const bss = t30.bss_vs_prod_climo != null ? (Number(t30.bss_vs_prod_climo) >= 0 ? "+" : "") + Number(t30.bss_vs_prod_climo).toFixed(2) : "--";
      const bias = t30.bias_pct != null ? (Number(t30.bias_pct) >= 0 ? "+" : "") + Number(t30.bias_pct).toFixed(1) + "%" : "--";
      const eroVerif = (d.ai_ero && d.ai_ero.verified_days_total != null) ? d.ai_ero.verified_days_total : 0;

      let fg = "#8ce99a", bd = "rgba(140,233,154,0.35)";
      if (st.includes("ALERT")) { fg = "#ff8787"; bd = "rgba(255,135,135,0.45)"; }
      else if (st.includes("WATCH")) { fg = "#ffd43b"; bd = "rgba(255,212,59,0.40)"; }

      if (mini) {
        mini.style.borderColor = bd;
        mini.innerHTML = `<span style="color:${fg};font-weight:700;">30d Drift: ${st}</span> ? Brier <b>${brier}</b> ? BSS <b>${bss}</b> ? Bias <b>${bias}</b> (${n}c)`;
      }
      if (strip) {
        strip.innerHTML = `<b>30d ML Drift (${st}):</b> Brier ${brier} | BSS ${bss} | Bias ${bias} | TLE cases: ${n} | AI ERO verified days: ${eroVerif}`;
      }
    } catch (_e) {}
  }
  refreshMlDrift();
  } else if (isEro) {
    if (typeof refreshAiEro === "function") refreshAiEro(false);
    if (!officialWpcEroDays["1"]) refreshLiveLayers();
    if (typeof renderOfficialWpcEroForDay === "function") renderOfficialWpcEroForDay();
  } else {
    refreshLiveLayers();
  }
}

// --- LIVE SKETCH & EVALUATION ---
let drawing = false, sketchPts = [], sketchMarkers = [], sketchPoly = null, lastPayload = null;
function toggleDrawMode() {
  const btn = document.getElementById("drawBtn"), hint = document.getElementById("drawHint");
  if (!drawing) {
    clearSketch(); drawing = true;
    btn.textContent = "Finish & Evaluate"; btn.classList.add("warn");
    hint.style.display = "block"; map.closePopup(); map.getContainer().classList.add("draw-mode"); map.getContainer().style.cursor = "crosshair";
  } else {
    drawing = false; btn.textContent = "Sketch on Map"; btn.classList.remove("warn");
    hint.style.display = "none"; map.getContainer().classList.remove("draw-mode"); map.getContainer().style.cursor = "";
    if (sketchPts.length >= 3) {
      const ring = sketchPts.map(p => [p.lng, p.lat]); ring.push(ring[0]);
      const toks = sketchPts.map(p => {
        const lat4 = String(Math.round(p.lat * 100)).padStart(4, "0");
        const absLon = Math.abs(p.lng);
        const lon4 = String(Math.round((absLon >= 100 ? absLon - 100 : absLon) * 100)).padStart(4, "0");
        return lat4 + lon4;
      });
      document.getElementById("latlonInput").value = "LAT...LON " + toks.join(" ");
      runEvaluate({ coordinates: ring }, false);
    }
  }
}
function clearSketch() {
  sketchPts = []; sketchMarkers.forEach(m => map.removeLayer(m)); sketchMarkers = [];
  if (sketchPoly) { map.removeLayer(sketchPoly); sketchPoly = null; }
}
function clearEvaluation() {
  clearSketch();
  drawing = false;
  const btn = document.getElementById("drawBtn");
  if (btn) { btn.textContent = "Sketch on Map"; btn.classList.remove("warn"); }
  const hint = document.getElementById("drawHint");
  if (hint) hint.style.display = "none";
  map.getContainer().classList.remove("draw-mode");
  map.getContainer().style.cursor = "";

  candidateMpdLayer.clearLayers();
  scarLayer.clearLayers();
  lastPayload = null;
  lastUfvsCal = null;
  lastActiveMpdCount = 0;

  const ta = document.getElementById("latlonInput");
  if (ta) ta.value = "";

  const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  const resetCol = id => { const el = document.getElementById(id); if (el) el.style.color = "#e8f2fa"; };

  ["ffg1", "ffg3", "ffg6", "ffgMetaVal", "uLadNone", "uLadBase", "uLadCon", "uLadFfe",
   "ufvsDomVal", "uThreshVal", "centroidVal", "eroVal", "scarCountVal",
   "mlAnyVal", "mlConVal", "mlFfeVal", "mlSrcVal", "mlActFfwVal", "mlTopoVal", "mlCpcVal"
  ].forEach(id => setTxt(id, "--"));
  ["ffg1m", "ffg3m", "ffg6m"].forEach(id => setTxt(id, "mean --"));
  ["mlAnyVal", "mlConVal", "mlFfeVal"].forEach(resetCol);
  setTxt("mlAnySub", "@37%");
  setTxt("mlConSub", "@37%");
  setTxt("mlFfeSub", "@14%");

  const scars = document.getElementById("scarList");
  if (scars) scars.innerHTML = "";
  const wn = document.getElementById("wn3Box");
  if (wn) wn.innerHTML = "Click <b>Evaluate</b> to check WeatherNext 3.";
  setTxt("status", "Cleared candidate polygon.");
}
map.on("click", e => {
  if (!drawing) return;
  sketchPts.push(e.latlng);
  sketchMarkers.push(L.circleMarker(e.latlng, { radius: 4, color: "#ffd666" }).addTo(map));
  if (sketchPoly) map.removeLayer(sketchPoly);
  if (sketchPts.length >= 2) sketchPoly = L.polygon(sketchPts, { color: "#ffd666", weight: 2, dashArray: "4,4" }).addTo(map);
});

let officialWpcEroDays = { "1": null, "2": null, "3": null, "4": null, "5": null };
let officialWpcEroDayLayer = null;

async function _fetchBrowserDirectLiveOverlays(baseSnapshot) {
  const out = Object.assign({
    updated_utc: new Date().toISOString().slice(5, 16).replace("T", " ") + "Z",
    ero_day1: { type: "FeatureCollection", features: [] },
    ero_days: { "1": null, "2": null, "3": null, "4": null, "5": null },
    mpd_active: { type: "FeatureCollection", features: [] },
    hydro_alerts: { type: "FeatureCollection", features: [] },
  }, baseSnapshot || {});

  // 1. Live NWS Hydro Alerts directly via api.weather.gov (CORS-enabled, real-time 5-min updates)
  try {
    const evList = encodeURIComponent("Flash Flood Warning,Flood Warning,Flood Advisory,Flood Watch,Flash Flood Watch");
    const rNws = await fetch(`https://api.weather.gov/alerts/active?status=actual&event=${evList}`, {
      headers: { "Accept": "application/geo+json" }
    });
    if (rNws.ok) {
      const gj = await rNws.json();
      const feats = (gj.features || []).filter(f => f && f.geometry).map(f => {
        const p = f.properties || {};
        return {
          type: "Feature",
          geometry: f.geometry,
          properties: {
            prod_type: p.event || "Hydro Alert",
            wfo: (p.senderName || "NWS").replace(/^NWS\s+/i, ""),
            expiration: p.expires || "",
            url: p["@id"] || ""
          }
        };
      });
      out.hydro_alerts = { type: "FeatureCollection", features: feats };
      const now = new Date();
      const mon = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][now.getUTCMonth()];
      const dd = String(now.getUTCDate()).padStart(2, "0");
      const hh = String(now.getUTCHours()).padStart(2, "0");
      const mm = String(now.getUTCMinutes()).padStart(2, "0");
      out.updated_utc = `${mon} ${dd}, ${hh}${mm}Z (Live)`;
    }
  } catch (_e) {}

  // 2. Try live Official WPC Days 1-5 ERO directly from NOAA MapServer (falls back to snapshot if CORS blocked)
  try {
    const pulls = [0, 1, 2, 3, 4].map(async (lyr) => {
      const u = `https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer/${lyr}/query?where=1%3D1&outFields=outlook,valid_time,issue_time,start_time,end_time&outSR=4326&f=geojson`;
      const r = await fetch(u);
      if (!r.ok) return [lyr + 1, null];
      const gj = await r.json();
      return [lyr + 1, (gj && Array.isArray(gj.features)) ? gj : null];
    });
    const res = await Promise.all(pulls);
    for (const [dnum, gj] of res) {
      if (gj) {
        out.ero_days[String(dnum)] = gj;
        if (dnum === 1) out.ero_day1 = gj;
      }
    }
  } catch (_e) {}

  return out;
}

async function refreshLiveLayers() {
  if (isLivePaused() && activeTab !== "ero") return;
  document.getElementById("status").textContent = "Syncing live WPC, NWS & radar layers...";
  const t = Date.now();
  [radarLayer, mrms1hLayer, mrms24hLayer].forEach(l => l.setParams({ _t: t }, false));
  try {
    const resp = await fetch("/api/live_layers");
    const ctype = (resp.headers && resp.headers.get("content-type")) || "";
    let d = (resp.ok && !ctype.includes("text/html")) ? await resp.json() : {};
    if (window.__IS_STATIC_MODE__ || window.__STATIC_MODE__ || location.hostname.endsWith("github.io")) {
      d = await _fetchBrowserDirectLiveOverlays(d);
    }
    if (d.ero_days) {
      officialWpcEroDays = d.ero_days;
    } else if (d.ero_day1) {
      officialWpcEroDays["1"] = d.ero_day1;
    }

    eroLayer.clearLayers();
    if (d.ero_day1) eroLayer.addData(d.ero_day1);
    activeMpdLayer.clearLayers();
    if (d.mpd_active) activeMpdLayer.addData(d.mpd_active);

    const alerts = (d.hydro_alerts && d.hydro_alerts.features) || [];
    floodAdvLayer.clearLayers(); floodWarnLayer.clearLayers(); ffwLayer.clearLayers(); watchesLayer.clearLayers();
    const adv = alerts.filter(f => f.properties.prod_type === "Flood Advisory");
    const fw = alerts.filter(f => f.properties.prod_type === "Flood Warning");
    const ffw = alerts.filter(f => f.properties.prod_type === "Flash Flood Warning");
    const wch = alerts.filter(f => (f.properties.prod_type || "").includes("Watch"));
    if (adv.length) floodAdvLayer.addData(adv);
    if (fw.length) floodWarnLayer.addData(fw);
    if (ffw.length) ffwLayer.addData(ffw);
    if (wch.length) watchesLayer.addData(wch);

    document.getElementById("mpdCount").textContent = (d.mpd_active && d.mpd_active.features ? d.mpd_active.features.length : 0);
    document.getElementById("ffwCount").textContent = adv.length + fw.length + ffw.length;
    document.getElementById("lastRef").textContent = d.updated_utc || "--";
    document.getElementById("status").textContent = `Live feeds synced: ${d.updated_utc || "--"}`;
    if (activeTab === "ero" && typeof renderOfficialWpcEroForDay === "function") {
      renderOfficialWpcEroForDay();
    }
  } catch (err) {
    document.getElementById("status").textContent = "Live refresh error: " + err.message;
  }
}

let lastUfvsCal = null;
let lastActiveMpdCount = 0;

function _mlProbColor(pct, tier) {
  if (pct == null || !Number.isFinite(pct)) return "#e8f2fa";
  if (tier === "ffe") {
    if (pct >= 20) return "#ff00ff";
    if (pct >= 14) return "#ff4d4d";
    if (pct >= 5) return "#ff9800";
    return "#69f0ae";
  }
  if (tier === "con") {
    if (pct >= 60) return "#ff00ff";
    if (pct >= 37) return "#ff4d4d";
    if (pct >= 18) return "#ff9800";
    return "#69f0ae";
  }
  if (pct >= 70) return "#ff4d4d";
  if (pct >= 37) return "#ff9800";
  return "#69f0ae";
}

function renderMlCard(ml, actFfw, actMpd) {
  if (!ml || ml.status !== "READY") {
    document.getElementById("mlAnyVal").textContent = "--";
    document.getElementById("mlConVal").textContent = "--";
    document.getElementById("mlFfeVal").textContent = "--";
    document.getElementById("mlSrcVal").textContent = (ml && ml.error) ? ml.error : "Models not loaded";
    const _dReset = document.getElementById("mlDriversVal"); if (_dReset) _dReset.textContent = "--";
    return;
  }
  const a = ml.any_ffw || {};
  const c = ml.con_ffe || {};
  const f = ml.ffe || {};

  const aEl = document.getElementById("mlAnyVal");
  aEl.textContent = a.prob_pct != null ? `${a.prob_pct.toFixed(1)}%` : "--";
  aEl.style.color = _mlProbColor(a.prob_pct, "any");
  document.getElementById("mlAnySub").textContent = a.thresh_pct != null ? `${a.triggered ? "ALERT" : "below"} @${a.thresh_pct}%` : "--";

  const cEl = document.getElementById("mlConVal");
  cEl.textContent = c.prob_pct != null ? `${c.prob_pct.toFixed(1)}%` : "--";
  cEl.style.color = _mlProbColor(c.prob_pct, "con");
  document.getElementById("mlConSub").textContent = c.thresh_pct != null ? `${c.triggered ? "HIGH-IMP" : "below"} @${c.thresh_pct}%` : "--";

  const fEl = document.getElementById("mlFfeVal");
  fEl.textContent = f.prob_pct != null ? `${f.prob_pct.toFixed(1)}%` : "--";
  fEl.style.color = _mlProbColor(f.prob_pct, "ffe");
  document.getElementById("mlFfeSub").textContent = f.thresh_pct != null ? `${f.triggered ? "FFE RISK" : "below"} @${f.thresh_pct}%` : "--";

  document.getElementById("mlSrcVal").textContent = ml.source || "--";
  if (actFfw || actMpd) {
    const fCnt = actFfw ? (actFfw.active_ffw_count || 0) : 0;
    const wTxt = (actFfw && actFfw.wfos && actFfw.wfos.length) ? ` (${actFfw.wfos.join(",")})` : "";
    const mCnt = actMpd ? (actMpd.active_mpd_count || 0) : lastActiveMpdCount;
    lastActiveMpdCount = mCnt;
    document.getElementById("mlActFfwVal").textContent = `${fCnt}${wTxt} / ${mCnt} MPD`;
  }
  const hc = ml.hydro_context || {};
  if (hc.poly_area_km2 != null) {
    document.getElementById("mlTopoVal").textContent = `${Math.round(hc.poly_area_km2).toLocaleString()} km\u00b2 / ${Math.round(hc.elev_relief_m || 0)}m`;
  }
  if (hc.ant_7d_mean_in != null) {
    const dt = hc.cpc_as_of && hc.cpc_as_of !== "N/A" ? ` (${hc.cpc_as_of})` : "";
    document.getElementById("mlCpcVal").textContent = `${Number(hc.ant_1d_mean_in || 0).toFixed(2)}" / ${Number(hc.ant_7d_mean_in || 0).toFixed(2)}" / ${Number(hc.ant_api_in || 0).toFixed(2)}"${dt}`;
  }
  const drvEl = document.getElementById("mlDriversVal");
  if (drvEl) {
    const drv = (ml.shap_drivers && ml.shap_drivers.primary) ? ml.shap_drivers.primary : [];
    if (drv.length) {
      const _esc = s => String(s ?? "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/'/g, "&#39;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      drvEl.innerHTML = drv.map(d => {
        const pos = Number(d.delta_pct) >= 0;
        const bg = pos ? "rgba(248,81,73,0.16)" : "rgba(56,139,253,0.16)";
        const bd = pos ? "rgba(248,81,73,0.45)" : "rgba(56,139,253,0.45)";
        const fg = pos ? "#ff9b96" : "#8cc8ff";
        const sgn = pos ? "+" : "";
        return `<span title="${_esc(d.detail || d.label)}" style="display:inline-block;margin:1px 0 1px 4px;padding:1px 5px;border-radius:4px;background:${bg};border:1px solid ${bd};color:${fg};font-weight:600;">${sgn}${Number(d.delta_pct).toFixed(0)}% ${_esc(d.label)}</span>`;
      }).join("");
    } else {
      drvEl.textContent = "--";
    }
  }
  const inp = ml.inputs || {};
  if (inp.peak_1hr_in != null) document.getElementById("mlP1").value = inp.peak_1hr_in;
  if (inp.peak_3hr_in != null) document.getElementById("mlP3").value = inp.peak_3hr_in;
  if (inp.total_max_in != null) document.getElementById("mlTot").value = inp.total_max_in;
  if (inp.frac_ge_1in_pct != null) document.getElementById("mlF1").value = inp.frac_ge_1in_pct;
  if (inp.duration_hr != null) document.getElementById("mlDur").value = inp.duration_hr;
  if (inp.preexisting_ffw != null) document.getElementById("mlPre").value = inp.preexisting_ffw;
}

function applyUfvsPreset(tierKey) {
  const tm = (lastUfvsCal && (lastUfvsCal.tier_medians_active || lastUfvsCal.tier_medians_ibw)) ? (lastUfvsCal.tier_medians_active || lastUfvsCal.tier_medians_ibw) : {};
  const med = tm[tierKey] && tm[tierKey].median_3hr_in != null ? Number(tm[tierKey].median_3hr_in) : null;
  if (med == null) return;
  const mult = tierKey === "EMERGENCY" ? 1.45 : (tierKey === "CONSIDERABLE" ? 1.32 : 1.22);
  const f1 = tierKey === "EMERGENCY" ? 65 : (tierKey === "CONSIDERABLE" ? 48 : 35);
  document.getElementById("mlP3").value = med.toFixed(2);
  document.getElementById("mlP1").value = (med * 0.55).toFixed(2);
  document.getElementById("mlTot").value = (med * mult).toFixed(2);
  document.getElementById("mlF1").value = f1;
  runMlWhatIf(`UFVS ${tierKey} Preset`);
}

async function runMlWhatIf(sourceLabel = "What-If QPF (Interactive)") {
  const basePayload = lastPayload || { latlon: document.getElementById("latlonInput").value.trim() };
  if (!basePayload || (!basePayload.latlon && !basePayload.coordinates)) return;
  const p1 = Number(document.getElementById("mlP1").value || 0);
  const p3 = Number(document.getElementById("mlP3").value || 0);
  const tot = Math.max(p3, Number(document.getElementById("mlTot").value || 0));
  const f1 = Number(document.getElementById("mlF1").value || 0);
  const dur = Number(document.getElementById("mlDur").value || 5);
  const pre = Number(document.getElementById("mlPre").value || 0);
  try {
    const resp = await fetch("/api/ml_predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...basePayload,
        qpf_inputs: {
          source: sourceLabel,
          peak_1hr_in: p1,
          peak_3hr_in: p3,
          total_max_in: tot,
          frac_ge_1in_pct: f1,
          duration_hr: dur,
          preexisting_ffw: pre,
          prior_mpd_24h: lastActiveMpdCount
        }
      })
    });
    const d = await resp.json();
    if (d.error) throw new Error(d.error);
    renderMlCard(d.stage2_ml || d.stage1_ml, null, null);
  } catch (err) {
    document.getElementById("status").textContent = "ML score error: " + err.message;
  }
}
function evaluateLatLon() {
  const txt = document.getElementById("latlonInput").value.trim();
  if (txt) runEvaluate({ latlon: txt }, false);
}
function evaluateCurrent(forceWn3) {
  if (lastPayload) runEvaluate(lastPayload, forceWn3);
  else evaluateLatLon();
}

async function runEvaluate(payload, forceWn3) {
  lastPayload = payload;
  document.getElementById("status").textContent = "Evaluating candidate MPD polygon...";
  try {
    const resp = await fetch("/api/evaluate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, force_wn3: forceWn3 })
    });
    const d = await resp.json();
    if (d.error) throw new Error(d.error);

    clearSketch();
    candidateMpdLayer.clearLayers(); candidateMpdLayer.addData(d.mpd_geojson);
    scarLayer.clearLayers(); scarLayer.addData(d.burn_scars.geojson); syncScarsVisibility();
    map.fitBounds(candidateMpdLayer.getBounds().pad(0.8));

    const f = d.rfc_ffg;
    document.getElementById("ffg1").textContent = f.ffg_1hr_min_in != null ? f.ffg_1hr_min_in + '"' : "--";
    document.getElementById("ffg1m").textContent = f.ffg_1hr_mean_in != null ? "mean " + f.ffg_1hr_mean_in + '"' : "--";
    document.getElementById("ffg3").textContent = f.ffg_3hr_min_in != null ? f.ffg_3hr_min_in + '"' : "--";
    document.getElementById("ffg3m").textContent = f.ffg_3hr_mean_in != null ? "mean " + f.ffg_3hr_mean_in + '"' : "--";
    document.getElementById("ffg6").textContent = f.ffg_6hr_min_in != null ? f.ffg_6hr_min_in + '"' : "--";
    document.getElementById("ffg6m").textContent = f.ffg_6hr_mean_in != null ? "mean " + f.ffg_6hr_mean_in + '"' : "--";
    const fMeta = document.getElementById("ffgMetaVal");
    if (fMeta) {
      const vp = f.valid_points != null ? f.valid_points : (f.sampled_points || 0);
      fMeta.textContent = `${f.valid_utc || "Live"} (${vp}/${f.sampled_points || 0} pts)`;
    }
    const uc = d.ufvs_calibration || {};
    document.getElementById("ufvsDomVal").textContent = uc.domain ? `${uc.domain} (${uc.season || "--"})` : "--";
    const lh = document.getElementById("ufvsLadHdr");
    if (lh && uc.season) lh.textContent = `UFVS 3-HR 0.1\u00b0 RAINFALL LADDER (${uc.season} SEASON \u00b7 2021\u20132026 IBW)`;
    const tm = uc.tier_medians_active || uc.tier_medians_ibw || {};
    const setLad = (id, k) => {
      const el = document.getElementById(id);
      if (!el) return;
      const ent = tm[k] || {};
      el.textContent = ent.median_3hr_in != null ? `${Number(ent.median_3hr_in).toFixed(2)}"` : "--";
      el.title = ent.scope ? `${ent.scope} median (n=${ent.n || 0})` : "";
    };
    setLad("uLadNone", "NONE");
    setLad("uLadBase", "BASE");
    setLad("uLadCon",  "CONSIDERABLE");
    setLad("uLadFfe",  "EMERGENCY");
    const tAny = uc.opt_3hr_any_ffw_11y && uc.opt_3hr_any_ffw_11y.thresh != null ? `${Number(uc.opt_3hr_any_ffw_11y.thresh).toFixed(2)}"` : "--";
    const tHi  = uc.opt_3hr_con_ffe_ibw && uc.opt_3hr_con_ffe_ibw.thresh != null ? `${Number(uc.opt_3hr_con_ffe_ibw.thresh).toFixed(2)}"` : "--";
    document.getElementById("uThreshVal").textContent = `${tAny} / ${tHi}`;

    document.getElementById("centroidVal").textContent = `${d.centroid_lat_lon[0]}, ${d.centroid_lat_lon[1]}`;
    document.getElementById("eroVal").textContent = (d.wpc_day1_ero || ["NONE"]).join(", ");
    document.getElementById("scarCountVal").textContent = d.burn_scars.count;
    document.getElementById("scarList").innerHTML = (d.burn_scars.top_scars || []).map(s =>
      `<div class="scar-item">&#9888; ${s.name} (${s.acres.toLocaleString()} ac)</div>`
    ).join("");
    lastUfvsCal = uc;
    window.lastEvalData = d;
    if (window.lastTleCandidate && payload && payload.latlon && window.lastTleCandidate.latlon_wpc !== payload.latlon) {
      window.lastTleCandidate = null;
    }
    renderMlCard(d.stage2_ml || d.stage1_ml, d.active_ffw, d.active_mpd);

    const wn = d.weathernext3, wnBox = document.getElementById("wn3Box");
    const wnDet = document.getElementById("wn3Details");
    if (wn.status === "ACTIVE") {
      if (wnDet) wnDet.open = true;
      const exc = (f.ffg_3hr_min_in != null && wn.max_3hr_p90_in != null) ? (wn.max_3hr_p90_in - f.ffg_3hr_min_in).toFixed(2) : null;
      const badge = exc !== null && parseFloat(exc) >= 0
        ? `<span class="badge b-alert">EXCEEDS 3-HR FFG BY +${exc}"</span>`
        : `<span class="badge b-ok">LIVE (${wn.init_utc})</span>`;
      const ph = wn.precip_phase || "";
      const phCol = ph === "RAIN" ? "#2ea043" : (ph === "SNOW_COLD" ? "#58a6ff" : "#d29922");
      const phTxt = ph === "RAIN" ? "RAIN" : (ph === "SNOW_COLD" ? "SNOW/COLD" : (ph ? "MIX RAIN/SNOW" : ""));
      const phBadge = phTxt ? ` <span class="badge" style="background:${phCol}22;color:${phCol};border:1px solid ${phCol}66;">${phTxt}${wn.liquid_frac_pct != null ? " " + wn.liquid_frac_pct + "%" : ""}</span>` : "";
      const imergLine = wn.imerg_max_3hr_p90_in != null ? `<div class="kv"><span>IMERG 3-Hr p90 (ref)</span><strong>${wn.imerg_max_3hr_p90_in}"</strong></div>` : "";
      const t2Line = wn.t2m_p50_mean_c != null ? `<div class="kv"><span>2m Temp p50 (Mean / Min)</span><strong>${wn.t2m_p50_mean_c}&deg;C / ${wn.t2m_p50_min_c}&deg;C</strong></div>` : "";
      wnBox.innerHTML = `
        <div style="margin-bottom:5px;display:flex;flex-wrap:wrap;gap:4px;">${badge}${phBadge}</div>
        <div class="kv"><span>Valid Window</span><strong>${wn.valid_leads}</strong></div>
        <div class="kv"><span>Max 1-Hr p90 (PARDIG)</span><strong>${wn.max_1hr_p90_in}"</strong></div>
        <div class="kv"><span>3-Hr Mean / p75 / p90</span><strong>${wn.max_3hr_mean_in}" / ${wn.max_3hr_p75_in}" / ${wn.max_3hr_p90_in}"</strong></div>
        <div class="kv"><span>6-Hr Mean / p75 / p90</span><strong>${wn.max_6hr_mean_in ?? "--"}" / ${wn.max_6hr_p75_in ?? "--"}" / ${wn.max_6hr_p90_in}"</strong></div>
        ${wn.area_ge_1in_pct != null ? `<div class="kv"><span>Area &ge;1.0&quot; / &ge;2.0&quot;</span><strong>${wn.area_ge_1in_pct}% / ${wn.area_ge_2in_pct ?? 0}%</strong></div>` : ""}${(d.stage2_ml && d.stage2_ml.wn3_calibrator && d.stage2_ml.wn3_calibrator.active) ? `<div class="kv"><span>Stage 2 WN3 Cal (N=${d.stage2_ml.wn3_calibrator.n_cases})</span><strong style="color:#a5d8ff;">Any ${d.stage2_ml.wn3_calibrator.raw_any_pct}%&rarr;${d.stage2_ml.any_ffw.prob_pct}% &middot; FFE ${d.stage2_ml.wn3_calibrator.raw_ffe_pct}%&rarr;${d.stage2_ml.ffe.prob_pct}%</strong></div>` : ""}${imergLine}${t2Line}`;
    } else {
      wnBox.innerHTML = `<span class="badge b-pend">${wn.status}</span><div style="margin-top:5px;color:#96adbe;">${wn.detail}</div>`;
    }
    document.getElementById("status").textContent = `Evaluated at ${d.run_utc}`;
  } catch (err) {
    document.getElementById("status").textContent = "Error: " + err.message;
  }
}

// --- CASE-STUDY REPLAY MODULE ---
let replayData = null;
let filteredFeatures = [];
let selectedMpdKey = null;
let replayFillOpacity = 0.16;

const replayLayer = L.featureGroup();
const replayHighlight = L.geoJSON(null, {
  pane: "replayHi",
  interactive: false,
  style: { color: "#ffffff", weight: 3.5, fillOpacity: 0.05 }
});

function getMpdTier(p) {
  if (p.ffw_max_tier) return p.ffw_max_tier;
  if (Number(p.ffw_emergency_count || 0) > 0) return "EMERGENCY";
  if (Number(p.ffw_considerable_count || 0) > 0) return "CONSIDERABLE";
  if (Number(p.ffw_issued_count || 0) > 0) return "BASE";
  return "NONE";
}

function getMpdSeason(p) {
  if (p.season) return p.season;
  const m = parseInt(String(p.issue_utc || "").slice(5, 7), 10);
  if (!Number.isFinite(m)) return "WARM";
  return (m >= 5 && m <= 9) ? "WARM" : "COOL";
}

function getMpdKey(p) { return `${p.year}-${p.mpd_num}`; }

function replayTierMeta(tier) {
  if (tier === "EMERGENCY")    return { pane: "replayEmerg",  color: "#ff00ff", weight: 3.0, dashArray: null,  cls: "emg",  label: "Catastrophic (FFE)" };
  if (tier === "CONSIDERABLE") return { pane: "replayConsid", color: "#ff2222", weight: 2.5, dashArray: null,  cls: "con",  label: "Considerable FFW" };
  if (tier === "BASE")         return { pane: "replayBase",   color: "#ff9800", weight: 2.0, dashArray: null,  cls: "base", label: "Base FFW" };
  return                              { pane: "replayNone",   color: "#78909c", weight: 1.4, dashArray: "5,4", cls: "none", label: "No FFW Issued" };
}

function updateReplayOpacity(val) {
  replayFillOpacity = Number(val) / 100.0;
  document.getElementById("opacVal").textContent = `${val}%`;
  replayLayer.eachLayer(g => {
    if (typeof g.setStyle === "function") g.setStyle({ fillOpacity: replayFillOpacity });
  });
}

function clearMpdSearch() {
  const el = document.getElementById("mpdSearch");
  if (el) el.value = "";
  renderReplayLayer(false);
}

function resetReplayFilters() {
  if (replayData) setDefaultDatesFromData(replayData);
  document.getElementById("ufvsFilter").value = "ALL";
  document.getElementById("seasonTagFilter").value = "ALL";
  document.getElementById("roleFilter").value = "ALL";
  const mlEl = document.getElementById("mlFilter");
  if (mlEl) mlEl.value = "ALL";
  document.getElementById("mpdSearch").value = "";
  ["tier-emg", "tier-con", "tier-base", "tier-none"].forEach(id => document.getElementById(id).checked = true);
  document.getElementById("focusOnlyChk").checked = false;
  selectedMpdKey = null;
  renderReplayLayer(true);
}

function setDefaultDatesFromData(data) {
  const dates = (data.features || []).map(f => String(f.properties?.issue_utc || "").slice(0, 10)).filter(Boolean).sort();
  document.getElementById("dateFrom").value = dates.length ? dates[0] : "";
  document.getElementById("dateTo").value = dates.length ? dates[dates.length - 1] : "";
}

async function loadBenchmarkList() {
  const sel = document.getElementById("benchSelect");
  try {
    const r = await fetch("/api/benchmarks");
    const items = await r.json();
    if (!items.length) {
      sel.innerHTML = '<option value="">No benchmark GeoJSON files found yet</option>';
      return;
    }
    const prev = sel.value;
    sel.innerHTML = items.map(it => `<option value="${it.file}">${it.tag} (${it.mpd_count} MPDs)</option>`).join("");
    if (prev && items.some(i => i.file === prev)) sel.value = prev;
    await loadSelectedBenchmark();
  } catch (err) {
    sel.innerHTML = `<option value="">Error: ${err.message}</option>`;
  }
}

async function loadSelectedBenchmark() {
  const fname = document.getElementById("benchSelect").value;
  if (!fname) return;
  document.getElementById("status").textContent = `Loading benchmark ${fname}...`;
  try {
    const r = await fetch(`/api/benchmarks/${encodeURIComponent(fname)}`);
    replayData = await r.json();
    selectedMpdKey = null;
    setDefaultDatesFromData(replayData);
    renderReplayLayer(true);
    document.getElementById("status").textContent = `Loaded ${replayData.features.length} archived MPDs (${fname})`;
  } catch (err) {
    document.getElementById("status").textContent = "Replay load error: " + err.message;
  }
}

function showReplayDetail(feat, zoomTo = true) {
  const p = feat.properties || {};
  selectedMpdKey = getMpdKey(p);

  if (document.getElementById("focusOnlyChk").checked) {
    drawReplayFeatures([feat]);
  }
  replayHighlight.clearLayers();
  replayHighlight.addData(feat);
  if (zoomTo) {
    const b = replayHighlight.getBounds();
    if (b.isValid()) map.fitBounds(b.pad(0.85));
  }

  // Highlight active row in sidebar list
  document.querySelectorAll(".replay-item").forEach(el => {
    el.classList.toggle("selected", el.dataset.key === selectedMpdKey);
  });

  const tier = getMpdTier(p);
  const wpcUrl = `https://www.wpc.ncep.noaa.gov/metwatch/metwatch_mpd_multi.php?md=${p.mpd_num}&yr=${p.year}`;
  const wnSci = p.wn3_sci_tot_max_p90_in != null ? `${p.wn3_sci_tot_max_mean_in}" / ${p.wn3_sci_tot_max_p90_in}"` : "Pending allowlist";
  const wnOps = p.wn3_ops_tot_max_p90_in != null ? `${p.wn3_ops_tot_max_mean_in}" / ${p.wn3_ops_tot_max_p90_in}"` : "Pending allowlist";

  const emgCnt = Number(p.ffw_emergency_count || 0);
  const conCnt = Number(p.ffw_considerable_count || 0);
  const totFfw = Number(p.ffw_issued_count || 0);
  const badge = tier === "EMERGENCY"
    ? `<span class="badge b-emg">FFE (${emgCnt})</span>`
    : tier === "CONSIDERABLE"
      ? `<span class="badge b-con">CONSIDERABLE (${conCnt})</span>`
      : tier === "BASE"
        ? `<span class="badge b-base">BASE FFW (${totFfw})</span>`
        : `<span class="badge b-none">NO FFW (0)</span>`;

  const hasV5 = p.ffw_new_count !== undefined && p.ffw_new_count !== null && p.ffw_new_count !== "";
  const nNew = hasV5 ? Number(p.ffw_new_count || 0) : totFfw;
  const nExt = Number(p.ffw_ext_count || 0);
  const nUpg = Number(p.ffw_upgrade_count || 0);
  const ffwLine = hasV5
    ? `${nNew} NEW / ${nExt} EXT / ${nUpg} UPG (${conCnt} Con, ${emgCnt} FFE)`
    : `${totFfw} (${conCnt} / ${emgCnt})`;

  const roleRaw = p.mpd_event_role || "UNKNOWN";
  const roleMap = {
    PROACTIVE_INITIAL: { lbl: "PROACTIVE INITIAL", clr: "#69f0ae" },
    REACTIVE_LATE:     { lbl: "REACTIVE LATE",     clr: "#ffd54f" },
    ONGOING_FOLLOWUP:  { lbl: "ONGOING FOLLOW-UP", clr: "#6fd3ff" }
  };
  const rm = roleMap[roleRaw] || { lbl: roleRaw, clr: "#9fb8ca" };
  const priorTxt = p.prior_mpd_overlap_num ? ` (follows #${p.prior_mpd_overlap_num})` : "";

  const leadVal = p.first_credit_ffw_lead_min ?? p.first_new_ffw_lead_min;
  const highLead = p.first_high_ffw_lead_min;
  const preCnt = Number(p.ffw_preexisting_count || 0);
  let leadTxt = "--";
  if (leadVal !== undefined && leadVal !== null && leadVal !== "") {
    leadTxt = `+${Math.round(Number(leadVal))} min`;
    if (highLead !== undefined && highLead !== null && highLead !== "") {
      leadTxt += ` (High: +${Math.round(Number(highLead))}m)`;
    }
  } else if (preCnt > 0) {
    leadTxt = `Pre-existing (${preCnt} active)`;
  } else {
    leadTxt = "No FFW in window";
  }

  document.getElementById("repDetail").innerHTML = `
    <div style="margin-bottom:5px;display:flex;justify-content:space-between;align-items:center;">
      <span><strong>${p.year} MPD #${p.mpd_num}</strong> (${p.ff_tag})</span>${badge}
    </div>
    <div class="kv"><span>Event Role</span><strong style="color:${rm.clr};">${rm.lbl}${priorTxt}</strong></div>
    <div class="kv"><span>UFVS Domain / Season</span><strong>${p.ufvs_domain} (${getMpdSeason(p)})</strong></div>
    <div class="kv"><span>Valid Window</span><strong>${p.issue_utc} &rarr; ${p.expire_utc}</strong></div>
    <div class="kv"><span>v5 FFW Actions</span><strong>${ffwLine}</strong></div>
    <div class="kv"><span>FFW Lead / Pre-existing</span><strong>${leadTxt}${preCnt > 0 && leadVal != null ? ` | Pre: ${preCnt}` : ""}</strong></div>
    <div class="kv"><span>Issuing WFOs</span><strong>${p.ffw_wfos || "None"}</strong></div>
    <div class="kv"><span>PARDIG 1h / 3h / Max</span><strong>${p.pardig_peak_1hr_in}" / ${p.pardig_peak_3hr_in}" / ${p.pardig_total_max_in}"</strong></div>
    <div class="kv"><span>Area &ge;1" / &ge;2"</span><strong>${p.pardig_frac_ge_1in_pct}% / ${p.pardig_frac_ge_2in_pct}%</strong></div>
    ${p.ml_any_pct != null ? `
    <div style="margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,0.08);">
      <div class="fld-lbl" style="margin-bottom:4px;">Stage 2 ML Hindcast (${p.ml_model_ver || 'v3.0'} LOYO Out-of-Sample)</div>
      <div class="grid3">
        <div class="metric">
          <div class="lbl">P(ANY FFW)</div>
          <div class="val" style="font-size:13px;color:${_mlProbColor(Number(p.ml_any_pct), 'any')};">${Number(p.ml_any_pct).toFixed(1)}%</div>
          <div class="subv">${Number(p.ml_any_pct) >= 37 ? 'ALERT' : 'below'} @37%</div>
        </div>
        <div class="metric">
          <div class="lbl">P(CON+FFE)</div>
          <div class="val" style="font-size:13px;color:${_mlProbColor(Number(p.ml_con_pct), 'con')};">${Number(p.ml_con_pct).toFixed(1)}%</div>
          <div class="subv">${Number(p.ml_con_pct) >= 37 ? 'HIGH-IMP' : 'below'}${p.ml_con_mode === 'PRE_IBW_OOS' ? ' (pre-IBW)' : ' @37%'}</div>
        </div>
        <div class="metric">
          <div class="lbl">P(FFE)</div>
          <div class="val" style="font-size:13px;color:${_mlProbColor(Number(p.ml_ffe_pct), 'ffe')};">${Number(p.ml_ffe_pct).toFixed(1)}%</div>
          <div class="subv">${Number(p.ml_ffe_pct) >= 14 ? 'FFE RISK' : 'below'} @14%</div>
        </div>
      </div>
      <div class="kv" style="margin-top:5px;"><span>Area / ETOPO5 Relief</span><strong>${p.s2_area_km2 != null ? Math.round(Number(p.s2_area_km2)).toLocaleString() : '--'} km\u00b2 / ${p.s2_relief_m != null ? Math.round(Number(p.s2_relief_m)) : '--'}m</strong></div>
      <div class="kv"><span>CPC 1d / 7d / API</span><strong>${p.s2_ant_1d != null ? Number(p.s2_ant_1d).toFixed(2) : '--'}" / ${p.s2_ant_7d != null ? Number(p.s2_ant_7d).toFixed(2) : '--'}" / ${p.s2_ant_api != null ? Number(p.s2_ant_api).toFixed(2) : '--'}" (24h MPDs: ${p.s2_prior_mpd_24h ?? 0})</strong></div>
    </div>` : ''}
    <div class="kv"><span>WN3 Zero-Lag (Mean/p90)</span><strong>${wnSci}</strong></div>
    <div class="kv"><span>WN3 8h-Lag (Mean/p90)</span><strong>${wnOps}</strong></div>
    <div style="margin-top:6px;"><a href="${wpcUrl}" target="_blank" style="color:#6fd3ff;font-weight:700;">Open Official WPC MPD #${p.mpd_num} Text &rarr;</a></div>
  `;
}

function drawReplayFeatures(feats) {
  replayLayer.clearLayers();
  // Draw lowest severity first so FFE > Considerable > Base > None visually and for click targets
  const rank = { NONE: 0, BASE: 1, CONSIDERABLE: 2, EMERGENCY: 3 };
  const ordered = [...feats].sort((a, b) => rank[getMpdTier(a.properties || {})] - rank[getMpdTier(b.properties || {})]);

  ordered.forEach(feat => {
    const p = feat.properties || {};
    const tier = getMpdTier(p);
    const meta = replayTierMeta(tier);
    const lyr = L.geoJSON(feat, {
      pane: meta.pane,
      style: {
        color: meta.color,
        weight: meta.weight,
        dashArray: meta.dashArray,
        fillColor: meta.color,
        fillOpacity: replayFillOpacity
      }
    });
    const tipV5 = (p.ffw_new_count !== undefined && p.ffw_new_count !== null && p.ffw_new_count !== "")
      ? `${p.ffw_new_count}N/${p.ffw_ext_count || 0}E/${p.ffw_upgrade_count || 0}U`
      : `FFWs: ${p.ffw_issued_count}`;
    const tipRole = p.mpd_event_role ? ` &bull; ${p.mpd_event_role.replace("PROACTIVE_","").replace("REACTIVE_","").replace("ONGOING_","")}` : "";
    const tipMl = (p.ml_any_pct != null)
      ? `<br/><span style="color:#6fd3ff;">ML (LOYO): Any ${Number(p.ml_any_pct).toFixed(0)}% | Con+ ${Number(p.ml_con_pct).toFixed(0)}% | FFE ${Number(p.ml_ffe_pct).toFixed(1)}%</span>`
      : "";
    lyr.bindTooltip(
      `<b>${p.year} MPD #${p.mpd_num}</b> (${p.ff_tag})${tipRole}<br/>` +
      `<span style="color:${meta.color};font-weight:700;">${meta.label}</span> &bull; ${tipV5}<br/>` +
      `PARDIG 3h: ${p.pardig_peak_3hr_in}" | ${p.issue_utc}${tipMl}`,
      { sticky: true }
    );
    lyr.on("click", () => showReplayDetail(feat, false));
    replayLayer.addLayer(lyr);
  });
}

function stepReplay(delta) {
  if (!filteredFeatures.length) return;
  let idx = filteredFeatures.findIndex(f => getMpdKey(f.properties || {}) === selectedMpdKey);
  if (idx < 0) idx = delta > 0 ? 0 : filteredFeatures.length - 1;
  else idx = (idx + delta + filteredFeatures.length) % filteredFeatures.length;
  showReplayDetail(filteredFeatures[idx], true);
}

function handleMpdSearch(forceZoom = false) {
  renderReplayLayer(false);
  if (!replayData) return;
  const raw = (document.getElementById("mpdSearch")?.value || "").trim().toLowerCase();
  const clean = raw.replace(/^#|^mpd\s*/i, "").replace(/^0+(?=\d)/, "");
  if (!clean) return;
  if (!filteredFeatures.length) {
    document.getElementById("status").textContent = `MPD #${clean} not found in currently loaded Replay dataset (check Year dropdown).`;
    return;
  }
  const exact = filteredFeatures.find(
    f => String(f.properties?.mpd_num ?? "").replace(/^0+(?=\d)/, "").toLowerCase() === clean
  );
  if (exact && (forceZoom || filteredFeatures.length === 1)) {
    showReplayDetail(exact, true);
    document.getElementById("status").textContent = `Selected ${exact.properties.year} MPD #${exact.properties.mpd_num}.`;
  } else if (forceZoom) {
    const pick = exact || filteredFeatures[0];
    showReplayDetail(pick, true);
    document.getElementById("status").textContent = `Selected ${pick.properties.year} MPD #${pick.properties.mpd_num} (${filteredFeatures.length} matches).`;
  } else if (filteredFeatures.length === 1) {
    showReplayDetail(filteredFeatures[0], true);
  }
}

function renderReplayLayer(fitMap = false) {
  if (typeof updateAdvFilterBadge === "function") updateAdvFilterBadge();
  replayHighlight.clearLayers();
  if (!replayData) return;

  const dFrom = document.getElementById("dateFrom").value;
  const dTo = document.getElementById("dateTo").value;
  const domF = document.getElementById("ufvsFilter").value;
  const stF = document.getElementById("seasonTagFilter").value;
  const roleF = document.getElementById("roleFilter").value;
  const mlF = document.getElementById("mlFilter") ? document.getElementById("mlFilter").value : "ALL";
  const search = document.getElementById("mpdSearch").value.trim().toLowerCase();
  const searchClean = search.replace(/^#|^mpd\s*/i, "").replace(/^0+(?=\d)/, "");
  const focusOnly = document.getElementById("focusOnlyChk").checked;

  const allow = {
    EMERGENCY: document.getElementById("tier-emg").checked,
    CONSIDERABLE: document.getElementById("tier-con").checked,
    BASE: document.getElementById("tier-base").checked,
    NONE: document.getElementById("tier-none").checked
  };

  filteredFeatures = (replayData.features || []).filter(f => {
    const p = f.properties || {};
    if (searchClean) {
      const numNorm = String(p.mpd_num ?? "").replace(/^0+(?=\d)/, "").toLowerCase();
      const yrNum = `${p.year || ""}-${numNorm}`;
      return numNorm === searchClean || numNorm.includes(searchClean) || yrNum.includes(searchClean);
    }
    const tier = getMpdTier(p);
    if (!allow[tier]) return false;
    if (domF !== "ALL" && p.ufvs_domain !== domF) return false;
    const dStr = String(p.issue_utc || "").slice(0, 10);
    if (dFrom && dStr && dStr < dFrom) return false;
    if (dTo && dStr && dStr > dTo) return false;
    if (stF === "WARM" && getMpdSeason(p) !== "WARM") return false;
    if (stF === "COOL" && getMpdSeason(p) !== "COOL") return false;
    if ((stF === "LIKELY" || stF === "POSSIBLE") && p.ff_tag !== stF) return false;
    if (roleF === "HAS_EXT" && Number(p.ffw_ext_count || 0) <= 0) return false;
    if (roleF === "HAS_UPG" && Number(p.ffw_upgrade_count || 0) <= 0) return false;
    if (["PROACTIVE_INITIAL", "REACTIVE_LATE", "ONGOING_FOLLOWUP"].includes(roleF) && p.mpd_event_role !== roleF) return false;
    if (mlF !== "ALL") {
      if (p.ml_any_pct == null) return false;
      const ma = Number(p.ml_any_pct), mc = Number(p.ml_con_pct), mf = Number(p.ml_ffe_pct);
      const isHi = (tier === "CONSIDERABLE" || tier === "EMERGENCY");
      if (mlF === "ANY_ALERT" && ma < 37) return false;
      if (mlF === "CON_ALERT" && mc < 37) return false;
      if (mlF === "FFE_ALERT" && mf < 14) return false;
      if (mlF === "FFE_EXTREME" && mf < 20) return false;
      if (mlF === "ML_MISS_HIGH" && !(isHi && mc < 37)) return false;
      if (mlF === "ML_FA_HIGH" && !(!isHi && mc >= 37)) return false;
    }
    if (search && !String(p.mpd_num || "").toLowerCase().includes(search)) return false;
    return true;
  });

  // Update summary counters (v5 aware)
  let cEmg = 0, cCon = 0, cBase = 0, cNone = 0, totFfw = 0, totNew = 0, totExt = 0, totUpg = 0, likely = 0;
  let cInit = 0, cLate = 0, cFup = 0, hasAnyV5 = false;
  const p3s = [], initLeads = [];
  filteredFeatures.forEach(f => {
    const p = f.properties || {};
    const t = getMpdTier(p);
    if (t === "EMERGENCY") cEmg++;
    else if (t === "CONSIDERABLE") cCon++;
    else if (t === "BASE") cBase++;
    else cNone++;
    totFfw += Number(p.ffw_issued_count || 0);
    if (p.ffw_new_count !== undefined && p.ffw_new_count !== null && p.ffw_new_count !== "") {
      hasAnyV5 = true;
      totNew += Number(p.ffw_new_count || 0);
      totExt += Number(p.ffw_ext_count || 0);
      totUpg += Number(p.ffw_upgrade_count || 0);
    }
    if (p.mpd_event_role === "PROACTIVE_INITIAL") {
      cInit++;
      const lv = Number(p.first_credit_ffw_lead_min ?? p.first_new_ffw_lead_min);
      if (Number.isFinite(lv)) initLeads.push(lv);
    } else if (p.mpd_event_role === "REACTIVE_LATE") cLate++;
    else if (p.mpd_event_role === "ONGOING_FOLLOWUP") cFup++;
    if (p.ff_tag === "LIKELY") likely++;
    const v = Number(p.pardig_peak_3hr_in);
    if (Number.isFinite(v)) p3s.push(v);
  });

  const hits = cEmg + cCon + cBase;
  document.getElementById("repCount").textContent = filteredFeatures.length;
  document.getElementById("repLikely").textContent = `likely ${likely}`;
  document.getElementById("repHit").textContent = filteredFeatures.length ? Math.round((100 * hits) / filteredFeatures.length) + "%" : "--";
  document.getElementById("repFfwTot").textContent = hasAnyV5 ? `${totNew}N / ${totExt}E / ${totUpg}U` : `${totFfw} FFWs`;
  document.getElementById("repRolesLbl").textContent = `Init ${cInit} | Late ${cLate} | Fup ${cFup}`;
  let medLeadTxt = "Init Lead: --";
  if (initLeads.length) {
    initLeads.sort((a, b) => a - b);
    const mid = Math.floor(initLeads.length / 2);
    const med = initLeads.length % 2 ? initLeads[mid] : (initLeads[mid - 1] + initLeads[mid]) / 2;
    medLeadTxt = `Init Lead: ${Math.round(med)}m`;
  }
  document.getElementById("repLeadLbl").textContent = medLeadTxt;
  document.getElementById("repPeak3").textContent = p3s.length ? Math.max(...p3s).toFixed(2) + '"' : "--";
  document.getElementById("repAvg3").textContent = p3s.length ? "avg " + (p3s.reduce((a,b)=>a+b,0)/p3s.length).toFixed(2) + '"' : "avg --";
  document.getElementById("cntEmg").textContent = cEmg;
  document.getElementById("cntCon").textContent = cCon;
  document.getElementById("cntBase").textContent = cBase;
  document.getElementById("cntNone").textContent = cNone;
  document.getElementById("listCountLbl").textContent = filteredFeatures.length;

  // Render list
  const listEl = document.getElementById("replayList");
  listEl.innerHTML = "";
  const selFeat = filteredFeatures.find(f => getMpdKey(f.properties || {}) === selectedMpdKey) || null;

  filteredFeatures.forEach(feat => {
    const p = feat.properties || {};
    const tier = getMpdTier(p);
    const meta = replayTierMeta(tier);
    const key = getMpdKey(p);
    const div = document.createElement("div");
    div.className = `replay-item ${meta.cls}${key === selectedMpdKey ? " selected" : ""}`;
    div.dataset.key = key;
    const rowFfw = (p.ffw_new_count !== undefined && p.ffw_new_count !== null && p.ffw_new_count !== "")
      ? `${p.ffw_new_count}N/${p.ffw_ext_count || 0}E/${p.ffw_upgrade_count || 0}U`
      : `FFW: ${p.ffw_issued_count}`;
    const rShort = p.mpd_event_role === "PROACTIVE_INITIAL" ? "INIT"
      : (p.mpd_event_role === "REACTIVE_LATE" ? "LATE"
      : (p.mpd_event_role === "ONGOING_FOLLOWUP" ? "FUP" : ""));
    const rTag = rShort ? ` | ${rShort}` : "";
    div.innerHTML = `<strong>${p.year} MPD #${p.mpd_num}</strong> &bull; ${p.ufvs_domain} <span style="float:right;color:${meta.color};font-weight:700;">${tier}</span><br/><span style="color:#9fb8ca;">${String(p.issue_utc || "").slice(0,10)}${rTag} | ${rowFfw} | 3h: ${p.pardig_peak_3hr_in}"</span>`;
    div.onclick = () => showReplayDetail(feat, true);
    listEl.appendChild(div);
  });

  if (focusOnly) {
    const target = selFeat || filteredFeatures[0] || null;
    if (target) showReplayDetail(target, fitMap);
    else replayLayer.clearLayers();
  } else {
    drawReplayFeatures(filteredFeatures);
    if (selFeat) replayHighlight.addData(selFeat);
    if (fitMap && filteredFeatures.length) {
      const b = replayLayer.getBounds();
      if (b.isValid()) map.fitBounds(b.pad(0.2));
    }
  }
}

// Initial boot in Live MetWatch mode (deferred so static fetch router at bottom is active first)
syncLiveVisibility();
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => refreshLiveLayers());
} else {
  setTimeout(() => refreshLiveLayers(), 0);
}

// =========================================================================
// HOURLY 12-MEMBER TLE MPD RECOMMENDER (6-HRRR + 6-RRFS' + _tleWn3HdrSuffix() + ') & REPLAY BADGE
// =========================================================================
var tlePayload = null;
var tleActiveWin = "ACT_NOW_0_6H";
var tlePollTimer = null;
var tleHeatGroup = null;
var tleCandGroup = null;
var tleLcGroup = null;

function _ensureTleGroups() {
  if (!tleHeatGroup && typeof map !== "undefined" && map) {
    tleHeatGroup = L.layerGroup().addTo(map);
    tleCandGroup = L.layerGroup().addTo(map);
    tleLcGroup = L.layerGroup().addTo(map);
  }
  return Boolean(tleHeatGroup && tleCandGroup && tleLcGroup);
}

function syncTleMapVisibility(visible) {
  if (!_ensureTleGroups()) return;
  const chk = document.getElementById("chk-tleOverlay");
  const want = visible && (!chk || chk.checked);
  if (want) {
    if (!map.hasLayer(tleHeatGroup)) tleHeatGroup.addTo(map);
    if (!map.hasLayer(tleCandGroup)) tleCandGroup.addTo(map);
  } else {
    if (map.hasLayer(tleHeatGroup)) map.removeLayer(tleHeatGroup);
    if (map.hasLayer(tleCandGroup)) map.removeLayer(tleCandGroup);
  }
  const chkLc = document.getElementById("chk-lcOverlay");
  const lcLegBox = document.getElementById("lcTierLegendBox");
  if (lcLegBox) lcLegBox.style.display = (!chkLc || chkLc.checked) ? "block" : "none";
  if (typeof updateLegend === "function") updateLegend();
  const wantLc = visible && (!chkLc || chkLc.checked);
  if (wantLc) {
    if (!map.hasLayer(tleLcGroup)) tleLcGroup.addTo(map);
  } else {
    if (map.hasLayer(tleLcGroup)) map.removeLayer(tleLcGroup);
  }
}

function selectTleWindow(winId) {
  tleActiveWin = winId;
  document.getElementById("tleBtn06")?.classList.toggle("active", winId === "ACT_NOW_0_6H");
  document.getElementById("tleBtn612")?.classList.toggle("active", winId === "PRE_STAGE_6_12H");
  renderTleRecommenderUI();
  renderTleOnMap();
}

function _tleHeatColor(pct) {
  if (pct >= 75) return "#ff17b8";
  if (pct >= 55) return "#ff2e2e";
  if (pct >= 35) return "#ff9100";
  return "#ffd54f";
}

function _tleCandColor(tier) {
  if (tier === "ISSUE_HIGH") return "#ff2299";
  if (tier === "LIKELY_MOD") return "#ff9800";
  return "#4fc3f7";
}

let _lcLivePayload = null;
let _lcLiveTimerStarted = false;

async function refreshLiveLightningCast() {
  const isStatic = Boolean(
    window.__IS_STATIC_MODE__ ||
    window.__STATIC_MODE__ ||
    (typeof IS_STATIC_DEMO !== "undefined" && IS_STATIC_DEMO)
  );
  try {
    if (isStatic) {
      const resp = await fetch(`./data/live_layers_snapshot.json?t=${Date.now()}`, { cache: "no-store" });
      if (!resp.ok) return;
      const snap = await resp.json();
      const lc = snap && snap.lightningcast;
      if (lc && lc.ok && lc.geojson) {
        _lcLivePayload = lc;
        if (typeof renderTleOnMap === "function") renderTleOnMap();
      }
      return;
    }
    const resp = await fetch("/api/lightningcast", { cache: "no-store" });
    if (!resp.ok) return;
    const d = await resp.json();
    if (d && d.ok && d.geojson) {
      _lcLivePayload = d;
      if (typeof renderTleOnMap === "function") renderTleOnMap();
    }
  } catch (e) {}
}

function _tleWn3HdrSuffix() {
  try {
    const p = (typeof tlePayload !== "undefined" && tlePayload) ? tlePayload : {};
    const f = p.feeds || {};
    const wins = p.windows || {};
    const wKey = (typeof tleActiveWin !== "undefined" && tleActiveWin && wins[tleActiveWin]) ? tleActiveWin : Object.keys(wins)[0];
    const w = (wKey ? wins[wKey] : null) || {};
    const nh = Number(w.n_hrrr ?? p.n_hrrr ?? 6);
    const nr = Number(w.n_rrfs ?? p.n_rrfs ?? 6);
    const explicitWn3 = w.n_wn3 ?? p.n_wn3 ?? f.n_wn3;
    const nW = (explicitWn3 != null) ? Number(explicitWn3) : Math.max(0, Number(w.n_members ?? 0) - nh - nr);
    if (nW > 0) {
      const cycM = String(f.wn3_init_utc || "").match(/[T ]([0-9]{2})(?::[0-9]{2})?Z/);
      const cycTag = cycM ? ` [${cycM[1]}Z]` : "";
      return ` + ${nW} WN3${cycTag}`;
    }
  } catch (e) {}
  return "";
}

function toggleKeyLc(on) {
  const chk = document.getElementById("chk-lcOverlay");
  if (chk) chk.checked = Boolean(on);
  if (typeof renderTleOnMap === "function") renderTleOnMap();
  if (typeof updateLegend === "function") updateLegend();
}

function _formatLcUtcShort(ts) {
  const s = String(ts || "").trim();
  const m = s.match(/([0-9]{2}):([0-9]{2})(?::[0-9]{2})?$/);
  if (m) return `${m[1]}:${m[2]}Z`;
  const m2 = s.match(/([0-9]{2})([0-9]{2})[0-9]{2}$/);
  return m2 ? `${m2[1]}:${m2[2]}Z` : "";
}

function _lcTsDigits(ts) {
  const d = String(ts || "").replace(/[^0-9]/g, "");
  return d.length >= 10 ? d.slice(0, 14) : "";
}

function _renderLightningCastOnMap(isLiveVis) {
  if (!_ensureTleGroups()) return;
  if (!_lcLiveTimerStarted) {
    _lcLiveTimerStarted = true;
    refreshLiveLightningCast();
    setInterval(refreshLiveLightningCast, 120000);
  }
  tleLcGroup.clearLayers();
  const lcSpan = document.getElementById("lcMetaSpan");
  const isStatic = Boolean(
    window.__IS_STATIC_MODE__ ||
    window.__STATIC_MODE__ ||
    (typeof IS_STATIC_DEMO !== "undefined" && IS_STATIC_DEMO)
  );
  const tleRawTs = tlePayload?.feeds?.lightningcast_utc || tlePayload?.lightningcast_geojson?.features?.[0]?.properties?.VALID_UTC || "";
  const liveRawTs = (_lcLivePayload && _lcLivePayload.ok && _lcLivePayload.geojson) ? String(_lcLivePayload.valid_utc || "") : "";
  const liveNum = _lcTsDigits(liveRawTs);
  const tleNum = _lcTsDigits(tleRawTs);
  const useLive = Boolean(_lcLivePayload && _lcLivePayload.ok && _lcLivePayload.geojson && (!tleNum || !liveNum || liveNum >= tleNum));
  const lcGj = useLive ? _lcLivePayload.geojson : tlePayload?.lightningcast_geojson;
  const rawFeats = lcGj?.features || [];
  const feats = [...rawFeats].sort((a, b) => Number(a?.properties?.PROBABILITY || 0) - Number(b?.properties?.PROBABILITY || 0));
  const rawTs = useLive ? _lcLivePayload.valid_utc : tleRawTs;
  const shortTs = _formatLcUtcShort(rawTs);
  if (lcSpan) {
    const ok = useLive || !!tlePayload?.feeds?.lightningcast_ok;
    lcSpan.textContent = ok ? `${shortTs ? shortTs + " | " : ""}${feats.length} contours` : "NA";
    const srcLbl = useLive ? (isStatic ? "15-min live snapshot" : "live 2-min sync") : "hourly TLE snapshot";
    lcSpan.title = rawTs ? `LightningCast v2 valid ${rawTs} UTC (${srcLbl})` : "";
  }
  const chkLc = document.getElementById("chk-lcOverlay");
  const lcLegBox = document.getElementById("lcTierLegendBox");
  if (lcLegBox) lcLegBox.style.display = (!chkLc || chkLc.checked) ? "block" : "none";
  if (typeof updateLegend === "function") updateLegend();
  if (!isLiveVis || !feats.length || (chkLc && !chkLc.checked)) {
    if (map.hasLayer(tleLcGroup)) map.removeLayer(tleLcGroup);
    return;
  }
  const sortedGj = { type: "FeatureCollection", features: feats };
  const lcLayer = L.geoJSON(sortedGj, {
    style: feat => {
      const p = Number(feat?.properties?.PROBABILITY || 0);
      if (p >= 90) return { color: "#e040fb", weight: 2.5, opacity: 0.98, fill: false };
      if (p >= 70) return { color: "#ff1744", weight: 2.2, opacity: 0.95, fill: false };
      if (p >= 50) return { color: "#ff6d00", weight: 1.8, opacity: 0.92, fill: false };
      if (p >= 30) return { color: "#ffca28", weight: 1.4, opacity: 0.85, fill: false };
      return { color: "#fff176", weight: 1.1, opacity: 0.72, dashArray: "4 3", fill: false };
    },
    onEachFeature: (feat, lyr) => {
      const p = Number(feat?.properties?.PROBABILITY || 0);
      const tStr = shortTs ? ` @ ${shortTs}` : "";
      lyr.bindTooltip(`LightningCast v2: ${p}% (60-min CI${tStr})`, { sticky: true });
    }
  });
  lcLayer.addTo(tleLcGroup);
  if (!map.hasLayer(tleLcGroup)) tleLcGroup.addTo(map);
}

// The static site must not treat the last successful snapshot as a current forecast indefinitely.
function _tlePublicAvailability(payload, win, nowMs = Date.now()) {
  if (!window.__STATIC_MODE__ && !window.__IS_STATIC_MODE__) return "";
  if (!payload || !win) return "UNAVAILABLE — no TLE window";
  const base = Date.parse(payload.base_hour_utc || "");
  const generated = Date.parse(payload.generated_utc || "");
  const end = Date.parse(win.valid_end_utc || "");
  if (![base, generated, end].every(Number.isFinite) || base > nowMs || generated > nowMs)
    return "UNAVAILABLE — invalid forecast timestamps";
  if (nowMs >= end) return "EXPIRED — forecast valid period ended";
  if (nowMs - base >= 7200000) return "STALE — no recent hourly TLE update";
  if (!Number.isFinite(win.n_members) || win.n_members <= 0) return "UNAVAILABLE — no usable TLE members";
  return "";
}
var _tleAvailabilityRendered = "";
function renderTleOnMap() {
  if (!_ensureTleGroups()) return;
  tleHeatGroup.clearLayers();
  tleCandGroup.clearLayers();
  const isLiveVis = activeTab === "live" || !document.getElementById("pauseLiveChk")?.checked;
  _renderLightningCastOnMap(isLiveVis);
  const chk = document.getElementById("chk-tleOverlay");
  if (!tlePayload || !isLiveVis || (chk && !chk.checked)) {
    syncTleMapVisibility(false);
    return;
  }
  syncTleMapVisibility(true);
  const win = (tlePayload.windows || {})[tleActiveWin];
  if (!win || _tlePublicAvailability(tlePayload, win)) return;

  const cells = win.heatmap_cells || [];
  for (let i = 0; i < cells.length; i++) {
    const [lat, lon, exPct] = cells[i];
    const col = _tleHeatColor(exPct);
    const opac = Math.min(0.55, 0.16 + (exPct / 100.0) * 0.38);
    L.rectangle([[lat - 0.05, lon - 0.05], [lat + 0.05, lon + 0.05]], {
      stroke: false,
      fillColor: col,
      fillOpacity: opac,
      interactive: false,
    }).addTo(tleHeatGroup);
  }

  const cands = win.candidates || [];
  cands.forEach(c => {
    const col = _tleCandColor(c.rec_tier);
    const ms = c.ml_summary || {};
    const qs = c.qpf_summary || {};
    const layer = L.geoJSON(c.geojson, {
      style: {
        color: col,
        weight: c.rec_tier === "ISSUE_HIGH" ? 3 : 2.2,
        dashArray: "7 5",
        fillColor: col,
        fillOpacity: 0.08,
      },
    });
    layer.bindTooltip(
      `<b>#${c.rank} ${c.rec_label}</b> (${c.ufvs_domain})<br>` +
      `ML Any: <b>${ms.mean_any_pct}%</b> | Con+: <b>${ms.mean_con_pct}%</b> | FFE: <b>${ms.mean_ffe_pct}%</b><br>` +
      `TLE: ${ms.any_support}/${c.n_members} (H:${ms.hrrr_support} R:${ms.rrfs_support}${ms.wn3_support && !String(ms.wn3_support).endsWith('/0') ? ' W:' + ms.wn3_support : ''}) | 3h: ${qs.med_peak_3hr_in}" | FFG: ${qs.med_ffg_pct}%` + ((c.hydro_surface && c.hydro_surface.soil_flag && c.hydro_surface.soil_flag !== "NA") ? `<br>Soil: <b>${c.hydro_surface.soil_flag}</b> (${c.hydro_surface.soil_mean_pct}%) | Urban: <b>${c.hydro_surface.urban_flag}</b> (p95 ${c.hydro_surface.urban_p95_pct ?? c.hydro_surface.urban_max_pct}%)` : ""),
      { sticky: true }
    );
    layer.on("click", () => {
      if (!drawing) zoomTleCandidate(c.id);
    });
    layer.addTo(tleCandGroup);
  });
}

function zoomTleCandidate(candId) {
  const win = (tlePayload?.windows || {})[tleActiveWin];
  if (_tlePublicAvailability(tlePayload, win)) return;
  const c = (win?.candidates || []).find(x => x.id === candId);
  if (!c) return;
  const b = L.geoJSON(c.geojson).getBounds();
  if (b.isValid()) map.fitBounds(b.pad(0.65));
}

async function loadTleCandidateIntoEvaluator(candId) {
  const win = (tlePayload?.windows || {})[tleActiveWin];
  if (_tlePublicAvailability(tlePayload, win)) return;
  const c = (win?.candidates || []).find(x => x.id === candId);
  if (!c) return;
  const box = document.getElementById("latlonInput");
  if (box) box.value = c.latlon_wpc || "";
  const qs = c.qpf_summary || {};
  const qpfInputs = {
    source: `TLE Median (${win?.label || tleActiveWin})`,
    peak_1hr_in: qs.med_peak_1hr_in,
    peak_3hr_in: qs.med_peak_3hr_in,
    total_max_in: qs.med_total_max_in,
    total_mean_in: qs.med_total_mean_in,
    frac_ge_1in_pct: qs.med_area_ge1_pct != null ? qs.med_area_ge1_pct : 35,
    duration_hr: 6,
    preexisting_ffw: c.active_ffw_count || 0,
    prior_3h_ffw: (c.prior_3h_ffw_count != null ? c.prior_3h_ffw_count : (c.active_ffw_count || 0)),
    prior_mpd_24h: c.active_mpd_count || 0,
  };
  window.lastTleCandidate = c;
  await runEvaluate({ latlon: c.latlon_wpc, qpf_inputs: qpfInputs }, false);
  lastPayload = { latlon: c.latlon_wpc };
  const setVal = (id, v) => { const el = document.getElementById(id); if (el && v != null) el.value = v; };
  setVal("mlP1", qs.med_peak_1hr_in);
  setVal("mlP3", qs.med_peak_3hr_in);
  setVal("mlTot", qs.med_total_max_in);
  setVal("mlF1", qpfInputs.frac_ge_1in_pct);
  setVal("mlDur", 6);
  setVal("mlPre", c.active_ffw_count || 0);
  document.getElementById("status").textContent =
    `Loaded TLE Candidate #${c.rank} (${c.ufvs_domain}, ${c.valid_start_utc.slice(11,16)}-${c.valid_end_utc.slice(11,16)}) into Evaluator.`;
}

function renderTleRecommenderUI() {
  const metaEl = document.getElementById("tleFeedMeta");
  const qEl = document.getElementById("tleQueueBox");
  const validEl = document.getElementById("tleValidSpan");
  if (!tlePayload) return;

  const feeds = tlePayload.feeds || {};
  const win = (tlePayload.windows || {})[tleActiveWin];
  const nH = win ? win.n_hrrr : (feeds.hrrr_cycles || []).length;
  const nR = win ? win.n_rrfs : (feeds.rrfs_cycles || []).length;
  const baseZ = (tlePayload.base_hour_utc || "").replace("T", " ");
  metaEl.innerHTML =
    `Base <b>${baseZ}</b> &middot; <b>${nH} HRRR + ${nR} RRFS${_tleWn3HdrSuffix()}</b> &middot; FFG <b>${(feeds.wpc_ffg || "NA").replace("5kmffg_","").replace(".grb2","")}Z</b> &middot; MRMS <b>${(feeds.mrms_3h_utc || "NA").slice(-5)}</b> &middot; Soil <b>${(feeds.hrrr_soil_utc || "NA").slice(-3)}</b>`;

  if (!win) {
    qEl.innerHTML = "No window data available.";
    return;
  }
  validEl.textContent = `${(win.valid_start_utc || "").slice(11,16)}-${(win.valid_end_utc || "").slice(11,16)} (${win.n_members}m)`;

  const availability = _tlePublicAvailability(tlePayload, win);
  _tleAvailabilityRendered = availability;
  if (availability) {
    validEl.textContent += " • NOT LIVE";
    qEl.innerHTML = '<div style="padding:8px;border:1px solid #ff7777;color:#ff9999;background:#2a1820;border-radius:4px;"><b>' + availability + '</b><br>Last TLE base: ' + baseZ + '. Recommendations hidden until fresh guidance arrives.</div>';
    return;
  }
  if ((window.__STATIC_MODE__ || window.__IS_STATIC_MODE__) && win.n_members < 12) {
    validEl.textContent += " • PARTIAL MEMBERS";
  }
  const cands = win.candidates || [];
  if (!cands.length) {
    qEl.innerHTML = `<div style="padding:8px;background:#08121c;border-radius:4px;border:1px solid rgba(255,255,255,0.08);color:#8fc7a3;">
      <b>Quiet CONUS (${win.label}):</b> No coherent TLE corridors exceed the flash-flood clustering threshold across ${win.n_members} members.
    </div>`;
    return;
  }

  qEl.innerHTML = cands.map(c => {
    const ms = c.ml_summary || {};
    const qs = c.qpf_summary || {};
    const hs = c.hydro_surface || {};
    const fh = c.flash_hydro || {};
    const me = c.meso_env || {};
    const lc = c.lightningcast || {};
    const sCls = hs.soil_flag === "SATURATED" ? "hot" : (hs.soil_flag === "MOIST" ? "cool" : "mute");
    const uCls = hs.urban_flag === "HIGH URBAN" ? "warm" : (hs.urban_flag === "URBAN/METRO" ? "cool" : "mute");
    const fCls = fh.flag === "EXTREME" ? "hot" : (fh.flag === "HIGH" ? "warm" : (fh.flag === "ELEVATED" ? "cool" : "mute"));
    const lCls = (lc.lc_max_prob_pct || 0) >= 50 ? "hot" : ((lc.lc_max_prob_pct || 0) >= 25 ? "warm" : ((lc.lc_max_prob_pct || 0) >= 10 ? "cool" : "mute"));
    const soilBadge = hs.soil_mean_pct != null
      ? `<span class="tle-flag ${sCls}">SOIL ${hs.soil_flag} (${hs.soil_mean_pct}% &middot; p90 ${hs.soil_p90_pct}%)</span>`
      : "";
    const urbBadge = (hs.urban_p95_pct != null || hs.urban_max_pct != null)
      ? `<span class="tle-flag ${uCls}">${hs.urban_flag} (p95 ${hs.urban_p95_pct ?? hs.urban_max_pct}% &middot; avg ${hs.urban_mean_pct}%)</span>`
      : "";
    const flashBadge = (fh.crest_max != null || fh.ffgmax_max_pct != null)
      ? `<span class="tle-flag ${fCls}" title="MRMS FLASH 1-km block-max hydrology">FLASH ${fh.flag} (CREST ${fh.crest_max ?? "--"} &middot; FFG ${fh.ffgmax_max_pct ?? "--"}% &middot; ARI ${fh.arimax_max_yr ?? "--"}y)</span>`
      : "";
    const lcBadge = (lc.lc_status && lc.lc_status !== "UNAVAILABLE" && (lc.lc_max_prob_pct || 0) >= 10)
      ? `<span class="tle-flag ${lCls}" title="NOAA/CIMSS LightningCast v2 (GOES ABI + MRMS) 60-min CI">LCv2 ${lc.lc_max_prob_pct}% (${lc.lc_status})</span>`
      : "";
    const mesoLine = (me.pwat_mm_max != null || me.mucape_max != null)
      ? `<br><b>Meso (HRRR f00):</b> PWAT ${me.pwat_mm_max ?? "--"}mm (${me.pwat_pct_max ?? "--"}%) &middot; CAPE ${me.mucape_max ?? "--"} &middot; MFC ${me.mfc850_max != null ? (me.mfc850_max >= 0 ? "+" : "") + me.mfc850_max : "--"} &middot; Corfidi ${me.corfidi_kt_min ?? "--"}kt`
      : "";
    const ws = c.wn3_stack || {};
    const wn3Badge = ws.active ? (() => {
      const fl = ws.agreement_flag || "ACTIVE";
      const bg = fl === "LOCKED_IN" ? "#1b5e20" : (fl === "WN3_WETTER_SIGNAL" ? "#6d28d9" : (fl === "CAM_WETTER_UNCERTAIN" ? "#9a6700" : "#1f3a52"));
      const fg = fl === "LOCKED_IN" ? "#c8e6c9" : (fl === "WN3_WETTER_SIGNAL" ? "#ede9fe" : (fl === "CAM_WETTER_UNCERTAIN" ? "#fff3cd" : "#cfe8ff"));
      const lbl = fl === "LOCKED_IN" ? "WN3+CAM LOCKED" : (fl === "WN3_WETTER_SIGNAL" ? "WN3 WETTER" : (fl === "CAM_WETTER_UNCERTAIN" ? "CAM WETTER" : "WN3 ACTIVE"));
      return `<span style="display:inline-block;padding:1px 6px;border-radius:3px;font-size:9.5px;font-weight:700;background:${bg};color:${fg};margin-right:4px;">${lbl}</span>`;
    })() : "";
    const wn3Line = ws.active
      ? `<br><b>WN3 (0.1&deg; PARDIG):</b> 3h p90 ${ws.wn3_max_3hr_p90_in}" &middot; 6h p90 ${ws.wn3_max_6hr_p90_in}" &middot; &Delta;CAM ${ws.wn3_vs_cam_3h_diff_in >= 0 ? "+" : ""}${ws.wn3_vs_cam_3h_diff_in}"${ws.precip_phase ? " &middot; " + ws.precip_phase : ""}`
      : "";
    const flagStrip = (soilBadge || urbBadge || flashBadge || lcBadge || wn3Badge) ? `<div class="tle-flags">${wn3Badge}${flashBadge}${lcBadge}${soilBadge}${urbBadge}</div>` : "";
    const memRows = (c.members || []).map(m =>
      `<tr><td>${m.model} ${String(m.cycle).slice(-4)}Z</td><td>${m.any_pct}%</td><td>${m.con_pct}%</td><td>${m.peak_3hr_in}"</td><td>${m.max_ffg_pct}%</td></tr>`
    ).join("");
    return `
      <div class="tle-cand tier-${c.rec_tier}">
        <div class="tle-cand-hdr">
          <span><span class="tle-pill ${c.rec_tier}">#${c.rank} ${c.rec_label}</span> <b style="color:#eaf6ff;font-size:11.5px;margin-left:3px;">${c.ufvs_domain}</b></span>
          <span class="tle-status-tag">${c.mpd_status}</span>
        </div>
        <div class="tle-mini-grid">
          <div class="tle-mini-box"><div class="l">ANY FFW</div><div class="v" style="color:${ms.mean_any_pct>=37?'#ff9800':'#dce8f2'};">${ms.mean_any_pct}%</div><div class="s">p75 ${ms.p75_any_pct}%</div></div>
          <div class="tle-mini-box"><div class="l">CON+FFE</div><div class="v" style="color:${ms.mean_con_pct>=37?'#ff5252':'#dce8f2'};">${ms.mean_con_pct}%</div><div class="s">p75 ${ms.p75_con_pct}%</div></div>
          <div class="tle-mini-box"><div class="l">FFE</div><div class="v" style="color:${ms.mean_ffe_pct>=14?'#ff66ff':'#dce8f2'};">${ms.mean_ffe_pct}%</div><div class="s">p75 ${ms.p75_ffe_pct}%</div></div>
        </div>
        <div class="tle-meta-line">
          <b>ML &ge;37% Support:</b> ${ms.any_support}/${c.n_members} (HRRR ${ms.hrrr_support} &middot; RRFS ${ms.rrfs_support}${ms.wn3_support && ms.wn3_support !== "0/0" ? " &middot; WN3 " + ms.wn3_support : ""})<br>
          <b>QPF (Med 0.1&deg;):</b> 1h ${qs.med_peak_1hr_in}" &middot; 3h ${qs.med_peak_3hr_in}" &middot; 6h ${qs.med_total_max_in}" &middot; <b>FFG ${qs.med_ffg_pct}%</b><br>
          <b>Obs MRMS 3h:</b> ${qs.mrms_3hr_max_in}" &middot; <b>CPC 7d:</b> ${c.cpc_ant_7d_in}" &middot; <b>Center:</b> ${c.centroid[0]}N, ${c.centroid[1]}W${mesoLine}${wn3Line}
        </div>
        ${flagStrip}
        <div class="row" style="margin-top:5px;">
          <button class="sec" style="padding:4px 7px;font-size:10.5px;" onclick="zoomTleCandidate('${c.id}')">Zoom</button>
          <button style="padding:4px 7px;font-size:10.5px;" onclick="loadTleCandidateIntoEvaluator('${c.id}')">Load into Evaluator</button>
        </div>
        <details style="margin-top:5px;">
          <summary style="cursor:pointer;font-size:10px;color:#7ec8f2;">Per-Member Breakdown (${c.n_members} cycles)</summary>
          <table class="tle-mem-tbl">
            <thead><tr><th>Member</th><th>Any</th><th>Con+</th><th>3h"</th><th>FFG</th></tr></thead>
            <tbody>${memRows}</tbody>
          </table>
        </details>
      </div>`;
  }).join("");
}

async function refreshTleRecommender(forceRefresh = false) {
  const btn = document.getElementById("tleRefreshBtn");
  const metaEl = document.getElementById("tleFeedMeta");
  try {
    const url = forceRefresh ? "/api/tle_recommender?refresh=1" : "/api/tle_recommender";
    const r = await fetch(url, { cache: "no-store" });
    const d = await r.json();
    if (d.payload) {
      const prevGen = tlePayload ? tlePayload.generated_utc : null;
      const prevBase = tlePayload ? tlePayload.base_hour_utc : null;
      tlePayload = d.payload;
      if (forceRefresh || d.payload.generated_utc !== prevGen || d.payload.base_hour_utc !== prevBase || _tlePublicAvailability(tlePayload, (tlePayload.windows || {})[tleActiveWin]) !== _tleAvailabilityRendered) {
        renderTleRecommenderUI();
        renderTleOnMap();
        if (typeof refreshTleVerification === "function") refreshTleVerification(false);
      }
    }
    if (d.running) {
      if (btn) { btn.disabled = true; btn.textContent = "Scanning..."; }
      if (metaEl && !d.payload) metaEl.textContent = "Running 12-member HRRR+RRFS" + _tleWn3HdrSuffix() + " TLE scan (~10-30s)...";
      clearTimeout(tlePollTimer);
      tlePollTimer = setTimeout(() => refreshTleRecommender(false), 4000);
    } else {
      if (btn) { btn.disabled = false; btn.textContent = "Refresh TLE"; }
      if (d.last_error && metaEl) metaEl.textContent = "TLE Refresh Error: " + d.last_error;
    }
  } catch (err) {
    if (btn) { btn.disabled = false; btn.textContent = "Refresh TLE"; }
    if (metaEl) metaEl.textContent = "TLE fetch failed: " + err;
  }
}

function updateAdvFilterBadge() {
  const badge = document.getElementById("advFilterBadge");
  if (!badge) return;
  let active = 0;
  if ((document.getElementById("mlFilter")?.value || "ALL") !== "ALL") active++;
  if ((document.getElementById("seasonTagFilter")?.value || "ALL") !== "ALL") active++;
  if ((document.getElementById("roleFilter")?.value || "ALL") !== "ALL") active++;
  if (document.getElementById("focusOnlyChk")?.checked) active++;
  badge.textContent = active === 0 ? "0 active" : `${active} active`;
  badge.classList.toggle("hot", active > 0);
}

refreshTleRecommender(false);
setInterval(() => { if (activeTab === "live") refreshTleRecommender(false); }, 600000);
setInterval(() => {
  if (!tlePayload || !(window.__STATIC_MODE__ || window.__IS_STATIC_MODE__)) return;
  const state = _tlePublicAvailability(tlePayload, (tlePayload.windows || {})[tleActiveWin]);
  if (state !== _tleAvailabilityRendered) { renderTleRecommenderUI(); renderTleOnMap(); }
}, 30000);

function syncScarsVisibility() {
  if (typeof scarLayer === "undefined" || !scarLayer || typeof map === "undefined" || !map) return;
  const chk = document.getElementById("chk-scars");
  const isLiveVis = activeTab === "live" || !document.getElementById("pauseLiveChk")?.checked;
  const want = isLiveVis && Boolean(chk && chk.checked);
  if (want) {
    if (!map.hasLayer(scarLayer)) scarLayer.addTo(map);
  } else {
    if (map.hasLayer(scarLayer)) map.removeLayer(scarLayer);
  }
}

if (typeof syncLiveVisibility === "function" && !syncLiveVisibility._scarsWrapped) {
  const _baseSyncLive = syncLiveVisibility;
  syncLiveVisibility = function() {
    _baseSyncLive.apply(this, arguments);
    syncScarsVisibility();
  };
  syncLiveVisibility._scarsWrapped = true;
}
syncScarsVisibility();

// Keep compact WN3 status pill synced whenever wn3Box text updates
(function() {
  const box = document.getElementById("wn3Box");
  const pill = document.getElementById("wn3StatusPill");
  if (!box || !pill || typeof MutationObserver === "undefined") return;
  const syncPill = () => {
    const t = (box.textContent || "").toUpperCase();
    if (window.__IS_STATIC_MODE__ || window.__STATIC_MODE__ || t.includes("LOCAL SERVER ONLY")) {
      pill.textContent = "LOCAL SERVER ONLY";
      pill.style.background = "rgba(240,196,108,0.14)";
      pill.style.color = "#f0c46c";
      pill.style.border = "1px solid rgba(240,196,108,0.45)";
      return;
    }
    if (t.includes("READY") || t.includes("LIVE") || t.includes("AVAILABLE") || t.includes("ACTIVE") || t.includes("EXCEEDS") || t.includes("CALIBRATOR ACTIVE")) {
      pill.textContent = window.__WN3_PILL_LABEL__ || "LIVE";
      pill.style.background = "#1b5e20";
      pill.style.color = "#c8e6c9";
    } else if (t.includes("ERROR") || t.includes("FAIL")) {
      pill.textContent = "ERROR";
      pill.style.background = "#7f1d1d";
      pill.style.color = "#fecaca";
    } else {
      pill.textContent = "PENDING";
      pill.style.background = "#1c3247";
      pill.style.color = "#bfe6ff";
    }
  };
  new MutationObserver(syncPill).observe(box, { childList: true, subtree: true, characterData: true });
})();

function _fmtVerifTier(r) {
  const raw = String((r && (r.rec_tier || r.tier)) || "").trim();
  const up = raw.toUpperCase();
  if (!up) return `<span style="color:#8fa8bc;">--</span>`;
  if (up.includes("WATCH") || up.includes("MONITOR")) {
    return `<span style="color:#7dd3fc;font-weight:600;white-space:nowrap;" title="${raw}">WATCH</span>`;
  }
  if (up.includes("LIKELY") && !up.includes("RECOMMEND") && !up.includes("ISSUE") && !up.includes("HIGH")) {
    return `<span style="color:#fde047;font-weight:700;white-space:nowrap;" title="${raw}">LIKELY</span>`;
  }
  if (
    up.includes("RECOMMEND") || up.includes("ISSUE") || up.includes("HIGH") ||
    up.includes("STRONG") || up.includes("IMMEDIATE") || up.includes("ALERT") ||
    up.includes("PRIORITY") || up.includes("EXTREME") || up.includes("ACTION") ||
    up.includes("MPD")
  ) {
    return `<span style="color:#ffb74d;font-weight:700;white-space:nowrap;" title="${raw}">MPD REC</span>`;
  }
  return `<span style="color:#ffb74d;font-weight:700;white-space:nowrap;" title="${raw}">${up.slice(0, 8)}</span>`;
}

async function refreshTleVerification(forceRefresh = false) {
  const sumEl = document.getElementById("tleVerifSummary");
  const btn = document.getElementById("vRefreshBtn");
  try {
    if (btn && forceRefresh) { btn.disabled = true; btn.textContent = "Verifying..."; }
    const url = forceRefresh ? "/api/tle_verification?refresh=1" : "/api/tle_verification";
    const r = await fetch(url, { cache: "no-store" });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    const comp = d.completed_candidates || 0;
    const pend = d.pending_candidates || 0;
    const scans = d.archived_scans || 0;
    const ts = d.tier_stats || {};
    const act = ts.ACTIONABLE || {};
    const rec = ts.ISSUE_HIGH || {};
    const lik = ts.LIKELY_MOD || {};
    const wat = ts.MONITOR_LOW || {};
    const pod = d.conus_ffw_pod || {};

    const hitAct = act.hit_rate_pct != null ? `${act.hit_rate_pct}%` : (d.any_ffw_hit_rate_pct != null ? `${d.any_ffw_hit_rate_pct}%` : "--");
    const hitAll = d.any_ffw_hit_rate_pct != null ? `${d.any_ffw_hit_rate_pct}%` : "--";
    const podAny = pod.pod_any_pct != null ? `${pod.pod_any_pct}%` : "--";
    const podAct = pod.pod_actionable_pct != null ? `${pod.pod_actionable_pct}%` : "--";
    const totFfw = pod.total_conus_ffw != null ? pod.total_conus_ffw : 0;
    const missFfw = pod.missed_count != null ? pod.missed_count : 0;
    const brier = d.brier_any_ffw != null ? Number(d.brier_any_ffw).toFixed(3) : "--";

    if (sumEl) {
      sumEl.textContent = `FF.W Verification Scorecard (Rec ${hitAct} · POD ${podAny} · Miss ${missFfw} · Brier ${brier})`;
    }
    const setT = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setT("vHitAny", hitAct);
    setT("vCompSub", act.total ? `${act.hits}/${act.total} rec · All ${hitAll}` : `${comp} done`);
    setT("vHitCon", podAny);
    setT("vPendSub", totFfw ? `${pod.captured_any}/${totFfw} FFW (${missFfw} miss)` : `0 CONUS FFW`);
    setT("vBrier", brier);
    setT("vScansSub", `${scans} scans · ${pend} pend`);
    setT("vCheckedMeta", d.checked_utc ? `IEM FF.W checked ${d.checked_utc.slice(11, 16)}Z` : "IEM FF.W archive");

    const tierEl = document.getElementById("vTierStrip");
    if (tierEl) {
      const fTier = (lbl, obj, col) => {
        if (!obj || !obj.total) return `<span style="color:#8fa8bc;">${lbl}: 0</span>`;
        return `<span style="color:${col};font-weight:700;">${lbl}</span> ${obj.hits}/${obj.total} (${obj.hit_rate_pct}%)`;
      };
      tierEl.innerHTML =
        `${fTier("MPD REC", rec, "#ffb74d")} &middot; ` +
        `${fTier("LIKELY", lik, "#fde047")} &middot; ` +
        `${fTier("WATCH", wat, "#7dd3fc")}` +
        (totFfw ? `<br><span style="color:#8fa8bc;">Actionable POD (REC+LIK):</span> <b>${podAct}</b> (${pod.captured_actionable}/${totFfw} CONUS FF.W)` : "");
    }

    const rows = (d.results || []).slice().reverse().slice(0, 60);
    const tblEl = document.getElementById("vTableBox");
    if (tblEl) {
      if (!rows.length) {
        tblEl.innerHTML = `<div style="font-size:10px;color:#8fa8bc;margin-top:4px;">No completed 6-hr windows yet (${pend} pending).</div>`;
      } else {
        const trs = rows.map(x => {
          const c = x.centroid || [0, 0];
          const cls = x.hit_any ? "v-hit" : "v-miss";
          const tag = x.hit_any ? `HIT (${x.obs_any_ffw})` : "MISS";
          const wTip = `${x.window_kind || ""} (${x.valid_window || ""})`;
          const fTip = (x.matched_wfos && x.matched_wfos.length) ? x.matched_wfos.join(", ") : "";
          return `<tr><td title="${wTip}">${(x.base_hour_utc || "").slice(11, 16)}</td><td>${_fmtVerifTier(x)}</td><td>${c[0]}N,${c[1]}W</td><td>${x.pred_any_pct}%</td><td class="${cls}" title="${fTip}">${tag}</td></tr>`;
        }).join("");
        tblEl.innerHTML = `<table class="verif-tbl"><thead><tr><th>Base</th><th>Tier</th><th>Center</th><th>Pred</th><th>Obs FF.W</th></tr></thead><tbody>${trs}</tbody></table>`;
      }
    }

    const missEl = document.getElementById("vMissedBox");
    if (missEl) {
      const mList = pod.missed_events || [];
      if (!totFfw) {
        missEl.innerHTML = "";
      } else if (!mList.length) {
        missEl.innerHTML = `<div style="font-size:9.5px;color:#7ee787;padding:3px 6px;border-radius:4px;background:rgba(126,231,135,0.08);border:1px solid rgba(126,231,135,0.25);">Uncaptured CONUS FF.W (0-6h): <b>0 missed</b> (${totFfw}/${totFfw} covered)</div>`;
      } else {
        const items = mList.slice().reverse().map(m => {
          const tUtc = (m.issue_utc || "").slice(5, 16).replace("T", " ") + "Z";
          const rsn = m.miss_reason === "NO_BOX" ? "NO BOX" : "OUTSIDE BOX";
          const sev = m.is_ffe ? " [FFE]" : (m.is_con ? " [CON]" : "");
          return `<div style="display:flex;justify-content:space-between;gap:4px;font-size:9.5px;padding:2px 0;border-top:1px solid rgba(255,255,255,0.06);">` +
            `<span><b style="color:#ff8a80;">${m.label}${sev}</b> &middot; ${tUtc}</span>` +
            `<span style="color:#b8d0e2;">${m.centroid[0]}N,${m.centroid[1]}W <span style="color:#ff8a80;font-weight:700;">${rsn}</span></span>` +
            `</div>`;
        }).join("");
        missEl.innerHTML =
          `<div style="padding:4px 6px;border-radius:4px;background:rgba(255,82,82,0.10);border:1px solid rgba(255,82,82,0.35);">` +
          `<div style="font-size:9.5px;font-weight:700;color:#ff8a80;margin-bottom:2px;">Uncaptured / Missed CONUS FF.W (${mList.length}/${totFfw})</div>` +
          `<div style="max-height:95px;overflow-y:auto;">${items}</div>` +
          `</div>`;
      }
    }
  } catch (err) {
    if (sumEl) sumEl.textContent = "FF.W Verification Scorecard (unavailable)";
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Verify Now"; }
  }
}


setInterval(() => {
  const paused = (typeof activeTab !== "undefined" && activeTab === "replay") && document.getElementById("pauseLiveChk")?.checked;
  if (!paused && typeof refreshTleRecommender === "function") {
    refreshTleRecommender(false);
  }
}, 60000);

function clearMpdDraft() {
  const box = document.getElementById("mpdDraftBox");
  const copyBtn = document.getElementById("copyMpdBtn");
  const clrBtn = document.getElementById("clearMpdBtn");
  if (box) { box.value = ""; box.style.display = "none"; }
  if (copyBtn) copyBtn.style.display = "none";
  if (clrBtn) clrBtn.style.display = "none";
}

function generateMpdDraft() {
  const d = window.lastEvalData;
  const box = document.getElementById("mpdDraftBox");
  const copyBtn = document.getElementById("copyMpdBtn");
  const clrBtn = document.getElementById("clearMpdBtn");
  if (!d) {
    document.getElementById("status").textContent = "Evaluate a polygon or load a TLE candidate first.";
    return;
  }
  const tc = window.lastTleCandidate;
  const now = new Date();
  const fmtZ = dt => dt.toISOString().slice(0, 16).replace("T", " ") + "Z";
  const validStart = tc ? tc.valid_start_utc : fmtZ(now);
  const validEnd = tc ? tc.valid_end_utc : fmtZ(new Date(now.getTime() + 6 * 3600 * 1000));

  const dom = (d.ufvs_calibration || {}).domain || "CONUS";
  const season = (d.ufvs_calibration || {}).season || "";
  const ero = (d.wpc_day1_ero || ["NONE"]).join(", ");
  const f = d.rfc_ffg || {};
  const pAny = (document.getElementById("mlAnyVal")?.textContent || "--").trim();
  const pCon = (document.getElementById("mlConVal")?.textContent || "--").trim();
  const pFfe = (document.getElementById("mlFfeVal")?.textContent || "--").trim();
  const src = (document.getElementById("mlSrcVal")?.textContent || "Evaluator").trim();
  const p1 = document.getElementById("mlP1")?.value || "--";
  const p3 = document.getElementById("mlP3")?.value || "--";
  const tot = document.getElementById("mlTot")?.value || "--";
  const f1 = document.getElementById("mlF1")?.value || "--";
  const dur = document.getElementById("mlDur")?.value || "6";
  const cpc = (document.getElementById("mlCpcVal")?.textContent || "--").trim();
  const topo = (document.getElementById("mlTopoVal")?.textContent || "--").trim();
  const actFfw = (d.active_ffw || {}).active_ffw_count || 0;
  const p3hFfw = (d.active_ffw || {}).prior_3h_ffw_count || actFfw;
  const actMpd = (d.active_mpd || {}).active_mpd_count || 0;
  const scars = d.burn_scars || {};

  const anyNum = parseFloat(pAny) || 0;
  const conNum = parseFloat(pCon) || 0;
  const ffeNum = parseFloat(pFfe) || 0;
  let tag = "MONITOR / BELOW MPD THRESHOLD";
  let tagWhy = `P(Any FFW) ${pAny} is below the 37% alert threshold.`;
  if (anyNum >= 65 || conNum >= 37 || ffeNum >= 14) {
    tag = "LIKELY (High-Impact / Consider Con+ Language)";
    tagWhy = `P(Any FFW) ${pAny} (>=65%) and/or P(Con+FFE) ${pCon} (>=37%) with P(FFE) ${pFfe}.`;
  } else if (anyNum >= 37) {
    tag = "POSSIBLE";
    tagWhy = `P(Any FFW) ${pAny} exceeds the 37% alert threshold while Con+FFE (${pCon}) stays below 37%.`;
  }

  const tm = (d.ufvs_calibration || {}).tier_medians_active || (d.ufvs_calibration || {}).tier_medians_ibw || {};
  const ladStr = `Base ${tm.BASE?.median_3hr_in ?? "--"}" / Consid ${tm.CONSIDERABLE?.median_3hr_in ?? "--"}" / FFE ${tm.EMERGENCY?.median_3hr_in ?? "--"}"`;
  const ffg3Min = f.ffg_3hr_min_in;
  const ffgRatio = (ffg3Min && parseFloat(p3) > 0) ? ` (~${Math.round(100 * parseFloat(p3) / ffg3Min)}% of min 3-hr FFG)` : "";

  const drivers = [];
  if (tc) {
    const ms = tc.ml_summary || {};
    const qs = tc.qpf_summary || {};
    const hs = tc.hydro_surface || {};
    drivers.push(`- TLE Consensus: ${ms.any_support}/${tc.n_members} members >=37% (HRRR ${ms.hrrr_support}, RRFS ${ms.rrfs_support}${ms.wn3_support && !String(ms.wn3_support).endsWith('/0') ? ', WN3 ' + ms.wn3_support : ''}); med FFG ${qs.med_ffg_pct}%; MRMS 3h obs ${qs.mrms_3hr_max_in}".`);
    if (hs.soil_mean_pct != null || hs.urban_mean_pct != null) {
      const sPart = hs.soil_mean_pct != null ? `HRRR Soil ${hs.soil_flag} (${hs.soil_mean_pct}%, p90 ${hs.soil_p90_pct}%)` : "";
      const uPart = hs.urban_mean_pct != null ? `NLCD Urban ${hs.urban_flag} (p95 ${hs.urban_p95_pct ?? hs.urban_max_pct}%, avg ${hs.urban_mean_pct}%)` : "";
      drivers.push(`- Surface Sensitivity: ${[sPart, uPart].filter(Boolean).join(" | ")}.`);
    }
    const fh = tc.flash_hydro || {};
    const me = tc.meso_env || {};
    const lc = tc.lightningcast || {};
    const hydroParts = [];
    if (fh.crest_max != null || fh.ffgmax_max_pct != null) {
      hydroParts.push(`MRMS FLASH ${fh.flag} (CREST ${fh.crest_max ?? "--"} m3/s/km2, FFGMAX ${fh.ffgmax_max_pct ?? "--"}%, ARI ${fh.arimax_max_yr ?? "--"}y, Soil ${fh.soil_mean_pct ?? "--"}%)`);
    }
    if (me.pwat_mm_max != null) {
      hydroParts.push(`HRRR f00 PWAT ${me.pwat_mm_max}mm (${me.pwat_pct_max ?? "--"}% norm), MUCAPE ${me.mucape_max ?? "--"} J/kg, MFC ${me.mfc850_max ?? "--"}, Corfidi ${me.corfidi_kt_min ?? "--"}kt`);
    }
    if (lc.lc_status && lc.lc_status !== "UNAVAILABLE") {
      hydroParts.push(`LightningCast v2 ${lc.lc_max_prob_pct}% (${lc.lc_status})`);
    }
    if (hydroParts.length) {
      drivers.push(`- Hydro/Meso Telemetry: ${hydroParts.join(" | ")}.`);
    }
  }
  drivers.push(`- QPF (${dur}-hr, 0.1-deg): 1h ${p1}" | 3h ${p3}"${ffgRatio} | Max ${tot}" | Area >=1": ${f1}%.`);
  drivers.push(`- UFVS ${dom} ${season} 3-hr Ladder: ${ladStr}.`);
  drivers.push(`- RFC FFG (Min/Mean): 1h ${f.ffg_1hr_min_in ?? "--"}"/${f.ffg_1hr_mean_in ?? "--"}" | 3h ${f.ffg_3hr_min_in ?? "--"}"/${f.ffg_3hr_mean_in ?? "--"}" | 6h ${f.ffg_6hr_min_in ?? "--"}"/${f.ffg_6hr_mean_in ?? "--"}".`);
  drivers.push(`- Ongoing & Antecedent: Active/Prior-3h FFW ${actFfw}/${p3hFfw} | Active MPD ${actMpd} | CPC 1d/7d/API ${cpc} | Relief ${topo}.`);
  const scarNames = (scars.top_scars || []).slice(0, 3).map(s => `${s.name} (${s.acres.toLocaleString()} ac)`).join(", ");
  if ((scars.count || 0) > 0) {
    drivers.push(`- Burn Scars (>=500 ac): ${scars.count} in box (${scarNames}).`);
  }

  const lines = [
    "WPC THREAT & TAG BRIEF (INTERNAL DECISION SUPPORT)",
    `WINDOW: ${validStart} - ${validEnd}  |  DOMAIN: ${dom} (${season})  |  DAY 1 ERO: ${ero}`,
    `SUGGESTED TAG: ${tag}`,
    `TAG REASONING: ${tagWhy}`,
    "",
    "AREAL THREAT DRIVERS:",
    ...drivers,
  ];

  box.value = lines.join("\n");
  box.style.display = "block";
  if (copyBtn) copyBtn.style.display = "inline-block";
  if (clrBtn) clrBtn.style.display = "inline-block";
  document.getElementById("status").textContent = "Generated Threat & Tag Brief in Card 5.";
}

async function copyMpdDraft() {
  const box = document.getElementById("mpdDraftBox");
  if (!box || !box.value) return;
  try {
    await navigator.clipboard.writeText(box.value);
    document.getElementById("status").textContent = "Copied Threat & Tag Brief to clipboard.";
  } catch (e) {
    box.select();
    document.execCommand("copy");
    document.getElementById("status").textContent = "Copied Threat & Tag Brief to clipboard.";
  }
}


// ===========================================================================
// STATIC GITHUB PAGES ADAPTER (Auto-fallback from /api/* to ./data/*.json)
// ===========================================================================
(function installStaticApiAdapter() {
  const isStaticHost = Boolean(
    window.__STATIC_MODE__ ||
    location.protocol === "file:" ||
    (location.hostname && location.hostname.endsWith("github.io"))
  );
  window.__IS_STATIC_MODE__ = isStaticHost;

  const origFetch = window.fetch.bind(window);
  function _staticTarget(urlStr) {
    const clean = urlStr.split("?")[0];
    if (clean === "/api/ai_ero") return { path: "./data/ai_ero_latest.json", wrapState: true };
    if (clean === "/api/tle_recommender") return { path: "./data/tle_latest.json", wrapState: true };
    if (clean === "/api/tle_verification") return { path: "./data/tle_verification_summary.json", wrapState: false };
    if (clean === "/api/ml_drift") return { path: "./data/ml_drift_summary.json", wrapState: false };
    if (clean === "/api/live_layers") return { path: "./data/live_layers_snapshot.json", wrapState: false };
    if (clean === "/api/benchmarks") return { path: "./data/benchmarks_index.json", wrapState: false };
    if (clean.startsWith("/api/benchmarks/")) {
      const fn = clean.slice("/api/benchmarks/".length);
      return { path: "./data/benchmarks/" + fn, wrapState: false };
    }
    return null;
  }

  function _markStaticUI() {
    window.__IS_STATIC_MODE__ = true;
    const wn3Pill = document.getElementById("wn3StatusPill");
    if (wn3Pill) {
      wn3Pill.textContent = "LOCAL SERVER ONLY";
      wn3Pill.style.background = "rgba(240,196,108,0.14)";
      wn3Pill.style.color = "#f0c46c";
      wn3Pill.style.border = "1px solid rgba(240,196,108,0.45)";
    }
    const wn3Box = document.getElementById("wn3Box");
    if (wn3Box) {
      wn3Box.innerHTML = `<span style="color:#f0c46c;font-weight:600;">Local Server Only:</span> WeatherNext 3 QPF &amp; Stage 2 calibrator require local <code>metwatch_web.py</code> with Google OAuth credentials.`;
    }
    const wn3Btn = document.getElementById("wn3RecheckBtn");
    if (wn3Btn) wn3Btn.style.display = "none";
    const pill = document.getElementById("runtimeModePill");
    if (pill) {
      pill.textContent = "GH PAGES SNAPSHOT";
      pill.className = "mode-pill static";
      pill.title = "Serving pre-computed operational JSON snapshots (static frontend mode).";
    }
    ["tleRefreshBtn", "eroRefreshBtn"].forEach(id => {
      const b = document.getElementById(id);
      if (b) {
        b.title = "Live model refresh requires local metwatch_web.py server; showing latest published snapshot.";
        b.style.opacity = "0.6";
      }
    });
    if (typeof window.__applyStaticLocalOnlyUI === "function") {
      window.__applyStaticLocalOnlyUI(document);
    }
  }

  async function _serveStatic(spec) {
    const resp = await origFetch(spec.path, { cache: "no-store" });
    if (!resp.ok) return resp;
    if (!spec.wrapState) return resp;
    const data = await resp.json();
    const wrapped = (data && Object.prototype.hasOwnProperty.call(data, "payload"))
      ? data
      : { running: false, static_snapshot: true, payload: data };
    return new Response(JSON.stringify(wrapped), {
      status: 200,
      headers: { "Content-Type": "application/json" }
    });
  }

  window.fetch = async function(input, init) {
    const urlStr = typeof input === "string" ? input : (input && input.url ? input.url : "");
    const spec = _staticTarget(urlStr);
    if (!spec) {
      if (window.__IS_STATIC_MODE__ && (urlStr.startsWith("/api/evaluate") || urlStr.startsWith("/api/ml_predict"))) {
        return new Response(JSON.stringify({
          error: "Interactive polygon evaluation & ML What-If require the local Python server (metwatch_web.py). All TLE, AI ERO, Verification, and Replay views work statically."
        }), { status: 400, headers: { "Content-Type": "application/json" } });
      }
      return origFetch(input, init);
    }
    if (window.__IS_STATIC_MODE__ || window.__STATIC_MODE__ || location.hostname.endsWith("github.io")) {
      _markStaticUI();
      return _serveStatic(spec);
    }
    try {
      const r = await origFetch(input, init);
      if (r.ok) return r;
      const sr = await _serveStatic(spec);
      if (sr.ok) { _markStaticUI(); return sr; }
      return r;
    } catch (err) {
      const sr = await _serveStatic(spec);
      if (sr.ok) { _markStaticUI(); return sr; }
      throw err;
    }
  };

  if (isStaticHost) {
    document.addEventListener("DOMContentLoaded", _markStaticUI);
    setTimeout(_markStaticUI, 150);
  }
})();

// ===========================================================================
// DAYS 1-5 BIAS-AWARE 82-MEMBER AI ERO WORKSPACE
// ===========================================================================
let aiEroData = null;
let aiEroDayIdx = 0;
let aiEroGroup = null;
let aiEroPollTimer = null;

function _ensureAiEroGroup() {
  if (!aiEroGroup) aiEroGroup = L.layerGroup();
  return aiEroGroup;
}

function syncAiEroVisibility(visible) {
  const grp = _ensureAiEroGroup();
  if (visible) {
    if (!map.hasLayer(grp)) grp.addTo(map);
    renderAiEroOnMap();
  } else {
    if (map.hasLayer(grp)) map.removeLayer(grp);
  }
}

function _eroHeatColor(metric, v) {
  if (metric === "score") {
    if (v >= 70) return "#ff4dff";
    if (v >= 40) return "#f85149";
    if (v >= 15) return "#e3b341";
    if (v >= 5)  return "#2ea043";
    return "#388bfd";
  }
  if (metric === "ffw_prob") {
    if (v >= 70) return "#ff4dff";
    if (v >= 45) return "#f85149";
    if (v >= 25) return "#e3b341";
    if (v >= 10) return "#2ea043";
    return "#388bfd";
  }
  if (metric === "mpd_need") {
    if (v >= 85) return "#ff4dff";
    if (v >= 72) return "#f85149";
    if (v >= 48) return "#f0883e";
    if (v >= 24) return "#2ea043";
    return "#388bfd";
  }
  if (metric === "p2") {
    if (v >= 70) return "#ff4dff";
    if (v >= 45) return "#f85149";
    if (v >= 25) return "#e3b341";
    if (v >= 10) return "#2ea043";
    return "#388bfd";
  }
  if (v >= 4.0) return "#ff4dff";
  if (v >= 2.5) return "#f85149";
  if (v >= 1.5) return "#e3b341";
  if (v >= 0.75) return "#2ea043";
  return "#388bfd";
}

function _wpcOfficialColor(outlook) {
  const s = String(outlook || "").toUpperCase();
  if (s.includes("HIGH")) return "#ff00ff";
  if (s.includes("MDT") || s.includes("MOD")) return "#ff3b30";
  if (s.includes("SLGT") || s.includes("SLIGHT")) return "#ffd700";
  if (s.includes("MRGL") || s.includes("MARG")) return "#38d960";
  return "#ffffff";
}

function renderOfficialWpcEroForDay() {
  if (!officialWpcEroDayLayer) officialWpcEroDayLayer = L.layerGroup();
  officialWpcEroDayLayer.clearLayers();
  if (activeTab !== "ero" || !eroBgPrefs.ero) {
    if (map.hasLayer(officialWpcEroDayLayer)) map.removeLayer(officialWpcEroDayLayer);
    return;
  }
  const dayNum = String((aiEroData && aiEroData.days && aiEroData.days[aiEroDayIdx]) ? aiEroData.days[aiEroDayIdx].day : (aiEroDayIdx + 1));
  const gj = officialWpcEroDays[dayNum] || (dayNum === "1" ? officialWpcEroDays["1"] : null);
  if (!map.hasLayer(officialWpcEroDayLayer)) officialWpcEroDayLayer.addTo(map);
  if (!gj || !Array.isArray(gj.features) || !gj.features.length) return;

  // White halo underlayer + crisp colored official WPC ERO outline for side-by-side comparison
  L.geoJSON(gj, {
    interactive: false,
    style: { color: "#ffffff", weight: 4.5, opacity: 0.72, fill: false }
  }).addTo(officialWpcEroDayLayer);

  L.geoJSON(gj, {
    style: f => {
      const col = _wpcOfficialColor(f.properties?.outlook || f.properties?.category);
      return { color: col, weight: 2.6, opacity: 1.0, fillColor: col, fillOpacity: 0.06 };
    },
    onEachFeature: (f, l) => {
      const p = f.properties || {};
      const cat = p.outlook || p.category || "WPC ERO";
      const vt = p.valid_time || p.end_time || "";
      l.bindPopup(`<b>Official WPC Day ${dayNum} ERO: ${cat}</b>${vt ? "<br>Valid: " + vt : ""}`);
      l.bindTooltip(`<b>Official WPC D${dayNum}: ${cat}</b>`, { sticky: true });
    }
  }).addTo(officialWpcEroDayLayer);
}

function selectAiEroDay(idx) {
  aiEroDayIdx = idx;
  renderAiEroUI();
  renderAiEroOnMap();
  renderOfficialWpcEroForDay();
}

function zoomAiEroPoint(lat, lon, z = 6) {
  if (typeof lat === "number" && typeof lon === "number") {
    map.setView([lat, lon], z);
  }
}

function _mpdShortTag(tier, score) {
  if (tier === "MULTI-MPD") return `MULTI ${score}`;
  if (tier === "LIKELY MPD") return `MPD ${score}`;
  if (tier === "MONITOR") return `MON ${score}`;
  return `Q ${score}`;
}

function renderAiEroUI() {
  if (!aiEroData || !aiEroData.days || !aiEroData.days.length) return;
  const cyc = aiEroData.cycles || {};
  const fmtC = s => s ? s.slice(5, 16).replace("T", " ") + "Z" : "n/a";
  const metaEl = document.getElementById("eroCycleMeta");
  if (metaEl) {
    const sBadge = aiEroData.shift_phase
      ? `<div class="shift-badge" title="${aiEroData.shift_note || ""}">${aiEroData.shift_phase}</div><br>`
      : "";
    metaEl.innerHTML =
      sBadge +
      `<b>${aiEroData.total_members || 0} Members</b> &bull; Mask: <code>${aiEroData.ffg_mask_source || "CONUS"}</code><br>` +
      `AIFS-ENS: <b>${fmtC(cyc.ec_aifs_ens)}</b> | AIGEFS: <b>${fmtC(cyc.noaa_aigefs)}</b><br>` +
      `AIFS Det: ${fmtC(cyc.ec_aifs_det)} | AIGFS Det: ${fmtC(cyc.noaa_aigfs_det)}`;
  }

  // 5-Day selector strip with ERO Tier + MPD Need Desk Pill
  const strip = document.getElementById("eroDayStrip");
  if (strip) {
    strip.innerHTML = aiEroData.days.map((d, i) => {
      const tier = d.max_ero_tier || "NONE";
      const dtLbl = (d.valid_start_utc || "").slice(5, 10);
      const mTier = d.mpd_need_tier || "QUIET";
      const mCls = mTier.replace(/\s+/g, "_").replace(/-/g, "_");
      const mScore = Math.round(Number(d.mpd_need_score || 0));
      return `<button class="ero-day-btn ${i === aiEroDayIdx ? "active" : ""}" onclick="selectAiEroDay(${i})" title="ERO: ${tier} (${d.max_ero_prob_pct ?? 0}%) | FFW Proxy: ${d.max_ffw_prob_pct ?? 0}% | MPD Need: ${mScore} (${mTier})">` +
        `<span class="d-lbl">D${d.day}</span>` +
        `<span class="d-dt">${dtLbl}</span>` +
        `<span class="ero-tier-pill tier-${tier}">${tier}</span>` +
        `<span class="mpd-pill mpd-${mCls}">${_mpdShortTag(mTier, mScore)}</span>` +
        `</button>`;
    }).join("");
  }

  const day = aiEroData.days[aiEroDayIdx] || aiEroData.days[0];
  document.getElementById("eroWinTitle").textContent = `${day.label} (${day.max_ero_tier || "NONE"})`;
  document.getElementById("eroWinValid").textContent =
    `${(day.valid_start_utc || "").slice(5, 13)}Z \u2192 ${(day.valid_end_utc || "").slice(5, 13)}Z`;

  // 3-metric Desk Summary
  const mTier = day.mpd_need_tier || "QUIET";
  const mScore = Math.round(Number(day.mpd_need_score || 0));
  const mColor = mTier === "MULTI-MPD" ? "#ff8b85" : (mTier === "LIKELY MPD" ? "#ffa657" : (mTier === "MONITOR" ? "#7ee787" : "#8ea5b6"));
  const eProbEl = document.getElementById("eroSumProb");
  if (eProbEl) {
    eProbEl.textContent = `${Number(day.max_ero_prob_pct || 0).toFixed(1)}%`;
    document.getElementById("eroSumTier").textContent = `Tier: ${day.max_ero_tier || "NONE"}`;
    document.getElementById("eroSumFfw").textContent = `${Number(day.max_ffw_prob_pct || 0).toFixed(1)}%`;
    document.getElementById("eroSum6h").textContent = `6h p75: ${Number(day.max_6h_p75_in || 0).toFixed(2)}"`;
    const mpdValEl = document.getElementById("eroSumMpd");
    mpdValEl.textContent = String(mScore);
    mpdValEl.style.color = mColor;
    const mpdTierEl = document.getElementById("eroSumMpdTier");
    mpdTierEl.textContent = mTier;
    mpdTierEl.style.color = mColor;
  }

  // CONUS Peaks Grid
  const pk = day.conus_peaks || {};
  const pkDefs = [
    { key: "aifs_ens_p75", lbl: `AIFS-ENS p75 (${day.n_aifs_ens || 0}m)`, col: "#6fd3ff" },
    { key: "aigefs_p75",   lbl: `AIGEFS p75 (${day.n_aigefs || 0}m)`,     col: "#f2cc60" },
    { key: "ec_aifs_det",  lbl: "EC-AIFS Det (0.25\u00b0)",               col: "#7ee787" },
    { key: "noaa_aigfs_det", lbl: "NOAA AIGFS Det",                       col: "#ff9b71" },
  ];
  const pkGrid = document.getElementById("eroPeakGrid");
  if (pkGrid) {
    pkGrid.innerHTML = pkDefs.map(def => {
      const p = pk[def.key];
      if (!p) {
        return `<div class="ero-peak-box"><div class="pk-m">${def.lbl}</div><div class="pk-v" style="color:#6d8396;">n/a</div><div class="pk-c">Unavailable</div></div>`;
      }
      return `<div class="ero-peak-box" onclick="zoomAiEroPoint(${p.lat}, ${p.lon}, 6)">` +
        `<div class="pk-m">${def.lbl}</div>` +
        `<div class="pk-v" style="color:${def.col};">${Number(p.max_in).toFixed(2)}&quot;</div>` +
        `<div class="pk-c">${p.lat}N, ${p.lon}W</div>` +
        `</div>`;
    }).join("");
  }

  // Bias-Aware Focus Corridors
  const corrs = day.focus_corridors || [];
  document.getElementById("eroCorrCount").textContent = String(corrs.length);
  const cList = document.getElementById("eroCorridorsList");
  if (!corrs.length) {
    cList.innerHTML = `<div style="padding:8px;color:#8fb2cc;">No CONUS corridors above MRGL / FFW Proxy / MPD Monitor thresholds for ${day.label}. Blue shading (2.5&ndash;4.9%) still flags non-zero FFG potential on the map.</div>`;
  } else {
    const tierCol = { HIGH: "#ff4dff", MDT: "#f85149", SLGT: "#e3b341", MRGL: "#2ea043", SUB: "#388bfd" };
    cList.innerHTML = corrs.map((c, idx) => {
      const tc = tierCol[c.tier] || "#6fd3ff";
      const cmTier = c.mpd_need_tier || "QUIET";
      const cmCls = cmTier.replace(/\s+/g, "_").replace(/-/g, "_");
      const flagsHtml = (c.flags || []).map(f => {
        const cls = (f.includes("UPSIDE") || f.includes("URBAN") || f.includes("TRAINING")) ? "upside" : "disp";
        return `<span class="ero-flag ${cls}">${f}</span>`;
      }).join("");
      const aEns = c.aifs_ens && c.aifs_ens.available ? `${c.aifs_ens.p50_in}&quot; / <b>${c.aifs_ens.p75_in}&quot;</b> / ${c.aifs_ens.p90_in}&quot;` : "n/a";
      const gEns = c.aigefs && c.aigefs.available ? `${c.aigefs.p50_in}&quot; / <b>${c.aigefs.p75_in}&quot;</b> / ${c.aigefs.p90_in}&quot;` : "n/a";
      const aBar = c.aifs_ens && c.aifs_ens.available ? Math.min(100, (c.aifs_ens.p90_in / 5.0) * 100) : 0;
      const gBar = c.aigefs && c.aigefs.available ? Math.min(100, (c.aigefs.p90_in / 5.0) * 100) : 0;
      const ffgStr = c.eff_ffg24_min_in != null ? `FFG 6h/24h: <b>${c.eff_ffg6_min_in ?? "--"}&quot;/${c.eff_ffg24_min_in}&quot;</b>` : "";
      return `<div class="ero-corridor" style="border-left-color:${tc};" onclick="zoomAiEroPoint(${c.center[0]}, ${c.center[1]}, 6)">` +
        `<div style="display:flex;align-items:center;justify-content:space-between;gap:4px;">` +
          `<div><span class="ero-tier-pill tier-${c.tier}">${c.tier}</span> <b style="color:#eef7ff;margin-left:3px;">Area #${idx + 1}</b> <span style="font-size:9.5px;color:#8fb2cc;">(${c.center[0]}N, ${c.center[1]}W)</span></div>` +
          `<span class="mpd-pill mpd-${cmCls}" style="margin:0;">MPD ${Math.round(c.mpd_need_score || 0)} &bull; ${cmTier}</span>` +
        `</div>` +
        `<div style="font-size:10px;color:#d6eaf8;margin-top:4px;">` +
          `ERO Prob: <b>${c.peak_score}%</b> | FFW Proxy: <b>${c.ffw_proxy_prob_pct ?? 0}%</b> | 6h Burst: <b>${c.peak_6h_p75_in ?? 0}&quot;</b>` +
        `</div>` +
        `<div style="font-size:9.5px;color:#a5c2d6;margin-top:2px;">` +
          `P(&ge;1&quot;/&ge;2&quot;/&ge;4&quot;): <b>${c.cal_prob_1in_pct}%/${c.cal_prob_2in_pct}%/${c.cal_prob_4in_pct}%</b> ${ffgStr ? " | " + ffgStr : ""}` +
        `</div>` +
        `<div class="ero-q-row"><span style="color:#6fd3ff;font-weight:700;">AIFS-ENS</span><div><div style="font-size:9.5px;color:#c8dcea;">p50/p75/p90: ${aEns}</div><div class="ero-bar-bg"><div class="ero-bar-fg" style="width:${aBar}%;background:#6fd3ff;"></div></div></div></div>` +
        `<div class="ero-q-row"><span style="color:#f2cc60;font-weight:700;">AIGEFS</span><div><div style="font-size:9.5px;color:#c8dcea;">p50/p75/p90: ${gEns}</div><div class="ero-bar-bg"><div class="ero-bar-fg" style="width:${gBar}%;background:#f2cc60;"></div></div></div></div>` +
        `<div style="font-size:9.5px;color:#8fb2cc;margin-top:4px;">Det Peaks &mdash; EC-AIFS: <b>${c.ec_aifs_det_in != null ? c.ec_aifs_det_in + '"' : 'n/a'}</b> | NOAA AIGFS: <b>${c.noaa_aigfs_det_in != null ? c.noaa_aigfs_det_in + '"' : 'n/a'}</b></div>` +
        (flagsHtml ? `<div style="margin-top:2px;">${flagsHtml}</div>` : "") +
      `</div>`;
    }).join("");
  }
}

function _nearestEroCell(day, lat, lon) {
  if (!day || !Array.isArray(day.heatmap_cells) || !day.heatmap_cells.length) return null;
  let best = null, bestD = 999;
  for (const c of day.heatmap_cells) {
    const d = (c[0] - lat) * (c[0] - lat) + (c[1] - lon) * (c[1] - lon);
    if (d < bestD) { bestD = d; best = c; }
  }
  return bestD <= 0.45 ? best : null;
}

function renderAiEroOnMap() {
  const grp = _ensureAiEroGroup();
  grp.clearLayers();
  if (activeTab !== "ero" || !aiEroData || !aiEroData.days || !aiEroData.days.length) return;
  if (!map.hasLayer(grp)) grp.addTo(map);

  const day = aiEroData.days[aiEroDayIdx] || aiEroData.days[0];
  const showPolys = document.getElementById("chk-eroPolys")?.checked ?? true;
  const showShade = document.getElementById("chk-eroHeat")?.checked ?? true;
  const showPeaks = document.getElementById("chk-eroPeaks")?.checked ?? true;
  const metric = document.getElementById("eroMetricSel")?.value || "score";
  const op = Number(document.getElementById("eroOpacity")?.value || 55) / 100.0;

  const smoothSet = (day.smooth_layers && Array.isArray(day.smooth_layers[metric]))
    ? day.smooth_layers[metric]
    : (metric === "score" && Array.isArray(day.ero_polygons) ? day.ero_polygons : []);

  // 1. Smooth Non-Overlapping Filled Bands (lowest -> highest; punched holes keep colors pure)
  if (showShade && smoothSet.length) {
    for (const band of smoothSet) {
      const gj = band.band_geojson || band.geojson;
      if (!gj) continue;
      const isOuter = band.tier === "SUB" || band.tier === "LOW" || band.tier === "WATCH";
      L.geoJSON(gj, {
        style: {
          stroke: false,
          fillColor: band.color || "#388bfd",
          fillOpacity: Math.min(0.75, op * (isOuter ? 0.56 : 0.76)),
          interactive: true,
        },
        onEachFeature: (_feat, layer) => {
          layer.bindTooltip(`<b>${day.label} &mdash; ${band.tier} (${band.prob_pct_label})</b>`, { sticky: true });
          layer.on("mousemove", (ev) => {
            const c = _nearestEroCell(day, ev.latlng.lat, ev.latlng.lng);
            const cellInfo = c
              ? `<br>Local Grid &mdash; ERO: <b>${c[2]}%</b> | FFW Proxy: <b>${c[6] ?? 0}%</b> | MPD: <b>${c[7] ?? 0}/100</b><br>24h p75 &mdash; AIFS: <b>${c[4]}&quot;</b> | AIGEFS: <b>${c[5]}&quot;</b> | 6h Burst: <b>${c[8] ?? 0}&quot;</b>`
              : `<br>Zone Peak: <b>${band.max_score}</b>`;
            layer.setTooltipContent(`<b>${day.label} &mdash; ${band.tier} (${band.prob_pct_label})</b>${cellInfo}`);
          });
        }
      }).addTo(grp);
    }
  }

  // 2. Smooth Nested Contour Outlines (Blue outer border enclosing Green MRGL, Green enclosing Yellow, etc.)
  if (showPolys) {
    const outlineSet = (metric === "score" && Array.isArray(day.ero_polygons))
      ? day.ero_polygons
      : smoothSet;
    for (const p of outlineSet) {
      if (!p.geojson) continue;
      const isSub = p.tier === "SUB" || p.tier === "LOW" || p.tier === "WATCH";
      const isMrgl = p.tier === "MRGL";
      L.geoJSON(p.geojson, {
        interactive: !showShade,
        style: {
          color: p.color || "#6fd3ff",
          weight: p.tier === "HIGH" ? 3.2 : (isSub ? 1.8 : 2.3),
          opacity: isSub ? 0.92 : 0.98,
          fill: false,
          dashArray: isSub ? "5 4" : (isMrgl ? "7 4" : null),
        }
      }).bindPopup(
        `<b>${day.label} &mdash; ${p.tier} (${p.prob_pct_label})</b><br>` +
        `Valid: ${(day.valid_start_utc || "").slice(5, 13)}Z&ndash;${(day.valid_end_utc || "").slice(5, 13)}Z<br>` +
        `Peak Value: <b>${p.max_score}</b>`
      ).addTo(grp);
    }
  }

  // 3. CONUS Peak Pins (AIFS-ENS vs AIGEFS)
  if (showPeaks && day.conus_peaks) {
    const pinSpecs = [
      { key: "aifs_ens_p75", lbl: "AIFS-ENS p75", col: "#6fd3ff" },
      { key: "aigefs_p75",   lbl: "AIGEFS p75",   col: "#f2cc60" },
    ];
    for (const ps of pinSpecs) {
      const pk = day.conus_peaks[ps.key];
      if (!pk) continue;
      L.circleMarker([pk.lat, pk.lon], {
        radius: 6,
        color: "#09111a",
        weight: 2,
        fillColor: ps.col,
        fillOpacity: 0.95,
      }).bindTooltip(`<b>${ps.lbl} Peak:</b> ${Number(pk.max_in).toFixed(2)}&quot; @ ${pk.lat}N, ${pk.lon}W`).addTo(grp);
    }
  }
}

async function refreshAiEro(forceRefresh = false) {
  const btn = document.getElementById("eroRefreshBtn");
  if (btn && forceRefresh && !window.__IS_STATIC_MODE__) btn.textContent = "Scanning...";
  try {
    const url = forceRefresh ? "/api/ai_ero?refresh=1" : "/api/ai_ero";
    const resp = await fetch(url);
    const st = await resp.json();
    if (st && st.payload) {
      aiEroData = st.payload;
      renderAiEroUI();
      if (activeTab === "ero") renderAiEroOnMap();
    }
    if (st && st.running) {
      if (btn) btn.textContent = "Scanning...";
      if (!aiEroPollTimer) {
        aiEroPollTimer = setTimeout(() => { aiEroPollTimer = null; refreshAiEro(false); }, 4000);
      }
    } else if (btn) {
      btn.textContent = "Refresh";
    }
  } catch (err) {
    const metaEl = document.getElementById("eroCycleMeta");
    if (metaEl) metaEl.textContent = "AI ERO feed unavailable: " + err;
    if (btn) btn.textContent = "Refresh";
  }
}

// Keep compact verification pill in 0-12h MPD workspace synced whenever verification updates
const _origVerifObserver = setInterval(() => {
  const sumEl = document.getElementById("tleVerifSummary");
  const miniEl = document.getElementById("tleVerifMiniBadge");
  if (sumEl && miniEl && sumEl.textContent && !sumEl.textContent.includes("loading")) {
    miniEl.textContent = sumEl.textContent;
  }
}, 1500);

setTimeout(() => refreshAiEro(false), 900);

setTimeout(() => refreshTleVerification(false), 500);

// --- STARTUP TELEMETRY SYNC (30d ML Drift, FFW Verification Scorecard, & WN3 Readiness Pill) ---
(function _initMetWatchStartupTelemetry() {
  async function _bootSyncDrift() {
    const mini = document.getElementById("mlDriftMiniBadge");
    const strip = document.getElementById("vDriftStrip");
    try {
      const r = await fetch("/api/ml_drift", { cache: "no-store" });
      if (!r.ok) return;
      const d = await r.json();
      if (!d || d.error) return;
      const t30 = d.tle_30d || {};
      const st = String(t30.status || "NOMINAL");
      const n = t30.n_candidates != null ? t30.n_candidates : 0;
      const brier = t30.brier_any != null ? Number(t30.brier_any).toFixed(3) : "--";
      const bss = t30.bss_vs_prod_climo != null ? (Number(t30.bss_vs_prod_climo) >= 0 ? "+" : "") + Number(t30.bss_vs_prod_climo).toFixed(2) : "--";
      const bias = t30.bias_pct != null ? (Number(t30.bias_pct) >= 0 ? "+" : "") + Number(t30.bias_pct).toFixed(1) + "%" : "--";
      const eroVerif = (d.ai_ero && d.ai_ero.verified_days_total != null) ? d.ai_ero.verified_days_total : 0;
      let fg = "#8ce99a", bd = "rgba(140,233,154,0.35)";
      if (st.includes("ALERT")) { fg = "#ff8787"; bd = "rgba(255,135,135,0.45)"; }
      else if (st.includes("WATCH")) { fg = "#ffd43b"; bd = "rgba(255,212,59,0.40)"; }
      if (mini) {
        mini.style.borderColor = bd;
        mini.innerHTML = `<span style="color:${fg};font-weight:700;">30d Drift: ${st}</span> &middot; Brier <b>${brier}</b> &middot; BSS <b>${bss}</b> &middot; Bias <b>${bias}</b> <span style="color:#7fa6c4;">(N=${n})</span>`;
      }
      if (strip) {
        strip.innerHTML = `<b>30d ML Drift (${st}):</b> Brier ${brier} | BSS ${bss} | Bias ${bias} | TLE cases: ${n} | AI ERO verified days: ${eroVerif}`;
      }
    } catch (_e) {}
  }

  async function _bootSyncWn3Pill() {
    if (window.__IS_STATIC_MODE__) return;
    try {
      const r = await fetch("/api/wn3_status", { cache: "no-store" });
      if (!r.ok) return;
      const d = await r.json();
      const pill = document.getElementById("wn3StatusPill");
      const box = document.getElementById("wn3Box");
      if (d && d.active && pill) {
        const calLbl = d.calibrator_active ? ` · CAL N=${d.calibrator_n}` : "";
        pill.textContent = `READY${calLbl}`;
        pill.style.background = "#1b5e20";
        pill.style.color = "#c8e6c9";
        if (box && (box.textContent || "").includes("Click Evaluate")) {
          const cyc = d.latest_init_utc ? ` (Latest cycle: <b>${d.latest_init_utc}</b>)` : "";
          box.innerHTML = `<span style="color:#8ce99a;font-weight:600;">WeatherNext 3 + Stage 2 Calibrator active</span>${cyc}.<div style="margin-top:3px;color:#9fb8ca;">Evaluate a LAT...LON, sketch a box, or load a TLE candidate to extract 0&ndash;6 hr PARDIG QPF.</div>`;
        }
      }
    } catch (_e) {}
  }

  function _bootSyncVerif() {
    if (typeof refreshTleVerification === "function") {
      try { refreshTleVerification(false); } catch (_e) {}
    } else if (typeof loadTleVerification === "function") {
      try { loadTleVerification(false); } catch (_e) {}
    }
  }

  window.refreshMlDriftGlobal = _bootSyncDrift;
  setTimeout(() => {
    _bootSyncDrift();
    _bootSyncWn3Pill();
    _bootSyncVerif();
  }, 350);
  setInterval(_bootSyncDrift, 300000);
  setInterval(_bootSyncVerif, 300000);
})();

</script>
</body>
</html>
"""


_UFVS_CAL_CACHE = None

def get_ufvs_calibration_context(poly: Polygon) -> Dict[str, Any]:
    global _UFVS_CAL_CACHE
    from pathlib import Path as _Path
    try:
        from mpd_benchmark import assign_ufvs_domain
        dom = assign_ufvs_domain(poly)
    except Exception:
        dom = "Unknown"

    if _UFVS_CAL_CACHE is None:
        cal_path = _Path("benchmark_results") / "ufvs_calibration_v5_2016_2026.json"
        if cal_path.exists():
            _UFVS_CAL_CACHE = json.loads(cal_path.read_text(encoding="utf-8"))
        else:
            _UFVS_CAL_CACHE = {}

    info = (_UFVS_CAL_CACHE.get("domains") or {}).get(dom) or {}
    now_m = datetime.now(timezone.utc).month
    season = "WARM" if 5 <= now_m <= 9 else "COOL"
    annual_tm = info.get("tier_medians_ibw") or {}
    seas_block = (info.get("seasonal_ibw") or {}).get(season) or {}
    seas_tm = seas_block.get("tier_medians_ibw") or {}
    active_tm: Dict[str, Any] = {}
    for tk in ("NONE", "BASE", "CONSIDERABLE", "EMERGENCY"):
        s_ent = seas_tm.get(tk) or {}
        a_ent = annual_tm.get(tk) or {}
        if int(s_ent.get("n") or 0) >= 5 and s_ent.get("median_3hr_in") is not None:
            active_tm[tk] = {"median_3hr_in": s_ent["median_3hr_in"], "n": int(s_ent["n"]), "scope": season}
        else:
            active_tm[tk] = {"median_3hr_in": a_ent.get("median_3hr_in"), "n": int(a_ent.get("n") or 0), "scope": "ANNUAL"}
    return {
        "domain": dom,
        "season": season,
        "years_all": _UFVS_CAL_CACHE.get("years_all"),
        "years_ibw": _UFVS_CAL_CACHE.get("years_ibw"),
        "n_11y": info.get("n_11y"),
        "n_ibw": info.get("n_ibw"),
        "n_ibw_season": seas_block.get("n_ibw"),
        "tier_medians_ibw": annual_tm,
        "tier_medians_active": active_tm,
        "opt_3hr_any_ffw_11y": info.get("opt_3hr_any_ffw_11y"),
        "opt_3hr_con_ffe_ibw": info.get("opt_3hr_con_ffe_ibw"),
    }


_STAGE2_PROD_BUNDLES = None
_ETOPO5_CONUS_CACHE = None
_CPC_LIVE_CACHE: Dict[str, Any] = {"loaded_ts": 0.0, "stack": None, "dates": None, "lats": None, "lons": None}


_VERIF_LOCK = threading.Lock()
_PRIOR_3H_FFW_CACHE: Dict[str, Any] = {"ts": 0.0, "geoms": []}


def check_prior_3h_ffw_overlap(poly: Polygon) -> int:
    """Counts deduplicated NWS Flash Flood Warnings (FF.W) active inside poly over the past 3 hours (5-min cache)."""
    from shapely.geometry import shape as _shape
    from shapely.ops import unary_union as _unary_union

    now_ts = time.time()
    if now_ts - float(_PRIOR_3H_FFW_CACHE.get("ts", 0.0)) > 300.0:
        now_utc = datetime.now(timezone.utc)
        sts = (now_utc - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%MZ")
        ets = now_utc.strftime("%Y-%m-%dT%H:%MZ")
        by_id: Dict[str, Any] = {}
        try:
            r = requests.get(
                "https://mesonet.agron.iastate.edu/geojson/sbw.geojson",
                params={"sts": sts, "ets": ets},
                headers=HEADERS,
                timeout=18,
            )
            if r.ok and r.text.strip().startswith("{"):
                for idx, feat in enumerate(r.json().get("features") or []):
                    props = feat.get("properties") or {}
                    if props.get("phenomena") != "FF" or props.get("significance") != "W":
                        continue
                    try:
                        g = _shape(feat["geometry"])
                        wid = f"{props.get('wfo', '')}_{props.get('eventid', idx)}"
                        by_id[wid] = _unary_union([by_id[wid], g]) if wid in by_id else g
                    except Exception:
                        continue
            _PRIOR_3H_FFW_CACHE["ts"] = now_ts
            _PRIOR_3H_FFW_CACHE["geoms"] = list(by_id.values())
        except Exception:
            pass
    geoms = _PRIOR_3H_FFW_CACHE.get("geoms") or []
    return sum(1 for g in geoms if poly.intersects(g))


def check_active_ffw_overlap(poly: Polygon) -> Dict[str, Any]:
    """Counts currently active NWS Flash Flood Warnings overlapping polygon (>0% area, v5 parity)."""
    from shapely.geometry import shape as _shape
    out: Dict[str, Any] = {"active_ffw_count": 0, "wfos": [], "status": "OK"}
    try:
        r = _resilient_gis_get(
            NOAA_WWA_URL,
            params={
                "where": "prod_type = 'Flash Flood Warning'",
                "outFields": "prod_type,wfo,expiration",
                "returnGeometry": "true",
                "f": "geojson",
                "t": int(time.time()),
            },
            headers=HEADERS,
            timeout=HTTP_TIMEOUT,
        )
        if not r.ok:
            out["status"] = f"HTTP_{r.status_code}"
            return out
        wfos = set()
        cnt = 0
        for feat in r.json().get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            try:
                g = _shape(geom)
                if not g.is_valid:
                    g = g.buffer(0)
                if poly.intersects(g) and poly.intersection(g).area > 0.0:
                    cnt += 1
                    w = (feat.get("properties") or {}).get("wfo")
                    if w:
                        wfos.add(str(w))
            except Exception:
                continue
        out["active_ffw_count"] = cnt
        out["wfos"] = sorted(wfos)
    except Exception as exc:
        out["status"] = f"ERR:{type(exc).__name__}"
    return out


def check_active_mpd_overlap(poly: Polygon) -> Dict[str, Any]:
    """Counts currently active WPC MPDs overlapping the candidate polygon."""
    from shapely.geometry import shape as _shape
    now_utc = datetime.now(timezone.utc)
    out: Dict[str, Any] = {"active_mpd_count": 0, "mpds": [], "status": "OK"}
    try:
        r = _resilient_gis_get(f"{WPC_DASHBOARD_GEOJSON}?t={int(time.time())}", headers=HEADERS, timeout=HTTP_TIMEOUT)
        if not r.ok:
            out["status"] = f"HTTP_{r.status_code}"
            return out
        cnt = 0
        ids = []
        for feat in r.json().get("features", []):
            pr = feat.get("properties") or {}
            if pr.get("dataType") != "MPD":
                continue
            vend = pr.get("valid_end_utc")
            if vend:
                try:
                    if datetime.fromisoformat(str(vend).replace("Z", "+00:00")) <= now_utc:
                        continue
                except Exception:
                    pass
            geom = feat.get("geometry")
            if not geom:
                continue
            try:
                g = _shape(geom)
                if not g.is_valid:
                    g = g.buffer(0)
                if poly.intersects(g) and poly.intersection(g).area > 0.0:
                    cnt += 1
                    lbl = pr.get("mpd_num") or pr.get("name") or pr.get("id")
                    if lbl is not None:
                        ids.append(str(lbl))
            except Exception:
                continue
        out["active_mpd_count"] = cnt
        out["mpds"] = ids[:5]
    except Exception as exc:
        out["status"] = f"ERR:{type(exc).__name__}"
    return out


def _get_etopo5_conus():
    global _ETOPO5_CONUS_CACHE
    if _ETOPO5_CONUS_CACHE is not None:
        return _ETOPO5_CONUS_CACHE
    import numpy as _np
    from pathlib import Path as _Path
    bin_path = _Path("stage2_cache") / "ETOPO5.DOS"
    if not bin_path.exists():
        return None
    raw = _np.fromfile(bin_path, dtype="<i2")
    if raw.size != 2160 * 4320:
        return None
    grid = raw.reshape((2160, 4320))
    lats_all = 90.0 - _np.arange(2160, dtype=_np.float64) / 12.0
    lons_360 = _np.arange(4320, dtype=_np.float64) / 12.0
    lat_mask = (lats_all >= 18.0) & (lats_all <= 55.0)
    lon_mask = (lons_360 >= 225.0) & (lons_360 <= 305.0)
    _ETOPO5_CONUS_CACHE = (
        grid[_np.ix_(lat_mask, lon_mask)].astype(_np.float32),
        lats_all[lat_mask],
        lons_360[lon_mask] - 360.0,
    )
    return _ETOPO5_CONUS_CACHE


_CPC_HIST_CACHE: Dict[str, Any] = {"years": None, "stack": None, "dates": None, "date_to_idx": {}, "lats": None, "lons": None}


def _get_live_cpc_stack(target_year: Optional[int] = None) -> Dict[str, Any]:
    import numpy as _np
    import pandas as _pd
    import xarray as _xr
    from pathlib import Path as _Path

    now_ts = time.time()
    cur_yr = datetime.now(timezone.utc).year
    is_hist_req = target_year is not None
    yr_hi = int(target_year) if is_hist_req else cur_yr
    yrs_want = [yr_hi - 1, yr_hi]

    if not is_hist_req:
        if _CPC_LIVE_CACHE["stack"] is not None and (now_ts - _CPC_LIVE_CACHE["loaded_ts"]) < 21600:
            return _CPC_LIVE_CACHE
    else:
        if yr_hi == cur_yr and _CPC_LIVE_CACHE["stack"] is not None:
            return _CPC_LIVE_CACHE
        if _CPC_HIST_CACHE["stack"] is not None and _CPC_HIST_CACHE["years"] == tuple(yrs_want):
            return _CPC_HIST_CACHE

    cache_dir = _Path("stage2_cache")
    cache_dir.mkdir(exist_ok=True)
    search_dirs = [cache_dir, _Path("cache"), _Path("benchmark_results/cache")]

    # Refresh current-year RT feed ONLY in live mode (never trigger network during historical replays)
    if not is_hist_req:
        cur_nc = cache_dir / f"cpc_us_{cur_yr}.nc"
        need_dl = (not cur_nc.exists()) or ((now_ts - cur_nc.stat().st_mtime) > 21600)
        if need_dl:
            try:
                u = f"https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/RT/precip.V1.0.{cur_yr}.nc"
                r = requests.get(u, headers=HEADERS, timeout=20)
                if r.ok and len(r.content) > 100_000:
                    tmp_nc = cache_dir / f"cpc_us_{cur_yr}.nc.tmp"
                    tmp_nc.write_bytes(r.content)
                    tmp_nc.replace(cur_nc)
            except Exception:
                pass

    arrays = []
    dates = []
    lats = lons = None
    for yr in yrs_want:
        nc = next((d / f"cpc_us_{yr}.nc" for d in search_dirs if (d / f"cpc_us_{yr}.nc").exists()), None)
        if nc is None:
            continue
        try:
            with _xr.open_dataset(nc) as ds:
                if lats is None:
                    lats = ds["lat"].values.astype(_np.float64)
                    lons_360 = ds["lon"].values.astype(_np.float64)
                    lons = _np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)
                p_mm = ds["precip"].values.astype(_np.float32)
                p_mm = _np.where((p_mm >= 0.0) & (p_mm <= 700.0), p_mm, _np.nan)
                arrays.append(p_mm / _np.float32(25.4))
                dates.extend(t.date() for t in _pd.to_datetime(ds["time"].values))
        except Exception:
            continue

    target_cache = _CPC_HIST_CACHE if is_hist_req else _CPC_LIVE_CACHE
    if arrays and lats is not None and lons is not None:
        target_cache.update({
            "loaded_ts": now_ts,
            "years": tuple(yrs_want),
            "stack": _np.concatenate(arrays, axis=0),
            "dates": dates,
            "date_to_idx": {d: i for i, d in enumerate(dates)},
            "lats": lats,
            "lons": lons,
        })
    return target_cache

    cache_dir = _Path("stage2_cache")
    cache_dir.mkdir(exist_ok=True)
    cur_yr = datetime.now(timezone.utc).year
    yrs_want = [cur_yr - 1, cur_yr]

    # Refresh current year RT file if missing or >6h old (fail-safe to local cache if offline)
    cur_nc = cache_dir / f"cpc_us_{cur_yr}.nc"
    need_dl = (not cur_nc.exists()) or ((now_ts - cur_nc.stat().st_mtime) > 21600)
    if need_dl:
        try:
            u = f"https://downloads.psl.noaa.gov/Datasets/cpc_us_precip/RT/precip.V1.0.{cur_yr}.nc"
            r = requests.get(u, headers=HEADERS, timeout=20)
            if r.ok and len(r.content) > 100_000:
                tmp_nc = cache_dir / f"cpc_us_{cur_yr}.nc.tmp"
                tmp_nc.write_bytes(r.content)
                tmp_nc.replace(cur_nc)
        except Exception:
            pass

    arrays = []
    dates = []
    lats = lons = None
    for yr in yrs_want:
        nc = cache_dir / f"cpc_us_{yr}.nc"
        if not nc.exists():
            continue
        try:
            with _xr.open_dataset(nc) as ds:
                if lats is None:
                    lats = ds["lat"].values.astype(_np.float64)
                    lons_360 = ds["lon"].values.astype(_np.float64)
                    lons = _np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)
                p_mm = ds["precip"].values.astype(_np.float32)
                p_mm = _np.where((p_mm >= 0.0) & (p_mm <= 700.0), p_mm, _np.nan)
                arrays.append(p_mm / _np.float32(25.4))
                dates.extend(t.date() for t in _pd.to_datetime(ds["time"].values))
        except Exception:
            continue

    if arrays and lats is not None and lons is not None:
        _CPC_LIVE_CACHE.update({
            "loaded_ts": now_ts,
            "stack": _np.concatenate(arrays, axis=0),
            "dates": dates,
            "date_to_idx": {d: i for i, d in enumerate(dates)},
            "lats": lats,
            "lons": lons,
        })
    return _CPC_LIVE_CACHE


def _poly_grid_mask(geom: Polygon, lats, lons):
    import numpy as _np
    minx, miny, maxx, maxy = geom.bounds
    pad_lat = abs(float(lats[1] - lats[0])) * 1.1
    pad_lon = abs(float(lons[1] - lons[0])) * 1.1
    r_idx = _np.where((lats >= miny - pad_lat) & (lats <= maxy + pad_lat))[0]
    c_idx = _np.where((lons >= minx - pad_lon) & (lons <= maxx + pad_lon))[0]
    if r_idx.size == 0 or c_idx.size == 0:
        return r_idx, c_idx, _np.zeros((0, 0), dtype=bool)
    lon2d, lat2d = _np.meshgrid(lons[c_idx], lats[r_idx])
    try:
        from shapely import contains_xy as _cxy
        m = _cxy(geom, lon2d, lat2d)
    except Exception:
        from shapely.geometry import Point as _Pt
        from shapely.prepared import prep as _prep
        pg = _prep(geom)
        m = _np.zeros(lon2d.shape, dtype=bool)
        for i in range(r_idx.size):
            for j in range(c_idx.size):
                if pg.contains(_Pt(float(lons[c_idx[j]]), float(lats[r_idx[i]]))):
                    m[i, j] = True
    return r_idx, c_idx, m


def extract_live_stage2_context(poly: Polygon, valid_utc: Optional[Any] = None) -> Dict[str, Any]:
    """Computes live polygon geometry, ETOPO5 topography, and latest CPC 1d-30d wetness (<15ms)."""
    import math as _math
    import numpy as _np
    from datetime import timedelta as _td

    cx, cy = float(poly.centroid.x), float(poly.centroid.y)
    kx = 111.320 * _math.cos(_math.radians(cy))
    ky = 110.574
    try:
        from shapely import transform as _shp_tf
        g_km = _shp_tf(poly, lambda xy: _np.column_stack([xy[:, 0] * kx, xy[:, 1] * ky]))
    except Exception:
        from shapely.ops import transform as _ops_tf
        g_km = _ops_tf(lambda x, y, z=None: (x * kx, y * ky), poly)

    area_km2 = float(g_km.area)
    perim_km = float(g_km.length)
    compact = (4.0 * _math.pi * area_km2 / (perim_km * perim_km)) if perim_km > 0 else 0.0
    minx, miny, maxx, maxy = g_km.bounds
    aspect = max(1e-3, float(maxx - minx)) / max(1e-3, float(maxy - miny))
    n_v = max(0, len(poly.exterior.coords) - 1) if poly.geom_type == "Polygon" else 0

    ctx: Dict[str, Any] = {
        "poly_area_km2": round(area_km2, 1),
        "poly_perim_km": round(perim_km, 1),
        "poly_compactness": round(compact, 4),
        "poly_bbox_aspect": round(aspect, 3),
        "poly_n_vertices": int(n_v),
        "elev_mean_m": 0.0,
        "elev_max_m": 0.0,
        "elev_min_m": 0.0,
        "elev_relief_m": 0.0,
        "elev_std_m": 0.0,
        "ant_1d_mean_in": 0.0, "ant_1d_max_in": 0.0,
        "ant_3d_mean_in": 0.0, "ant_3d_max_in": 0.0,
        "ant_7d_mean_in": 0.0, "ant_7d_max_in": 0.0,
        "ant_14d_mean_in": 0.0, "ant_14d_max_in": 0.0,
        "ant_30d_mean_in": 0.0, "ant_30d_max_in": 0.0,
        "ant_api_in": 0.0,
        "cpc_as_of": "N/A",
        "etopo5_ok": False,
    }

    # ETOPO5 Topography
    et = _get_etopo5_conus()
    if et is not None:
        etopo_sub, et_lats, et_lons = et
        er, ec, em = _poly_grid_mask(poly, et_lats, et_lons)
        if er.size > 0 and ec.size > 0 and _np.any(em):
            ev = _np.maximum(etopo_sub[_np.ix_(er, ec)][em], 0.0)
        else:
            ri = int(_np.argmin(_np.abs(et_lats - cy)))
            ci = int(_np.argmin(_np.abs(et_lons - cx)))
            ev = _np.array([max(0.0, float(etopo_sub[ri, ci]))], dtype=_np.float32)
        ctx["elev_mean_m"] = round(float(_np.mean(ev)), 1)
        ctx["elev_max_m"] = round(float(_np.max(ev)), 1)
        ctx["elev_min_m"] = round(float(_np.min(ev)), 1)
        ctx["elev_relief_m"] = round(ctx["elev_max_m"] - ctx["elev_min_m"], 1)
        ctx["elev_std_m"] = round(float(_np.std(ev)), 1)
        ctx["etopo5_ok"] = True

    # CPC Antecedent Precipitation (strict 12Z gauge-day boundary; replay-pure when valid_utc provided)
    explicit_cpc_ts = False
    if isinstance(valid_utc, datetime):
        now_utc = valid_utc.astimezone(timezone.utc) if valid_utc.tzinfo else valid_utc.replace(tzinfo=timezone.utc)
        explicit_cpc_ts = True
    elif isinstance(valid_utc, str) and valid_utc.strip():
        try:
            now_utc = datetime.fromisoformat(valid_utc.strip().replace("Z", "+00:00"))
            now_utc = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
            explicit_cpc_ts = True
        except Exception:
            now_utc = datetime.now(timezone.utc)
    else:
        now_utc = datetime.now(timezone.utc)

    cpc = _get_live_cpc_stack(target_year=now_utc.year if explicit_cpc_ts else None)
    if cpc.get("stack") is not None and cpc.get("dates"):
        stack = cpc["stack"]
        d2i = cpc["date_to_idx"]
        cpc_lats, cpc_lons = cpc["lats"], cpc["lons"]
        target_day = now_utc.date() if now_utc.hour >= 12 else (now_utc.date() - _td(days=1))
        end_i = d2i.get(target_day)
        as_of_d = target_day
        if end_i is None:
            for back in range(1, 7):
                cand = target_day - _td(days=back)
                if cand in d2i:
                    end_i = d2i[cand]
                    as_of_d = cand
                    break
        # Anti-leakage guard: allow latest-day RT fallback ONLY in live mode, never on historical timestamps
        if end_i is None and (not explicit_cpc_ts) and len(cpc["dates"]) >= 30:
            end_i = len(cpc["dates"]) - 1
            as_of_d = cpc["dates"][end_i]

        if end_i is not None and end_i >= 29 and (cpc["dates"][end_i] - cpc["dates"][end_i - 29]).days == 29:
            sl = slice(end_i - 29, end_i + 1)
            cr, cc, cm = _poly_grid_mask(poly, cpc_lats, cpc_lons)
            vals_30 = None
            if cr.size > 0 and cc.size > 0 and _np.any(cm):
                blk = stack[sl][:, cr, :][:, :, cc][:, cm]
                good = _np.any(~_np.isnan(blk), axis=0)
                if _np.any(good):
                    vals_30 = _np.nan_to_num(blk[:, good], nan=0.0)
            if vals_30 is None:
                ri = int(_np.argmin(_np.abs(cpc_lats - cy)))
                ci = int(_np.argmin(_np.abs(cpc_lons - cx)))
                r0, r1 = max(0, ri - 3), min(cpc_lats.size, ri + 4)
                c0, c1 = max(0, ci - 3), min(cpc_lons.size, ci + 4)
                sub_blk = stack[sl, r0:r1, c0:c1]
                valid_2d = _np.any(~_np.isnan(sub_blk), axis=0)
                if _np.any(valid_2d):
                    vr, vc = _np.where(valid_2d)
                    k = int(_np.argmin((cpc_lats[r0 + vr] - cy) ** 2 + (cpc_lons[c0 + vc] - cx) ** 2))
                    vals_30 = _np.nan_to_num(sub_blk[:, vr[k], vc[k]], nan=0.0)[:, None]
            if vals_30 is not None:
                api_w = _np.array([0.85 ** (29 - i) for i in range(30)], dtype=_np.float32)[:, None]
                for days in (1, 3, 7, 14, 30):
                    sc = _np.sum(vals_30[-days:, :], axis=0)
                    ctx[f"ant_{days}d_mean_in"] = round(float(_np.mean(sc)), 3)
                    ctx[f"ant_{days}d_max_in"] = round(float(_np.max(sc)), 3)
                ctx["ant_api_in"] = round(float(_np.mean(_np.sum(vals_30 * api_w, axis=0))), 3)
                ctx["cpc_as_of"] = str(as_of_d)

    return ctx


_STAGE2_V3_SHADOW_BUNDLES: Optional[Dict[str, Any]] = None
_LIVE_V3_ENV_CACHE: Dict[str, Any] = {"ts": 0.0, "flash": None, "hrrr": None}


def reload_stage2_prod_bundles() -> Dict[str, Any]:
    """Clears cached Stage 2 bundles so promoted or rolled-back .joblib files hot-reload cleanly."""
    global _STAGE2_PROD_BUNDLES, _STAGE2_V3_SHADOW_BUNDLES
    _STAGE2_PROD_BUNDLES = None
    _STAGE2_V3_SHADOW_BUNDLES = None
    return _load_stage2_prod_bundles()


def _load_stage2_prod_bundles() -> Dict[str, Any]:
    global _STAGE2_PROD_BUNDLES
    if _STAGE2_PROD_BUNDLES is not None:
        return _STAGE2_PROD_BUNDLES
    import joblib
    from pathlib import Path as _Path
    loaded: Dict[str, Any] = {}
    for key, fn in [
        ("any_ffw", "stage2_prod_any_ffw.joblib"),
        ("con_ffe", "stage2_prod_con_ffe.joblib"),
        ("ffe",     "stage2_prod_ffe.joblib"),
    ]:
        fp = _Path("models") / fn
        if fp.exists():
            loaded[key] = joblib.load(fp)
    _STAGE2_PROD_BUNDLES = loaded
    return _STAGE2_PROD_BUNDLES


def _load_stage2_v3_shadow_bundles() -> Dict[str, Any]:
    global _STAGE2_V3_SHADOW_BUNDLES
    if _STAGE2_V3_SHADOW_BUNDLES is not None:
        return _STAGE2_V3_SHADOW_BUNDLES
    import joblib
    from pathlib import Path as _Path
    loaded: Dict[str, Any] = {}
    for key, fn in [
        ("any_ffw", "stage2_v3_flash_hrrr_any_ffw.joblib"),
        ("con_ffe", "stage2_v3_flash_hrrr_con_ffe.joblib"),
        ("ffe",     "stage2_v3_flash_hrrr_ffe.joblib"),
    ]:
        fp = _Path("models") / fn
        if fp.exists():
            loaded[key] = joblib.load(fp)
    _STAGE2_V3_SHADOW_BUNDLES = loaded
    return _STAGE2_V3_SHADOW_BUNDLES


def _is_stage2_v3_suite(bundles: Dict[str, Any]) -> bool:
    hcols = (bundles.get("any_ffw") or {}).get("hydro_cols") or []
    return any(str(c).startswith(("urban_0p1_", "nlcd_", "flash_", "hrrr_")) for c in hcols)


def _predict_stage2_any_version_suite(df_row, bundles: Dict[str, Any]) -> Dict[str, Any]:
    if _is_stage2_v3_suite(bundles):
        from benchmark_v21_vs_v3_gate import predict_stage2_v3_suite
        return predict_stage2_v3_suite(df_row, bundles)
    from train_stage2_opt import predict_stage2_v2_suite
    return predict_stage2_v2_suite(df_row, bundles)


def _enrich_hctx_for_v3(poly: Polygon, hctx: Dict[str, Any], allow_live_fetch: bool = False) -> Dict[str, Any]:
    """Attaches cached 0.1-deg NLCD (+ optional live 5-min cached FLASH/HRRR) when v3 features are needed."""
    out = dict(hctx)
    if "urban_0p1_mean_pct" not in out and "nlcd_urban_mean_pct" not in out:
        try:
            import tle_qpf_engine as _tqe
            from train_stage2_flash_hrrr import extract_polygon_nlcd_0p1_features as _ext_nlcd
            if _tqe.NLCD_URBAN_PATH.exists():
                out.update(_ext_nlcd(poly, _tqe.load_or_fetch_nlcd_urban_0p1()))
        except Exception:
            pass
    if allow_live_fetch and "flash_crest_max" not in out:
        try:
            import met_hydro_features as _mhf
            now_s = time.time()
            if _LIVE_V3_ENV_CACHE["flash"] is None or (now_s - float(_LIVE_V3_ENV_CACHE["ts"])) > 300.0:
                _LIVE_V3_ENV_CACHE["flash"] = _mhf.fetch_mrms_flash_0p1(None)
                _LIVE_V3_ENV_CACHE["hrrr"] = _mhf.fetch_hrrr_f00_env_0p1(None)
                _LIVE_V3_ENV_CACHE["ts"] = now_s
            out.update(
                _mhf.extract_polygon_flash_hrrr_features(
                    poly,
                    _LIVE_V3_ENV_CACHE["flash"] or {"ok": False},
                    _LIVE_V3_ENV_CACHE["hrrr"] or {"ok": False},
                )
            )
        except Exception:
            pass
    try:
        from train_stage2_flash_hrrr import FLASH_RAW_COLS as _FRC, HRRR_RAW_COLS as _HRC
        for _rc in (_FRC + _HRC):
            if _rc not in out:
                out[_rc] = float("nan")
    except Exception:
        pass
    return out


_SHAP_GROUP_MAP = {
    # Ongoing FFWs
    "ffw_preexisting_count": "Active FFW",
    "ffw_prior_3h_count": "Active FFW",
    "has_preexisting_ffw": "Active FFW",
    "has_prior_3h_ffw": "Active FFW",
    # 1-3h Short-fuse rainfall intensity
    "pardig_peak_1hr_in": "1-3h Rain Rate",
    "pardig_peak_3hr_in": "1-3h Rain Rate",
    "log_p1": "1-3h Rain Rate",
    "log_p3": "1-3h Rain Rate",
    "ratio_1h_3h": "1-3h Rain Rate",
    "p3_rel_dom": "1-3h Rain Rate",
    "p3_diff_dom": "1-3h Rain Rate",
    # Storm total & footprint coverage
    "pardig_total_max_in": "Storm Total/Area",
    "pardig_total_mean_in": "Storm Total/Area",
    "pardig_frac_ge_1in_pct": "Storm Total/Area",
    "pardig_frac_ge_2in_pct": "Storm Total/Area",
    "log_tmax": "Storm Total/Area",
    "ratio_max_mean": "Storm Total/Area",
    "tail_beyond_3h": "Storm Total/Area",
    "area_1_to_2_ratio": "Storm Total/Area",
    "tot_rel_dom": "Storm Total/Area",
    "tot_diff_dom": "Storm Total/Area",
    "core2in_vol": "Storm Total/Area",
    # Antecedent moisture / CPC wetness
    "ant_1d_mean_in": "Antecedent Rain",
    "ant_1d_max_in": "Antecedent Rain",
    "ant_3d_mean_in": "Antecedent Rain",
    "ant_3d_max_in": "Antecedent Rain",
    "ant_7d_mean_in": "Antecedent Rain",
    "ant_7d_max_in": "Antecedent Rain",
    "ant_14d_mean_in": "Antecedent Rain",
    "ant_14d_max_in": "Antecedent Rain",
    "ant_30d_mean_in": "Antecedent Rain",
    "ant_30d_max_in": "Antecedent Rain",
    "ant_api_in": "Antecedent Rain",
    "log_ant_api": "Antecedent Rain",
    "log_ant_7d_max": "Antecedent Rain",
    "p3_plus_ant3d_max": "Antecedent Rain",
    "tmax_plus_ant7d_max": "Antecedent Rain",
    "p3_x_api": "Antecedent Rain",
    "ant_1d_to_7d_ratio": "Antecedent Rain",
    "ant7_rel_dom": "Antecedent Rain",
    "excess_3h_x_ant3d": "Antecedent Rain",
    # Terrain & relief
    "elev_mean_m": "Terrain Relief",
    "elev_max_m": "Terrain Relief",
    "elev_min_m": "Terrain Relief",
    "elev_relief_m": "Terrain Relief",
    "elev_std_m": "Terrain Relief",
    "log_elev_relief": "Terrain Relief",
    "p3_x_log_relief": "Terrain Relief",
    "relief_rel_dom": "Terrain Relief",
    # Prior MPD persistence
    "prior_mpd_24h_count": "Prior MPDs",
    "prior_mpd_72h_count": "Prior MPDs",
    "has_prior_mpd_24h": "Prior MPDs",
    "has_prior_mpd_72h": "Prior MPDs",
    # Geometry
    "poly_area_km2": "Box Footprint",
    "poly_perim_km": "Box Footprint",
    "poly_compactness": "Box Footprint",
    "poly_bbox_aspect": "Box Footprint",
    "poly_n_vertices": "Box Footprint",
    "log_area_km2": "Box Footprint",
    # Timing & Season
    "duration_hr": "Timing/Season",
    "is_warm": "Timing/Season",
    "hr_sin": "Timing/Season",
    "hr_cos": "Timing/Season",
    "doy_sin": "Timing/Season",
    "doy_cos": "Timing/Season",
    # Regional climo
    "centroid_lat": "Region/Climo",
    "centroid_lon": "Region/Climo",
    "xfer_any_logit": "Any-FFW Signal",
    "xfer_ffe_logit": "FFE Tail Signal",
}


def _shap_group_name(col: str) -> str:
    if col in _SHAP_GROUP_MAP:
        return _SHAP_GROUP_MAP[col]
    if col.startswith("dom_"):
        return "Region/Climo"
    if col.startswith("ant_") or "api" in col:
        return "Antecedent Rain"
    if col.startswith("elev_") or "relief" in col:
        return "Terrain Relief"
    if "urban_0p1" in col or col.startswith("nlcd_") or "_nlcd" in col:
        return "Urban Impervious"
    if col.startswith("flash_") or "_flash_" in col:
        return "MRMS FLASH Hydro"
    if any(k in col for k in ("corfidi", "slow_mover", "mean_wind", "llj850", "mfc", "sfc_conv", "omega700", "forcing_idx", "ivt", "v850", "u850", "850_300")):
        return "Storm Motion/Flux"
    if col.startswith("hrrr_") or any(k in col for k in ("pwat", "mucape", "mlcape", "mucin", "wcd", "warm_rain", "lcl", "k_index")):
        return "HRRR Moisture/CAPE"
    if col.startswith("pardig_") or col.startswith("p3_") or col.startswith("tot_"):
        return "1-3h Rain Rate"
    return col


def _compute_stage2_shap_drivers(
    df_row,
    bundles: Dict[str, Any],
    suite: Dict[str, Any],
    raw_row: Dict[str, Any],
) -> Dict[str, Any]:
    """Computes exact LightGBM TreeSHAP (pred_contrib=True) grouped into physical forecaster drivers."""
    import math as _math
    import numpy as _np
    from train_stage1_ml import build_features as build_stage1_features
    from train_stage2_opt import build_stage2_v2_features

    def _logit(p: float) -> float:
        pc = min(1.0 - 1e-6, max(1e-6, float(p)))
        return _math.log(pc / (1.0 - pc))

    def _sig(z: float) -> float:
        return 1.0 / (1.0 + _math.exp(-max(-30.0, min(30.0, z))))

    X_core_all, _ = build_stage1_features(df_row)
    z_any = _logit(suite["any_ffw"][0])
    z_ffe = _logit(suite["ffe"][0])

    per_tier: Dict[str, List[Dict[str, Any]]] = {}
    is_v3_shap = _is_stage2_v3_suite(bundles)
    if is_v3_shap:
        from train_stage2_flash_hrrr import build_stage2_v3_features
    for tier_key in ("any_ffw", "con_ffe", "ffe"):
        b = bundles.get(tier_key)
        if not b:
            continue
        xfer = {"xfer_any_logit": _np.array([z_any]), "xfer_ffe_logit": _np.array([z_ffe])} if tier_key == "con_ffe" else None
        dom_st = b.get("dom_stats") or (bundles.get("any_ffw") or {}).get("dom_stats")
        if is_v3_shap:
            X_hydro_all, _ = build_stage2_v3_features(df_row, dom_st, xfer_logits=xfer)
            Xh = X_hydro_all.reindex(columns=b["hydro_cols"]).astype(float)
        else:
            X_hydro_all, _ = build_stage2_v2_features(df_row, dom_st, xfer_logits=xfer)
            Xh = X_hydro_all.reindex(columns=b["hydro_cols"], fill_value=0.0).astype(float)
        Xc = X_core_all.reindex(columns=b["core_cols"], fill_value=0.0).astype(float)

        mc = b.get("meta_calibrator") or b.get("stack_calibrator") or b.get("calibrator")
        if mc is not None and hasattr(mc, "coef_") and mc.coef_.size >= 2:
            w_c, w_h = float(mc.coef_.ravel()[0]), float(mc.coef_.ravel()[1])
        elif isinstance(b.get("meta_weights"), (list, tuple)) and len(b["meta_weights"]) >= 2:
            w_c, w_h = float(b["meta_weights"][0]), float(b["meta_weights"][1])
        else:
            bs = b.get("blend_share") or {}
            w_c = float(bs.get("core_pct", 30.0)) / 100.0
            w_h = float(bs.get("hydro_pct", 70.0)) / 100.0

        c_contribs = []
        for m in (b.get("core_estimators") or b.get("core_models") or []):
            bst = m.booster_ if hasattr(m, "booster_") else m
            arr = _np.asarray(bst.predict(Xc, pred_contrib=True), dtype=float)
            c_contribs.append(arr[0, :-1] if arr.ndim == 2 else arr[:-1])
        h_contribs = []
        for m in (b.get("hydro_estimators") or b.get("hydro_models") or []):
            bst = m.booster_ if hasattr(m, "booster_") else m
            arr = _np.asarray(bst.predict(Xh, pred_contrib=True), dtype=float)
            h_contribs.append(arr[0, :-1] if arr.ndim == 2 else arr[:-1])

        group_dz: Dict[str, float] = {}
        if c_contribs:
            mean_c = _np.mean(c_contribs, axis=0)
            for col, val in zip(b["core_cols"], mean_c):
                g = _shap_group_name(col)
                group_dz[g] = group_dz.get(g, 0.0) + w_c * float(val)
        if h_contribs:
            mean_h = _np.mean(h_contribs, axis=0)
            for col, val in zip(b["hydro_cols"], mean_h):
                g = _shap_group_name(col)
                group_dz[g] = group_dz.get(g, 0.0) + w_h * float(val)

        p_tier = float(suite[tier_key][0])
        z_tier = _logit(p_tier)
        ranked = []
        for grp, dz in group_dz.items():
            # Skip pure meta-transfer groups in primary readability unless large
            delta_pct = round(100.0 * (p_tier - _sig(z_tier - dz)), 1)
            if abs(delta_pct) < 0.5:
                continue
            detail = grp
            if grp == "1-3h Rain Rate":
                detail = f"3h peak {raw_row.get('pardig_peak_3hr_in', 0):.2f}\", 1h {raw_row.get('pardig_peak_1hr_in', 0):.2f}\""
            elif grp == "Active FFW":
                detail = f"Preexisting FFWs: {int(raw_row.get('ffw_preexisting_count', 0))}"
            elif grp == "Antecedent Rain":
                detail = f"CPC 7d {raw_row.get('ant_7d_mean_in', 0):.2f}\", API {raw_row.get('ant_api_in', 0):.2f}\""
            elif grp == "Terrain Relief":
                detail = f"ETOPO5 relief {round(float(raw_row.get('elev_relief_m', 0)))} m"
            elif grp == "Storm Total/Area":
                detail = f"Total max {raw_row.get('pardig_total_max_in', 0):.2f}\", >=1in {raw_row.get('pardig_frac_ge_1in_pct', 0):.0f}%"
            elif grp == "MRMS FLASH Hydro":
                _cr = raw_row.get("flash_crest_max")
                _fg = raw_row.get("flash_ffgmax_max")
                _parts = []
                if _cr is not None and not _math.isnan(float(_cr)):
                    _parts.append(f"CREST {float(_cr):.1f}")
                if _fg is not None and not _math.isnan(float(_fg)):
                    _parts.append(f"FFG {float(_fg):.0f}%")
                detail = "MRMS FLASH " + (", ".join(_parts) if _parts else "hydrologic response")
            elif grp == "HRRR Moisture/CAPE":
                _pw = raw_row.get("hrrr_pwat_mm_max")
                _pc = raw_row.get("hrrr_pwat_pct_max")
                _cp = raw_row.get("hrrr_mucape_max")
                _parts = []
                if _pw is not None and not _math.isnan(float(_pw)):
                    _parts.append(f"PWAT {float(_pw):.0f} mm" + (f" ({float(_pc):.0f}%)" if _pc is not None and not _math.isnan(float(_pc)) else ""))
                if _cp is not None and not _math.isnan(float(_cp)):
                    _parts.append(f"MUCAPE {float(_cp):.0f}")
                detail = ", ".join(_parts) if _parts else "HRRR thermodynamic environment"
            elif grp == "Storm Motion/Flux":
                _cf = raw_row.get("hrrr_corfidi_kt_min")
                _iv = raw_row.get("hrrr_ivt_proxy_max")
                _parts = []
                if _cf is not None and not _math.isnan(float(_cf)):
                    _parts.append(f"Corfidi {float(_cf):.0f} kt")
                if _iv is not None and not _math.isnan(float(_iv)):
                    _parts.append(f"850-flux {float(_iv):.0f}")
                detail = ", ".join(_parts) if _parts else "Propagation & moisture flux"
            elif grp == "Urban Impervious":
                _um = raw_row.get("urban_0p1_mean_pct") if raw_row.get("urban_0p1_mean_pct") is not None else raw_row.get("nlcd_urban_mean_pct")
                _u9 = raw_row.get("urban_0p1_p90_pct") if raw_row.get("urban_0p1_p90_pct") is not None else raw_row.get("nlcd_urban_p90_pct")
                detail = f"NLCD mean {float(_um):.1f}%, p90 {float(_u9):.0f}%" if (_um is not None and not _math.isnan(float(_um)) and _u9 is not None and not _math.isnan(float(_u9))) else "NLCD 0.1-deg impervious cover"
            ranked.append({
                "label": grp,
                "delta_pct": delta_pct,
                "delta_logit": round(dz, 3),
                "detail": detail,
            })
        ranked.sort(key=lambda x: abs(x["delta_pct"]), reverse=True)
        per_tier[tier_key] = ranked[:4]

    # Primary one-line attribution focuses on Any-FFW (or FFE if FFE threshold triggered)
    primary_key = "ffe" if float(suite["ffe"][0]) >= float(bundles["ffe"].get("prob_thresh", 0.11)) else "any_ffw"
    return {
        "method": "LightGBM TreeSHAP (meta-weighted)",
        "primary_tier": primary_key,
        "primary": (per_tier.get(primary_key) or [])[:3],
        "by_tier": per_tier,
    }


def score_stage2_prod_ml(
    poly: Polygon,
    ufvs_ctx: Dict[str, Any],
    wn3: Optional[Dict[str, Any]] = None,
    active_ffw_count: int = 0,
    active_mpd_count: int = 0,
    qpf_override: Optional[Dict[str, Any]] = None,
    hydro_ctx: Optional[Dict[str, Any]] = None,
    prior_3h_ffw_count: Optional[int] = None,
    compute_shap: bool = True,
    valid_utc: Optional[Any] = None,
    include_v3_shadow: bool = False,
) -> Dict[str, Any]:
    """Runs the coherent 3-tier Stage 2 Production Suite (2016-2026) with live ETOPO5 + CPC."""
    import math as _math
    import os as _os
    import pandas as _pd
    from train_stage2_opt import predict_stage2_v2_suite

    bundles = _load_stage2_prod_bundles()
    if len(bundles) < 3:
        return {"status": "MODELS_MISSING", "error": "Run train_stage2_prod.py to build models/stage2_prod_*.joblib"}

    dom = ufvs_ctx.get("domain") or "Other / OCONUS"
    raw_vts = valid_utc
    if raw_vts is None and isinstance(qpf_override, dict):
        raw_vts = qpf_override.get("valid_utc") or qpf_override.get("issue_utc")
    explicit_ts = False
    if isinstance(raw_vts, datetime):
        now_utc = raw_vts.astimezone(timezone.utc) if raw_vts.tzinfo else raw_vts.replace(tzinfo=timezone.utc)
        explicit_ts = True
    elif isinstance(raw_vts, str) and raw_vts.strip():
        try:
            now_utc = datetime.fromisoformat(raw_vts.strip().replace("Z", "+00:00"))
            if now_utc.tzinfo is None:
                now_utc = now_utc.replace(tzinfo=timezone.utc)
            else:
                now_utc = now_utc.astimezone(timezone.utc)
            explicit_ts = True
        except Exception:
            now_utc = datetime.now(timezone.utc)
    else:
        now_utc = datetime.now(timezone.utc)
    season = ("WARM" if 5 <= now_utc.month <= 9 else "COOL") if explicit_ts else (ufvs_ctx.get("season") or ("WARM" if 5 <= now_utc.month <= 9 else "COOL"))
    tm = ufvs_ctx.get("tier_medians_active") or ufvs_ctx.get("tier_medians_ibw") or {}
    is_v3_active = _is_stage2_v3_suite(bundles)
    want_shadow = bool((include_v3_shadow or _os.environ.get("METWATCH_SHADOW_V3") == "1") and not is_v3_active)
    hctx = hydro_ctx if hydro_ctx is not None else extract_live_stage2_context(poly, valid_utc=now_utc if explicit_ts else None)
    if is_v3_active or want_shadow:
        hctx = _enrich_hctx_for_v3(poly, hctx, allow_live_fetch=(not explicit_ts and qpf_override is None and hydro_ctx is None))

    def _med(k: str, fallback: float) -> float:
        entry = tm.get(k) or {}
        v = entry.get("median_3hr_in")
        return float(v) if v is not None else fallback

    if qpf_override:
        src_lbl = str(qpf_override.get("source") or "What-If QPF (Interactive)")
        p3 = max(0.0, float(qpf_override.get("peak_3hr_in", 1.5)))
        p1 = max(0.0, float(qpf_override.get("peak_1hr_in", round(p3 * 0.55, 2))))
        tmax = max(p3, float(qpf_override.get("total_max_in", round(p3 * 1.25, 2))))
        tmean = float(qpf_override.get("total_mean_in", round(max(0.10, tmax * 0.42), 2)))
        f1 = min(100.0, max(0.0, float(qpf_override.get("frac_ge_1in_pct", 35.0))))
        if qpf_override.get("frac_ge_2in_pct") is not None:
            f2 = min(f1, max(0.0, float(qpf_override["frac_ge_2in_pct"])))
        else:
            f2 = round(f1 * min(0.85, max(0.0, (tmax - 1.8) / max(tmax, 2.0))), 1) if tmax >= 2.0 else 0.0
        dur = max(1.0, min(12.0, float(qpf_override.get("duration_hr", 5.0))))
        pre_cnt = max(0, int(round(float(qpf_override.get("preexisting_ffw", active_ffw_count)))))
        prior_3h = max(pre_cnt, int(round(float(qpf_override.get("prior_3h_ffw", prior_3h_ffw_count if prior_3h_ffw_count is not None else pre_cnt)))))
        prior_mpd = max(0, int(round(float(qpf_override.get("prior_mpd_24h", active_mpd_count)))))
    elif wn3 and wn3.get("status") == "ACTIVE" and wn3.get("max_3hr_p90_in") is not None:
        src_lbl = f"WeatherNext 3 p90 ({wn3.get('init_utc', '')})"
        p3 = max(0.0, float(wn3.get("max_3hr_p90_in", 0.0)))
        p1 = max(0.0, float(wn3.get("max_1hr_p90_in") or round(p3 * 0.55, 2)))
        tmax = max(p3, float(wn3.get("max_6hr_p90_in") or round(p3 * 1.25, 2)))
        tmean = max(0.0, float(wn3.get("areal_6hr_mean_in") if wn3.get("areal_6hr_mean_in") is not None else (wn3.get("max_3hr_mean_in") or 0.0)))
        if wn3.get("area_ge_1in_pct") is not None:
            f1 = float(wn3["area_ge_1in_pct"])
            f2 = float(wn3.get("area_ge_2in_pct") or 0.0)
            dur = float(max(0, min(6, int(wn3.get("active_precip_hrs") or 0))))
        elif tmax < 0.15:
            f1, f2, dur = 0.0, 0.0, 0.0
        else:
            f1 = min(100.0, round(min(90.0, tmean * 38.0), 1))
            f2 = round(f1 * min(0.85, max(0.0, (tmax - 1.8) / max(tmax, 2.0))), 1) if tmax >= 2.0 else 0.0
            dur = 5.0 if tmax >= 0.5 else 2.0
        pre_cnt = max(0, int(active_ffw_count))
        prior_3h = max(pre_cnt, int(prior_3h_ffw_count or 0))
        prior_mpd = max(0, int(active_mpd_count))
    else:
        src_lbl = f"UFVS {dom} {season} Base Median (What-If Ready)"
        p3 = round(_med("BASE", 1.75), 2)
        p1 = round(p3 * 0.55, 2)
        tmax = round(p3 * 1.25, 2)
        tmean = round(max(0.10, tmax * 0.42), 2)
        f1 = 35.0
        f2 = round(f1 * min(0.85, max(0.0, (tmax - 1.8) / max(tmax, 2.0))), 1) if tmax >= 2.0 else 0.0
        dur = 5.0
        pre_cnt = max(0, int(active_ffw_count))
        prior_3h = max(pre_cnt, int(prior_3h_ffw_count or 0))
        prior_mpd = max(0, int(active_mpd_count))

    doy = now_utc.timetuple().tm_yday
    row = {
        "issue_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ufvs_domain": dom,
        "season": season,
        "duration_hr": dur,
        "centroid_lat": float(poly.centroid.y),
        "centroid_lon": float(poly.centroid.x),
        "pardig_peak_1hr_in": p1,
        "pardig_peak_3hr_in": p3,
        "pardig_total_max_in": tmax,
        "pardig_total_mean_in": tmean,
        "pardig_frac_ge_1in_pct": f1,
        "pardig_frac_ge_2in_pct": f2,
        "ffw_preexisting_count": float(pre_cnt),
        "ffw_prior_3h_count": float(prior_3h),
        "doy_sin": _math.sin(2.0 * _math.pi * doy / 365.25),
        "doy_cos": _math.cos(2.0 * _math.pi * doy / 365.25),
        "prior_mpd_24h_count": float(prior_mpd),
        "prior_mpd_72h_count": float(prior_mpd),
        **{k: hctx[k] for k in hctx if k not in ("cpc_as_of", "etopo5_ok")},
    }
    df_row = _pd.DataFrame([row])
    suite = _predict_stage2_any_version_suite(df_row, bundles)
    _v3_shadow_out = None
    if want_shadow:
        _sh_b = _load_stage2_v3_shadow_bundles()
        if len(_sh_b) == 3:
            try:
                _sh_s = _predict_stage2_any_version_suite(df_row, _sh_b)
                _v3_shadow_out = {k: round(100.0 * float(_sh_s[k][0]), 1) for k in ("any_ffw", "con_ffe", "ffe")}
            except Exception:
                _v3_shadow_out = None
    if compute_shap:
        try:
            _shap_info = _compute_stage2_shap_drivers(df_row, bundles, suite, row)
        except Exception:
            _shap_info = {"method": "LightGBM TreeSHAP", "primary_tier": "any_ffw", "primary": [], "by_tier": {}}
    else:
        _shap_info = None

    tiers: Dict[str, Any] = {}
    for key in ("any_ffw", "con_ffe", "ffe"):
        prob = float(suite[key][0])
        thr = float(bundles[key].get("prob_thresh", 0.35))
        tiers[key] = {
            "prob": round(prob, 4),
            "prob_pct": round(100.0 * prob, 1),
            "thresh_pct": round(100.0 * thr, 1),
            "triggered": bool(prob >= thr),
        }

    return {
        "status": "READY",
        "model_suite": "Stage 2 Prod v3.0 (FLASH + HRRR + 0.1-deg NLCD Stacked 3-Tier)" if is_v3_active else "Stage 2 Prod v2.1 (2016-2026 Stacked 3-Tier)",
        "source": src_lbl,
        "domain": dom,
        "season": season,
        "inputs": {
            "peak_1hr_in": round(p1, 2),
            "peak_3hr_in": round(p3, 2),
            "total_max_in": round(tmax, 2),
            "total_mean_in": round(tmean, 2),
            "frac_ge_1in_pct": round(f1, 1),
            "frac_ge_2in_pct": round(f2, 1),
            "duration_hr": round(dur, 1),
            "preexisting_ffw": pre_cnt,
            "prior_mpd_24h": prior_mpd,
        },
        "hydro_context": {
            "poly_area_km2": hctx["poly_area_km2"],
            "elev_relief_m": hctx["elev_relief_m"],
            "elev_mean_m": hctx["elev_mean_m"],
            "ant_1d_mean_in": hctx["ant_1d_mean_in"],
            "ant_7d_mean_in": hctx["ant_7d_mean_in"],
            "ant_30d_mean_in": hctx["ant_30d_mean_in"],
            "ant_api_in": hctx["ant_api_in"],
            "cpc_as_of": hctx["cpc_as_of"],
        },
        "any_ffw": tiers["any_ffw"],
        "con_ffe": tiers["con_ffe"],
        "ffe": tiers["ffe"],
        "shap_drivers": _shap_info,
        **({"v3_shadow": _v3_shadow_out} if _v3_shadow_out is not None else {}),
    }


# ---------------------------------------------------------------------------
# Live WeatherNext 3 Forecast Calibrator (Hot-Reloading Post-Processor)
# ---------------------------------------------------------------------------
_WN3_CAL_WRAPPER_INSTALLED = True
_WN3_CAL_CACHE: Dict[str, Any] = {"mtime": 0.0, "bundle": None}
_WN3_CAL_PATH = Path("models") / "stage2_wn3_calibrator_v1.joblib"


def _load_wn3_calibrator_bundle() -> Optional[Dict[str, Any]]:
    if not _WN3_CAL_PATH.exists():
        return None
    try:
        mt = float(_WN3_CAL_PATH.stat().st_mtime)
        if _WN3_CAL_CACHE["bundle"] is not None and _WN3_CAL_CACHE["mtime"] == mt:
            return _WN3_CAL_CACHE["bundle"]
        import joblib as _jl_w3
        b = _jl_w3.load(_WN3_CAL_PATH)
        if isinstance(b, dict) and b.get("production_ready") and b.get("models"):
            _WN3_CAL_CACHE.update({"mtime": mt, "bundle": b})
            return b
    except Exception:
        return None
    return None


_score_stage2_prod_ml_raw = score_stage2_prod_ml


def score_stage2_prod_ml(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    res = _score_stage2_prod_ml_raw(*args, **kwargs)
    wn3 = kwargs.get("wn3") if "wn3" in kwargs else (args[2] if len(args) > 2 else None)
    qpf_override = kwargs.get("qpf_override") if "qpf_override" in kwargs else (args[5] if len(args) > 5 else None)
    if qpf_override is not None or not isinstance(wn3, dict) or wn3.get("status") != "ACTIVE":
        return res

    bundle = _load_wn3_calibrator_bundle()
    if bundle is None:
        return res

    try:
        import math as _m_w3
        import pandas as _pd_w3

        def _lg(pct: float) -> float:
            p = min(1.0 - 1e-4, max(1e-4, float(pct) / 100.0))
            return _m_w3.log(p / (1.0 - p))

        raw_any = float((res.get("any_ffw") or {}).get("prob_pct", 0.0))
        raw_con = float((res.get("con_ffe") or {}).get("prob_pct", 0.0))
        raw_ffe = float((res.get("ffe") or {}).get("prob_pct", 0.0))

        m3_mean = float(wn3.get("max_3hr_mean_in") or 0.0)
        m3_p90 = float(wn3.get("max_3hr_p90_in") or 0.0)
        m6_mean = float(wn3.get("max_6hr_mean_in") or m3_mean * 1.25)
        m6_p90 = float(wn3.get("max_6hr_p90_in") or m3_p90 * 1.25)

        valid_utc = kwargs.get("valid_utc") if "valid_utc" in kwargs else (args[9] if len(args) > 9 else None)
        ref_dt = valid_utc.astimezone(timezone.utc) if isinstance(valid_utc, datetime) else datetime.now(timezone.utc)
        lag_h = 6.0
        init_s = str(wn3.get("init_utc") or "")
        if init_s:
            try:
                idt = datetime.fromisoformat(init_s.replace("Z", "+00:00"))
                lag_h = max(1.0, min(36.0, (ref_dt - idt).total_seconds() / 3600.0))
            except Exception:
                pass

        feat_row = {
            "s2_any_logit": _lg(raw_any),
            "s2_con_logit": _lg(raw_con),
            "s2_ffe_logit": _lg(raw_ffe),
            "wn3_max_1hr_p90_in": float(wn3.get("max_1hr_p90_in") or 0.0),
            "wn3_max_3hr_mean_in": m3_mean,
            "wn3_max_3hr_p90_in": m3_p90,
            "wn3_max_6hr_p90_in": m6_p90,
            "wn3_spread_3h_in": float(wn3.get("spread_3hr_in") if wn3.get("spread_3hr_in") is not None else max(0.0, m3_p90 - m3_mean)),
            "wn3_spread_6h_in": float(wn3.get("spread_6hr_in") if wn3.get("spread_6hr_in") is not None else max(0.0, m6_p90 - m6_mean)),
            "wn3_ratio_p90_mean": (m3_p90 + 0.10) / (m3_mean + 0.10),
            "wn3_area_ge1_pct": float(wn3.get("area_ge_1in_pct") or 0.0),
            "wn3_area_ge2_pct": float(wn3.get("area_ge_2in_pct") or 0.0),
            "wn3_liquid_frac_pct": float(wn3.get("liquid_frac_pct") if wn3.get("liquid_frac_pct") is not None else 100.0),
            "lag_h": lag_h,
        }
        X = _pd_w3.DataFrame([feat_row]).reindex(columns=bundle["feature_cols"], fill_value=0.0)
        models = bundle["models"]
        c_any = 100.0 * float(models["y_any"].predict_proba(X)[0, 1]) if "y_any" in models else raw_any
        c_con = 100.0 * float(models["y_con"].predict_proba(X)[0, 1]) if "y_con" in models else raw_con
        c_ffe = 100.0 * float(models["y_ffe"].predict_proba(X)[0, 1]) if "y_ffe" in models else raw_ffe

        # Enforce strict probability monotonicity: Any-FFW >= Con+FFE >= FFE
        c_con = min(c_any, c_con)
        c_ffe = min(c_con, c_ffe)

        for k_tier, new_val, def_thr in (("any_ffw", c_any, 37.0), ("con_ffe", c_con, 37.0), ("ffe", c_ffe, 14.0)):
            td = res.get(k_tier)
            if isinstance(td, dict):
                nv = round(float(new_val), 1)
                td["raw_prob_pct"] = td.get("prob_pct")
                td["prob_pct"] = nv
                thr = float(td.get("threshold_pct", td.get("thr_pct", def_thr)))
                for bk in ("alert", "triggered", "exceeds", "above_threshold"):
                    if bk in td:
                        td[bk] = bool(nv >= thr)

        if isinstance(res.get("source"), str) and "WN3 Cal" not in res["source"]:
            res["source"] = f"{res['source']} + WN3 Cal (N={bundle.get('n_cases', 0)})"
        if isinstance(res.get("input_source"), str) and "WN3 Cal" not in res["input_source"]:
            res["input_source"] = f"{res['input_source']} + WN3 Cal (N={bundle.get('n_cases', 0)})"
        if isinstance(res.get("qpf_source"), str) and "WN3 Cal" not in res["qpf_source"]:
            res["qpf_source"] = f"{res['qpf_source']} + WN3 Cal (N={bundle.get('n_cases', 0)})"
        res["wn3_calibrator"] = {
            "active": True,
            "n_cases": int(bundle.get("n_cases", 0)),
            "raw_any_pct": round(raw_any, 1),
            "raw_con_pct": round(raw_con, 1),
            "raw_ffe_pct": round(raw_ffe, 1),
        }
    except Exception:
        pass
    return res

_REPLAY_OOF_CACHE: Optional[Dict[str, Any]] = None


def _load_replay_oof_cache() -> Dict[str, Any]:
    global _REPLAY_OOF_CACHE
    if _REPLAY_OOF_CACHE is not None:
        return _REPLAY_OOF_CACHE
    oof_path = BENCHMARK_DIR / "stage2_replay_oof_2016_2026.json"
    if oof_path.exists():
        try:
            _REPLAY_OOF_CACHE = json.loads(oof_path.read_text(encoding="utf-8"))
        except Exception:
            _REPLAY_OOF_CACHE = {"records": {}, "thresholds_pct": {"any_ffw": 37.0, "con_ffe": 37.0, "ffe": 14.0}}
    else:
        _REPLAY_OOF_CACHE = {"records": {}, "thresholds_pct": {"any_ffw": 37.0, "con_ffe": 37.0, "ffe": 14.0}}
    return _REPLAY_OOF_CACHE


def enrich_replay_geojson_with_stage2(gj: Dict[str, Any]) -> Dict[str, Any]:
    """Attaches strictly out-of-sample LOYO Stage 2 3-tier probabilities & hydrology to Replay features."""
    if not isinstance(gj, dict) or not isinstance(gj.get("features"), list):
        return gj
    cache = _load_replay_oof_cache()
    recs = cache.get("records") or {}
    if not recs:
        return gj
    for feat in gj["features"]:
        pr = feat.get("properties")
        if not isinstance(pr, dict):
            continue
        try:
            key = f"{int(pr['year'])}_{int(pr['mpd_num'])}"
        except Exception:
            continue
        rec = recs.get(key)
        if not rec:
            continue
        pr["ml_any_pct"] = rec["any_pct"]
        pr["ml_con_pct"] = rec["con_pct"]
        pr["ml_ffe_pct"] = rec["ffe_pct"]
        pr["ml_con_mode"] = rec.get("con_mode", "IBW_LOYO")
        pr["ml_model_ver"] = rec.get("model_ver", "v3.0")
        pr["s2_area_km2"] = rec.get("area_km2")
        pr["s2_relief_m"] = rec.get("relief_m")
        pr["s2_ant_1d"] = rec.get("ant_1d")
        pr["s2_ant_7d"] = rec.get("ant_7d")
        pr["s2_ant_api"] = rec.get("ant_api")
        pr["s2_prior_mpd_24h"] = rec.get("prior_mpd_24h")
    gj["stage2_ml_thresholds_pct"] = cache.get("thresholds_pct") or {"any_ffw": 37.0, "con_ffe": 37.0, "ffe": 14.0}
    return gj

class MetWatchHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, code: int = 200) -> None:
        import math as _math_json

        def _clean_json(obj: Any) -> Any:
            if isinstance(obj, float):
                return obj if _math_json.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: _clean_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_clean_json(x) for x in obj]
            return obj

        body = json.dumps(_clean_json(data), allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/wn3_status":
            try:
                import wn3_engine as _w3s
                self._send_json(_w3s.get_wn3_status_summary())
            except Exception as exc:
                self._send_json({"active": False, "error": str(exc)[:120]})
            return
        if self.path.split("?", 1)[0] == "/api/lightningcast":
            import json as _json_lc, time as _time_lc
            now_ts = _time_lc.time()
            if not hasattr(self.__class__, "_lc_live_cache"):
                self.__class__._lc_live_cache = {"ts": 0.0, "data": None}
            lc_c = self.__class__._lc_live_cache
            if lc_c["data"] is not None and (now_ts - lc_c["ts"] < 60.0):
                out_lc = lc_c["data"]
            else:
                try:
                    import met_hydro_features as _mhf_lc
                    r_lc = _mhf_lc.fetch_lightningcast_v2(None)
                    out_lc = {
                        "ok": bool(r_lc.get("ok")),
                        "valid_utc": r_lc.get("valid_utc") or next(iter((r_lc.get("timestamps") or {}).values()), ""),
                        "seam_lon": r_lc.get("seam_lon"),
                        "feature_count": int(r_lc.get("feature_count", 0)),
                        "geojson": r_lc.get("geojson") or {"type": "FeatureCollection", "features": []},
                    }
                    lc_c.update({"ts": now_ts, "data": out_lc})
                except Exception as exc:
                    out_lc = {"ok": False, "error": str(exc)[:140], "geojson": {"type": "FeatureCollection", "features": []}}
            body = _json_lc.dumps(out_lc).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split("?", 1)[0] == "/api/ml_drift":
            base_dir = Path(__file__).resolve().parent
            for cand in (
                LOCAL_STATE_DIR / "ml_drift_summary.json",
                base_dir / "benchmark_results" / "ml_drift_summary.json",
                base_dir / "docs" / "data" / "ml_drift_summary.json",
            ):
                if cand.exists():
                    try:
                        self._send_json(json.loads(cand.read_text(encoding="utf-8")))
                        return
                    except Exception:
                        continue
            self._send_json({"status": "UNAVAILABLE"}, code=404)
            return
        if self.path.split("?", 1)[0] == "/api/tle_verification":
            force_v = "refresh=1" in self.path
            base_dir = Path(__file__).resolve().parent
            tracked_v = base_dir / "benchmark_results" / "tle_verification_summary.json"
            local_v = LOCAL_STATE_DIR / "tle_verification_summary.json"
            docs_v = base_dir / "docs" / "data" / "tle_verification_summary.json"
            try:
                if force_v or (not local_v.exists() and not tracked_v.exists() and not docs_v.exists()):
                    with _VERIF_LOCK:
                        orig_bytes = tracked_v.read_bytes() if (tracked_v.exists() and not _IS_CI_WEB) else None
                        import verify_tle_history as _vth
                        data = _vth.verify_all()
                        if not _IS_CI_WEB:
                            LOCAL_STATE_DIR.mkdir(parents=True, exist_ok=True)
                            local_v.write_text(json.dumps(data), encoding="utf-8")
                            if orig_bytes is not None:
                                tracked_v.write_bytes(orig_bytes)
                else:
                    best_p = next(p for p in (local_v, tracked_v, docs_v) if p.exists())
                    data = json.loads(best_p.read_text(encoding="utf-8"))
                self._send_json(data)
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)
            return
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/live_layers":
            self._send_json(fetch_live_national_layers())
        elif self.path.startswith("/api/tle_recommender"):
            trigger = "refresh=1" in self.path
            self._send_json(get_tle_recommender_state(trigger_refresh=trigger))
        elif self.path.startswith("/api/ai_ero"):
            trigger = "refresh=1" in self.path
            self._send_json(get_ai_ero_state(trigger_refresh=trigger))
        elif self.path == "/api/benchmarks":
            self._send_json(list_benchmark_files())
        elif self.path.startswith("/api/benchmarks/"):
            try:
                fname = self.path.split("/api/benchmarks/", 1)[1].split("?", 1)[0]
                self._send_json(enrich_replay_geojson_with_stage2(load_benchmark_geojson(fname)))
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=404)
        else:
            self._send_json({"error": "Not found"}, code=404)

    def do_POST(self):
        if self.path not in ("/api/evaluate", "/api/ml_predict"):
            self._send_json({"error": "Not found"}, code=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            poly = Polygon(req["coordinates"]) if "coordinates" in req else parse_latlon(req.get("latlon", ""))

            if self.path == "/api/ml_predict":
                ufvs_ctx = get_ufvs_calibration_context(poly)
                qpf_ov = req.get("qpf_inputs") or {}
                pre_cnt = int(qpf_ov.get("preexisting_ffw", 0))
                mpd_cnt = int(qpf_ov.get("prior_mpd_24h", 0))
                ml_res = score_stage2_prod_ml(
                    poly, ufvs_ctx, wn3=None,
                    active_ffw_count=pre_cnt, active_mpd_count=mpd_cnt,
                    qpf_override=qpf_ov,
                )
                self._send_json({"stage2_ml": ml_res, "stage1_ml": ml_res, "ufvs_calibration": ufvs_ctx})
                return

            force_wn3 = bool(req.get("force_wn3", False))
            with ThreadPoolExecutor(max_workers=7) as ex:
                f_ffg = ex.submit(check_rfc_ffg, poly)
                f_ero = ex.submit(check_wpc_day1_ero, poly)
                f_scar = ex.submit(check_nifc_burn_scars, poly)
                f_wn3 = ex.submit(check_weathernext3_qpf, poly, force_wn3)
                f_act = ex.submit(check_active_ffw_overlap, poly)
                f_mpd = ex.submit(check_active_mpd_overlap, poly)
                f_hyd = ex.submit(extract_live_stage2_context, poly)
                f_p3h = ex.submit(check_prior_3h_ffw_overlap, poly)

                wn3_res = f_wn3.result()
                act_res = f_act.result()
                mpd_res = f_mpd.result()
                hyd_ctx = f_hyd.result()
                p3h_cnt = max(int(act_res.get("active_ffw_count", 0)), int(f_p3h.result()))
                act_res["prior_3h_ffw_count"] = p3h_cnt
                ufvs_ctx = get_ufvs_calibration_context(poly)
                ml_res = score_stage2_prod_ml(
                    poly,
                    ufvs_ctx,
                    wn3=wn3_res,
                    active_ffw_count=act_res.get("active_ffw_count", 0),
                    active_mpd_count=mpd_res.get("active_mpd_count", 0),
                    qpf_override=req.get("qpf_inputs"),
                    hydro_ctx=hyd_ctx,
                    prior_3h_ffw_count=p3h_cnt,
                )

                result = {
                    "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "centroid_lat_lon": [round(poly.centroid.y, 3), round(poly.centroid.x, 3)],
                    "mpd_geojson": {"type": "Feature", "geometry": mapping(poly), "properties": {}},
                    "rfc_ffg": f_ffg.result(),
                    "wpc_day1_ero": f_ero.result(),
                    "burn_scars": f_scar.result(),
                    "weathernext3": wn3_res,
                    "active_ffw": act_res,
                    "active_mpd": mpd_res,
                    "ufvs_calibration": ufvs_ctx,
                    "stage2_ml": ml_res,
                    "stage1_ml": ml_res,
                }
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, code=400)

    def log_message(self, format, *args):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {format % args}")




# ---------------------------------------------------------------------------
# Days 1-5 Bias-Aware 82-Member AI ERO State & 3-Hour Background Scheduler
# ---------------------------------------------------------------------------
AI_ERO_PATH = Path(__file__).resolve().parent / "benchmark_results" / "ai_ero_latest.json"
AI_ERO_LOCAL_PATH = LOCAL_STATE_DIR / "ai_ero_latest.json"
_AI_ERO_LOCK = threading.Lock()
_AI_ERO_STATE: Dict[str, Any] = {
    "running": False,
    "last_error": None,
    "started_utc": None,
}


def _load_ai_ero_from_disk() -> Optional[Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    for fp in (AI_ERO_LOCAL_PATH, AI_ERO_PATH):
        if fp.exists():
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("days"):
                    cands.append(d)
            except Exception:
                pass
    if not cands:
        return None
    cands.sort(
        key=lambda d: (
            str(d.get("lead_cycle_utc") or ""),
            1 if d.get("wn3_active") else 0,
            str(d.get("generated_utc") or ""),
        ),
        reverse=True,
    )
    return cands[0]


def _run_ai_ero_worker(reason: str = "manual") -> None:
    try:
        import ai_ero_engine as _aee
        suite_lbl = "3-System (EC-AIFS + AIGEFS + WN3)" if _local_wn3_ready() else "82-member (EC-AIFS + AIGEFS)"
        print(f"[AI-ERO] Starting Days 1-5 {suite_lbl} scan ({reason})...", flush=True)
        _aee.run_ai_ero_scan(use_wn3=True)
        with _AI_ERO_LOCK:
            _AI_ERO_STATE["last_error"] = None
    except Exception as exc:
        with _AI_ERO_LOCK:
            _AI_ERO_STATE["last_error"] = f"{type(exc).__name__}: {exc}"
        print(f"[AI-ERO] Scan error: {exc}", flush=True)
    finally:
        with _AI_ERO_LOCK:
            _AI_ERO_STATE["running"] = False


def get_ai_ero_state(trigger_refresh: bool = False, reason: str = "api-refresh") -> Dict[str, Any]:
    with _AI_ERO_LOCK:
        if trigger_refresh and not _AI_ERO_STATE["running"]:
            _AI_ERO_STATE["running"] = True
            _AI_ERO_STATE["started_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            threading.Thread(
                target=_run_ai_ero_worker,
                args=(reason,),
                name="ai-ero-refresh",
                daemon=True,
            ).start()
        running = _AI_ERO_STATE["running"]
        last_err = _AI_ERO_STATE["last_error"]
        started = _AI_ERO_STATE["started_utc"]
    return {
        "running": running,
        "started_utc": started,
        "last_error": last_err,
        "payload": _load_ai_ero_from_disk(),
    }


def _start_ai_ero_scheduler() -> None:
    def _check_once(tag: str) -> None:
        try:
            cur = _load_ai_ero_from_disk()
            need = False
            why = tag
            if cur is None:
                need = True
            else:
                if _local_wn3_ready() and not cur.get("wn3_active"):
                    need = True
                    why = f"{tag}-wn3-upgrade"
                gen = cur.get("generated_utc")
                if gen:
                    dt = datetime.strptime(gen, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                    if (datetime.now(timezone.utc) - dt).total_seconds() >= 10800.0:
                        need = True
            if need:
                get_ai_ero_state(trigger_refresh=True, reason=why)
        except Exception:
            pass

    def _loop() -> None:
        time.sleep(8.0)
        _check_once("startup")
        while True:
            time.sleep(180.0)
            _check_once("3h-auto")

    threading.Thread(target=_loop, name="ai-ero-3h-scheduler", daemon=True).start()


def _start_tle_hourly_autopilot() -> None:
    def _loop() -> None:
        last_kick = 0.0
        while True:
            time.sleep(45.0)
            try:
                now_u = datetime.now(timezone.utc)
                if now_u.minute < 5:
                    continue
                target_bh = now_u.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00Z")
                st = get_tle_recommender_state(trigger_refresh=False)
                if st.get("running"):
                    continue
                p = st.get("payload") or {}
                cur_bh = p.get("base_hour_utc") or ""
                missing_wn3 = _local_wn3_ready() and not (p.get("feeds") or {}).get("wn3_active")
                if (cur_bh != target_bh or missing_wn3) and (time.time() - last_kick) >= 420.0:
                    last_kick = time.time()
                    print(f"[TLE-AUTOPILOT] Triggering {target_bh} 15-member scan (missing_wn3={missing_wn3})...")
                    get_tle_recommender_state(trigger_refresh=True)
            except Exception:
                pass
    threading.Thread(target=_loop, name="tle-hourly-autopilot", daemon=True).start()


if __name__ == "__main__":
    _start_tle_hourly_autopilot()
    _start_ai_ero_scheduler()
    url = f"http://{HOST}:{PORT}"
    start_tle_hourly_scheduler()
    suite_banner = "15-Member HRRR+RRFS+WN3 TLE & 3-System Days 1-5 AI-ERO" if _local_wn3_ready() else "12-Member TLE & Days 1-5 AI-ERO"
    print(f"WPC MetWatch Web Dashboard v3 ({suite_banner}) running at {url}")
    print("Press Ctrl+C in this PowerShell window to stop the server.")
    if _os_web.environ.get("METWATCH_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    server = ThreadingHTTPServer((HOST, PORT), MetWatchHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
