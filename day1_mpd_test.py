import json
import re
import sys
from datetime import datetime, timezone

import numpy as np
import obstore
import requests
from shapely.geometry import Point, Polygon, shape

HTTP_TIMEOUT = 20
HEADERS = {"User-Agent": "WPC-MetWatch-Pilot/0.1"}

RFC_FFG_URL = "https://mapservices.weather.noaa.gov/raster/rest/services/precip/rfc_gridded_ffg/MapServer/identify"
WPC_ERO_DAY1_URL = "https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer/0/query"
NIFC_URL = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Interagency_Perimeters/FeatureServer/0/query"


def parse_latlon(raw_text: str) -> Polygon:
    match = re.search(r"LAT\.\.\.LON\s+([\d\s]+)", raw_text, flags=re.IGNORECASE)
    tokens = (match.group(1) if match else raw_text).split()
    coords = []
    for tok in tokens:
        if len(tok) == 8 and tok.isdigit():
            lat = int(tok[:4]) / 100.0
            lon_raw = int(tok[4:]) / 100.0
            lon = -(100.0 + lon_raw) if (lat >= 50.5 or lon_raw < 62.0) else -lon_raw
            coords.append((lon, lat))
    if len(coords) < 3:
        raise ValueError("Provide at least 3 valid 8-digit LAT...LON tokens.")
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return Polygon(coords)


def interior_sample_points(poly: Polygon, grid_n: int = 2):
    pts = [(poly.centroid.x, poly.centroid.y)]
    minx, miny, maxx, maxy = poly.bounds
    for x in np.linspace(minx, maxx, grid_n + 2)[1:-1]:
        for y in np.linspace(miny, maxy, grid_n + 2)[1:-1]:
            if poly.contains(Point(x, y)):
                pts.append((float(x), float(y)))
    return pts


def check_rfc_ffg(poly: Polygon):
    pts = interior_sample_points(poly, grid_n=2)
    minx, miny, maxx, maxy = poly.bounds
    extent = f"{minx - 0.5},{miny - 0.5},{maxx + 0.5},{maxy + 0.5}"
    buckets = {"1hr": [], "3hr": [], "6hr": []}

    for lon, lat in pts:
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
        try:
            r = requests.get(RFC_FFG_URL, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
            r.raise_for_status()
            for item in r.json().get("results", []):
                lid = item.get("layerId")
                attrs = item.get("attributes", {})
                raw = attrs.get("Service Pixel Value") or attrs.get("Classify.Pixel Value")
                try:
                    val_in = float(raw) / 25.4  # NOAA rfc_gridded_ffg returns millimeters
                except (TypeError, ValueError):
                    continue
                if not (0.05 <= val_in <= 25.0):
                    continue
                if lid == 3:
                    buckets["1hr"].append(val_in)
                elif lid == 7:
                    buckets["3hr"].append(val_in)
                elif lid == 11:
                    buckets["6hr"].append(val_in)
        except Exception as exc:
            return {"status": f"ERROR: {type(exc).__name__}: {exc}"}

    out = {"sampled_points": len(pts)}
    for k, vals in buckets.items():
        out[f"ffg_{k}_min_in"] = round(float(np.min(vals)), 2) if vals else None
        out[f"ffg_{k}_mean_in"] = round(float(np.mean(vals)), 2) if vals else None
    return out


def check_wpc_day1_ero(poly: Polygon):
    minx, miny, maxx, maxy = poly.bounds
    params = {
        "where": "1=1",
        "geometry": f"{minx},{miny},{maxx},{maxy}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "outSR": "4326",
        "f": "geojson",
    }
    try:
        r = requests.get(WPC_ERO_DAY1_URL, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        cats = []
        for feat in r.json().get("features", []):
            geom = feat.get("geometry")
            if geom and poly.intersects(shape(geom)):
                props = feat.get("properties", {})
                cats.append(str(props.get("outlook") or props.get("CATEGORY") or props.get("label") or props))
        return {"active_day1_ero_overlap": sorted(set(cats)) or ["NONE"]}
    except Exception as exc:
        return {"status": f"ERROR: {type(exc).__name__}: {exc}"}


def check_nifc_burn_scars(poly: Polygon, min_acres: float = 500.0):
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
        r = requests.get(NIFC_URL, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        hits = []
        for feat in r.json().get("features", []):
            geom = feat.get("geometry")
            if geom and poly.intersects(shape(geom)):
                p = feat.get("properties", {})
                hits.append({
                    "name": p.get("poly_IncidentName", "Unknown"),
                    "acres": round(float(p.get("poly_GISAcres") or 0.0), 1),
                })
        hits.sort(key=lambda x: x["acres"], reverse=True)
        return {"burn_scar_count": len(hits), "top_scars": hits[:5]}
    except Exception as exc:
        return {"status": f"ERROR: {type(exc).__name__}: {exc}"}


def check_gcs_obstore_anon():
    try:
        store = obstore.store.GCSStore("high-resolution-rapid-refresh", skip_signature=True)
        res = store.list_with_delimiter(prefix="hrrr.")
        prefixes = sorted(res.get("common_prefixes", []))
        return {"status": "PASS", "latest_hrrr_folders": prefixes[-3:]}
    except Exception as exc:
        return {"status": f"ERROR: {type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    default_mpd = "LAT...LON 38807780 39607780 39607630 38807630"
    latlon_input = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else default_mpd
    poly = parse_latlon(latlon_input)

    report = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "centroid_lat_lon": [round(poly.centroid.y, 3), round(poly.centroid.x, 3)],
        "rfc_ffg": check_rfc_ffg(poly),
        "wpc_day1_ero": check_wpc_day1_ero(poly),
        "nifc_burn_scars": check_nifc_burn_scars(poly),
        "gcs_obstore_hrrr_check": check_gcs_obstore_anon(),
    }
    print(json.dumps(report, indent=2))
