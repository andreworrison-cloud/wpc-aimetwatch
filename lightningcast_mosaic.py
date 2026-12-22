"""
lightningcast_mosaic.py -- Standalone ABI Parallax-Aligned GOES-West / GOES-East
LightningCast v2 Mosaic & Marching Squares Iso-Contour Engine.
Depends only on stdlib + requests, numpy, scipy, shapely (fast CI-runner safe).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from shapely.geometry import shape

REALEARTH_SHAPES_URL = "https://realearth.ssec.wisc.edu/api/shapes"
_LC_SESS: Optional[requests.Session] = None


def _get_session() -> requests.Session:
    global _LC_SESS
    if _LC_SESS is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "WPC-MetWatch-Pilot/3.0 (weather.gov)"})
        _LC_SESS = s
    return _LC_SESS


def _round_geom_coords(obj: Any, ndigits: int = 3) -> Any:
    if isinstance(obj, (list, tuple)):
        return [_round_geom_coords(x, ndigits) for x in obj]
    if isinstance(obj, (int, float)):
        return round(float(obj), ndigits)
    return obj


def _lonlat_to_abi_xy(lon_deg: np.ndarray, lat_deg: np.ndarray, lon0_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse NOAA GOES-R ABI fixed-grid projection: geodetic (lon, lat) -> scan angles (x_rad, y_rad)."""
    r_eq = 6378137.0
    r_pol = 6356752.31414
    H_m = 42164160.0
    e2 = 0.00669438002290
    lat = np.deg2rad(lat_deg)
    dlon = np.deg2rad(lon_deg - lon0_deg)
    phi_c = np.arctan(((r_pol * r_pol) / (r_eq * r_eq)) * np.tan(lat))
    r_c = r_pol / np.sqrt(1.0 - e2 * (np.cos(phi_c) ** 2))
    sx = H_m - r_c * np.cos(phi_c) * np.cos(dlon)
    sy = -r_c * np.cos(phi_c) * np.sin(dlon)
    sz = r_c * np.sin(phi_c)
    rnorm = np.maximum(1.0, np.sqrt(sx * sx + sy * sy + sz * sz))
    vis = (H_m * (H_m - sx)) > (sy * sy + ((r_eq * r_eq) / (r_pol * r_pol)) * (sz * sz))
    sin_arg = np.clip(-sy / rnorm, -1.0, 1.0)
    sx_safe = np.where(np.abs(sx) < 1.0, 1.0, sx)
    x = np.where(vis, np.arcsin(sin_arg), -999.0)
    y = np.where(vis, np.arctan(sz / sx_safe), -999.0)
    return x, y


def _parallax_correct_coords(coords: Any, lon0_deg: float, h_km: float = 9.5) -> Any:
    """
    Projects apparent ABI cloud-top GeoJSON vertices back to true ground coordinates
    for a deep-convective cloud top height `h_km` viewed from geostationary sub-lon `lon0_deg`.
    """
    if not isinstance(coords, (list, tuple)) or not coords:
        return coords
    if isinstance(coords[0], (int, float)) and len(coords) >= 2:
        lon = float(coords[0])
        lat = float(coords[1])
        R_e = 6371.0
        R_s = 42164.16
        lat_r = math.radians(lat)
        dlon_r = math.radians(lon - lon0_deg)
        cos_lat = max(0.20, math.cos(lat_r))
        cos_c = cos_lat * math.cos(dlon_r)
        e_sat = -R_s * math.sin(dlon_r)
        n_sat = -R_s * math.sin(lat_r) * math.cos(dlon_r)
        u_sat = max(1500.0, R_s * cos_c - R_e)
        dx_east_km = -h_km * (e_sat / u_sat)
        dy_north_km = -h_km * (n_sat / u_sat)
        dlon_app = math.degrees(dx_east_km / (R_e * cos_lat))
        dlat_app = math.degrees(dy_north_km / R_e)
        return [lon - dlon_app, lat - dlat_app]
    return [_parallax_correct_coords(c, lon0_deg, h_km) for c in coords]


def _extract_iso_polygons_marching_squares(
    field: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    thr: float,
    min_area_deg2: float = 0.0028,
) -> List[Any]:
    """
    Sub-grid linear-interpolated Marching Squares iso-contour extractor with
    exact nested shell/hole ownership (preserves inner storm peaks inside donut holes).
    """
    from shapely.geometry import Polygon as _SPoly
    from shapely.ops import unary_union as _sunion

    if field.size == 0 or float(np.max(field)) < thr:
        return []

    dlat = float(lats[1] - lats[0]) if len(lats) > 1 else 0.05
    dlon = float(lons[1] - lons[0]) if len(lons) > 1 else 0.05
    F = np.pad(field.astype(np.float32), 1, mode="constant", constant_values=-1.0)
    lats_p = np.concatenate(([lats[0] - dlat], lats, [lats[-1] + dlat]))
    lons_p = np.concatenate(([lons[0] - dlon], lons, [lons[-1] + dlon]))
    H, W = F.shape

    B = F >= thr
    code = (
        B[:-1, :-1].astype(np.uint8)
        | (B[:-1, 1:].astype(np.uint8) << 1)
        | (B[1:, 1:].astype(np.uint8) << 2)
        | (B[1:, :-1].astype(np.uint8) << 3)
    )
    ys, xs = np.where((code > 0) & (code < 15))
    if len(ys) == 0:
        return []

    HV_OFFSET = H * W
    adj: Dict[int, int] = {}
    pts: Dict[int, Tuple[float, float]] = {}

    def _h_edge(y: int, x: int) -> int:
        eid = y * W + x
        if eid not in pts:
            v0 = float(F[y, x])
            v1 = float(F[y, x + 1])
            dv = v1 - v0
            t = 0.5 if abs(dv) < 1e-6 else max(0.0, min(1.0, (thr - v0) / dv))
            pts[eid] = (float(lons_p[x] + t * (lons_p[x + 1] - lons_p[x])), float(lats_p[y]))
        return eid

    def _v_edge(y: int, x: int) -> int:
        eid = HV_OFFSET + y * W + x
        if eid not in pts:
            v0 = float(F[y, x])
            v1 = float(F[y + 1, x])
            dv = v1 - v0
            t = 0.5 if abs(dv) < 1e-6 else max(0.0, min(1.0, (thr - v0) / dv))
            pts[eid] = (float(lons_p[x]), float(lats_p[y] + t * (lats_p[y + 1] - lats_p[y])))
        return eid

    codes_act = code[ys, xs]
    for idx in range(len(ys)):
        y = int(ys[idx])
        x = int(xs[idx])
        c = int(codes_act[idx])
        if c == 1:
            adj[_v_edge(y, x)] = _h_edge(y, x)
        elif c == 2:
            adj[_h_edge(y, x)] = _v_edge(y, x + 1)
        elif c == 3:
            adj[_v_edge(y, x)] = _v_edge(y, x + 1)
        elif c == 4:
            adj[_v_edge(y, x + 1)] = _h_edge(y + 1, x)
        elif c == 5:
            ctr = 0.25 * float(F[y, x] + F[y, x + 1] + F[y + 1, x + 1] + F[y + 1, x])
            if ctr >= thr:
                adj[_v_edge(y, x)] = _h_edge(y + 1, x)
                adj[_v_edge(y, x + 1)] = _h_edge(y, x)
            else:
                adj[_v_edge(y, x)] = _h_edge(y, x)
                adj[_v_edge(y, x + 1)] = _h_edge(y + 1, x)
        elif c == 6:
            adj[_h_edge(y, x)] = _h_edge(y + 1, x)
        elif c == 7:
            adj[_v_edge(y, x)] = _h_edge(y + 1, x)
        elif c == 8:
            adj[_h_edge(y + 1, x)] = _v_edge(y, x)
        elif c == 9:
            adj[_h_edge(y + 1, x)] = _h_edge(y, x)
        elif c == 10:
            ctr = 0.25 * float(F[y, x] + F[y, x + 1] + F[y + 1, x + 1] + F[y + 1, x])
            if ctr >= thr:
                adj[_h_edge(y, x)] = _v_edge(y, x)
                adj[_h_edge(y + 1, x)] = _v_edge(y, x + 1)
            else:
                adj[_h_edge(y, x)] = _v_edge(y, x + 1)
                adj[_h_edge(y + 1, x)] = _v_edge(y, x)
        elif c == 11:
            adj[_h_edge(y + 1, x)] = _v_edge(y, x + 1)
        elif c == 12:
            adj[_v_edge(y, x + 1)] = _v_edge(y, x)
        elif c == 13:
            adj[_v_edge(y, x + 1)] = _h_edge(y, x)
        elif c == 14:
            adj[_h_edge(y, x)] = _v_edge(y, x)

    visited = set()
    shells: List[Any] = []
    holes: List[Any] = []

    for start_id in list(adj.keys()):
        if start_id in visited:
            continue
        ring_coords: List[Tuple[float, float]] = []
        cur = start_id
        while cur not in visited and cur in adj:
            visited.add(cur)
            ring_coords.append(pts[cur])
            cur = adj[cur]
        if len(ring_coords) < 3:
            continue
        ring_coords.append(ring_coords[0])
        xs_r = np.array([p[0] for p in ring_coords], dtype=np.float64)
        ys_r = np.array([p[1] for p in ring_coords], dtype=np.float64)
        signed_area2 = float(np.sum(xs_r[:-1] * ys_r[1:] - xs_r[1:] * ys_r[:-1]))
        if abs(signed_area2) * 0.5 < min_area_deg2 * 0.30:
            continue
        poly = _SPoly(ring_coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        if signed_area2 < 0.0:
            shells.append(poly)
        else:
            holes.append(poly)

    if not shells:
        return []

    # Assign each hole strictly to the smallest enclosing shell (supports islands inside holes)
    holes_by_shell: Dict[int, List[Any]] = {i: [] for i in range(len(shells))}
    for h in holes:
        rp = h.representative_point()
        owners = [(s.area, i) for i, s in enumerate(shells) if s.area > h.area and s.contains(rp)]
        if owners:
            _, best_i = min(owners, key=lambda item: item[0])
            holes_by_shell[best_i].append(h)

    built_polys: List[Any] = []
    for i, s in enumerate(shells):
        hlist = holes_by_shell[i]
        p = s.difference(_sunion(hlist)) if hlist else s
        if not p.is_empty:
            built_polys.append(p)

    if not built_polys:
        return []
    geom = _sunion(built_polys)
    if geom.is_empty:
        return []
    geom = geom.simplify(0.007, preserve_topology=True)
    if not geom.is_valid:
        geom = geom.buffer(0)
    parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    return [g for g in parts if not g.is_empty and g.geom_type in ("Polygon", "MultiPolygon") and g.area >= min_area_deg2]


def _mosaic_lightningcast_raw_features(
    raw_by_prod: Dict[str, List[Dict[str, Any]]],
    ok_by_prod: Dict[str, bool],
    timestamps: Dict[str, str],
) -> Dict[str, Any]:
    """
    Core ABI-aware LightningCast v2 mosaic engine (separated for deterministic unit testing):
      1. Parallax-corrects GOES-East (-75.2W) and GOES-West (-137.2W) contours to true ground (~9.5 km cloud top).
      2. Computes exact GOES-West PACUS and GOES-East CONUS ABI scan-angle domain margins so GOES-West fades to 0
         inside its diagonal eastern PACUS boundary (eliminating the 45-deg Sonora/NM sector chop) while keeping
         Arizona 100% GOES-West and blending smoothly across the interior Rockies overlap.
      3. Extracts closed sub-grid Marching Squares iso-contours at 10/30/50/70/90%.
    """
    from scipy import ndimage as _ndi
    import shapely as _shp
    from shapely.geometry import mapping as _smapping

    has_east = bool(ok_by_prod.get("PLTG-abi-mrms-GOESEastRadC"))
    has_west = bool(ok_by_prod.get("PLTG-abi-mrms-GOESWestRadC"))
    both_live = has_east and has_west

    MID_VAL = {10: 20.0, 30: 40.0, 50: 60.0, 70: 80.0, 90: 100.0}
    TIERS = (10, 30, 50, 70, 90)

    east_polys: List[Tuple[int, Any]] = []
    west_polys: List[Tuple[int, Any]] = []
    edge_lines: List[Tuple[int, Any]] = []
    all_bounds: List[Tuple[float, float, float, float]] = []

    for prod, feats in raw_by_prod.items():
        is_east = "GOESEast" in prod
        lon0_sat = -75.2 if is_east else -137.2
        for ft in feats:
            try:
                prob = int(float((ft.get("properties") or {}).get("PROBABILITY", 0)))
                if prob < 10:
                    continue
                tier = max(t for t in TIERS if t <= prob)
                raw_geom = ft.get("geometry")
                if not raw_geom or "coordinates" not in raw_geom:
                    continue
                corr_geom = {
                    "type": raw_geom["type"],
                    "coordinates": _parallax_correct_coords(raw_geom["coordinates"], lon0_sat, h_km=9.5),
                }
                g = shape(corr_geom)
                if g.is_empty:
                    continue
                gt = g.geom_type
                if gt in ("Polygon", "MultiPolygon"):
                    if not g.is_valid:
                        g = g.buffer(0)
                    if g.is_empty:
                        continue
                    subs = list(g.geoms) if hasattr(g, "geoms") else [g]
                    for sg in subs:
                        if not sg.is_empty and sg.area >= 1e-4:
                            (east_polys if is_east else west_polys).append((tier, sg))
                            all_bounds.append(sg.bounds)
                elif gt in ("LineString", "MultiLineString"):
                    lsubs = list(g.geoms) if hasattr(g, "geoms") else [g]
                    for sl in lsubs:
                        if sl.is_empty or sl.geom_type != "LineString" or sl.length < 0.08:
                            continue
                        mp = sl.interpolate(0.5, normalized=True)
                        if both_live:
                            if is_east:
                                # Keep ONLY outer Atlantic/Canada/Gulf perimeter LineStrings where GOES-West has zero coverage
                                xw_m, yw_m = _lonlat_to_abi_xy(np.array([mp.x]), np.array([mp.y]), -137.2)
                                if (-0.070 <= float(xw_m[0]) <= 0.068) and (0.045 <= float(yw_m[0]) <= 0.128):
                                    continue
                                xe_m, _ = _lonlat_to_abi_xy(np.array([mp.x]), np.array([mp.y]), -75.2)
                                if float(xe_m[0]) < -0.092:
                                    continue
                            else:
                                # Keep ONLY outer Pacific/Alaska-rim LineStrings where GOES-East has zero coverage
                                xe_m, ye_m = _lonlat_to_abi_xy(np.array([mp.x]), np.array([mp.y]), -75.2)
                                if (-0.099 <= float(xe_m[0]) <= 0.039) and (0.044 <= float(ye_m[0]) <= 0.128):
                                    continue
                                xw_m, _ = _lonlat_to_abi_xy(np.array([mp.x]), np.array([mp.y]), -137.2)
                                if float(xw_m[0]) > 0.060:
                                    continue
                        edge_lines.append((tier, sl))
            except Exception:
                continue

    features: List[Dict[str, Any]] = []
    geoms_probs: List[Tuple[Any, int]] = []
    valid_ts = max(timestamps.values()) if timestamps else ""

    if all_bounds:
        STEP = 0.045
        min_lon = max(-144.0, min(b[0] for b in all_bounds) - 0.35)
        min_lat = max(13.0, min(b[1] for b in all_bounds) - 0.35)
        max_lon = min(-52.0, max(b[2] for b in all_bounds) + 0.35)
        max_lat = min(56.0, max(b[3] for b in all_bounds) + 0.35)

        lons = np.arange(min_lon, max_lon + STEP * 0.5, STEP, dtype=np.float64)
        lats = np.arange(min_lat, max_lat + STEP * 0.5, STEP, dtype=np.float64)
        ny, nx = len(lats), len(lons)

        def _rasterize(plist: List[Tuple[int, Any]]) -> np.ndarray:
            grd = np.zeros((ny, nx), dtype=np.float32)
            if not plist:
                return grd
            for tier, poly in sorted(plist, key=lambda item: item[0]):
                val = MID_VAL[tier]
                bx0, by0, bx1, by1 = poly.bounds
                ix0 = max(0, int(np.floor((bx0 - min_lon) / STEP)))
                ix1 = min(nx - 1, int(np.ceil((bx1 - min_lon) / STEP)))
                iy0 = max(0, int(np.floor((by0 - min_lat) / STEP)))
                iy1 = min(ny - 1, int(np.ceil((by1 - min_lat) / STEP)))
                if ix1 < ix0 or iy1 < iy0:
                    continue
                sub_x, sub_y = np.meshgrid(lons[ix0 : ix1 + 1], lats[iy0 : iy1 + 1])
                _shp.prepare(poly)
                msk = _shp.contains_xy(poly, sub_x, sub_y)
                view = grd[iy0 : iy1 + 1, ix0 : ix1 + 1]
                view[msk] = np.maximum(view[msk], val)
            sm = _ndi.gaussian_filter(grd, sigma=0.88)
            return np.maximum(sm, grd * 0.92).astype(np.float32)

        f_east = _rasterize(east_polys) if has_east else None
        f_west = _rasterize(west_polys) if has_west else None

        if both_live and f_east is not None and f_west is not None:
            glon, glat = np.meshgrid(lons, lats)
            # GOES-West PACUS (-137.2W): taper smoothly inside eastern (x=+0.0700) & southern (y=+0.04424) edges
            xw, yw = _lonlat_to_abi_xy(glon, glat, -137.2)
            in_w = (xw >= -0.0710) & (xw <= 0.0700) & (yw >= 0.04424) & (yw <= 0.1292)
            mw_handoff = np.minimum(0.07000 - xw, yw - 0.04424)
            tw = np.clip((mw_handoff - 0.0024) / 0.0076, 0.0, 1.0)
            v_w = np.where(in_w, tw * tw * (3.0 - 2.0 * tw), 0.0).astype(np.float32)

            # GOES-East CONUS (-75.2W): taper smoothly inside western (x=-0.10136) edge
            xe, ye = _lonlat_to_abi_xy(glon, glat, -75.2)
            in_e = (xe >= -0.10136) & (xe <= 0.0400) & (ye >= 0.0432) & (ye <= 0.1292)
            me_handoff = xe - (-0.10136)
            te = np.clip((me_handoff - 0.0024) / 0.0076, 0.0, 1.0)
            v_e = np.where(in_e, te * te * (3.0 - 2.0 * te), 0.0).astype(np.float32)

            # Viewing-zenith longitudinal preference centered at -106.2W (-108.7W .. -103.7W)
            t_lon = np.clip((glon - (-108.7)) / 5.0, 0.0, 1.0)
            p_e = (0.5 * (1.0 - np.cos(np.pi * t_lon))).astype(np.float32)
            p_w = 1.0 - p_e

            # Partition-of-unity domain-aware weights:
            # - 100% GOES-West inside AZ (v_w=1, p_w=1 -> w_w=1, w_e=0)
            # - Smooth handoff to 100% GOES-East BEFORE GOES-West's 45-deg PACUS cutoff in Sonora/NM
            a_w = v_w * (p_w + (1.0 - v_e) * p_e)
            a_e = v_e * (p_e + (1.0 - v_w) * p_w)
            w_sum = a_w + a_e
            outside_both = w_sum < 1e-5
            w_sum_safe = np.where(outside_both, 1.0, w_sum)
            w_w = np.where(outside_both, 0.5, a_w / w_sum_safe).astype(np.float32)
            w_e = np.where(outside_both, 0.5, a_e / w_sum_safe).astype(np.float32)

            blended = (w_w * f_west + w_e * f_east).astype(np.float32)
            blended = _ndi.gaussian_filter(blended, sigma=0.40)
        elif f_east is not None:
            blended = f_east
        else:
            blended = f_west if f_west is not None else np.zeros((ny, nx), dtype=np.float32)

        for tier in TIERS:
            polys = _extract_iso_polygons_marching_squares(blended, lats, lons, float(tier), min_area_deg2=0.0028)
            for g in polys:
                gm = _smapping(g)
                gm["coordinates"] = _round_geom_coords(gm["coordinates"], 3)
                geoms_probs.append((g, tier))
                features.append({
                    "type": "Feature",
                    "properties": {"PROBABILITY": tier, "VALID_UTC": valid_ts},
                    "geometry": gm,
                })

    for tier, sl in sorted(edge_lines, key=lambda x: x[0]):
        try:
            gs = sl.simplify(0.012, preserve_topology=True)
            if gs.is_empty or gs.length < 0.08:
                continue
            gm = _smapping(gs)
            gm["coordinates"] = _round_geom_coords(gm["coordinates"], 3)
            geoms_probs.append((gs, tier))
            features.append({
                "type": "Feature",
                "properties": {"PROBABILITY": tier, "VALID_UTC": valid_ts},
                "geometry": gm,
            })
        except Exception:
            continue

    return {
        "ok": bool(has_east or has_west),
        "valid_utc": valid_ts,
        "timestamps": timestamps,
        "seam_lon": "ABI-PACUS/CONUS-parallax-blend" if both_live else None,
        "feature_count": len(features),
        "geoms_probs": geoms_probs,
        "geojson": {"type": "FeatureCollection", "features": features},
    }


def fetch_lightningcast_v2(target_utc: Optional[datetime] = None) -> Dict[str, Any]:
    """Fetches GOES-East and GOES-West LightningCast v2 from CIMSS RealEarth and builds a seamless parallax-corrected mosaic."""
    sess = _get_session()
    prods = ("PLTG-abi-mrms-GOESEastRadC", "PLTG-abi-mrms-GOESWestRadC")
    raw_by_prod: Dict[str, List[Dict[str, Any]]] = {}
    ok_by_prod: Dict[str, bool] = {}
    timestamps: Dict[str, str] = {}

    def _pull(prod: str):
        params: Dict[str, str] = {"products": prod}
        if target_utc is not None:
            params["time"] = target_utc.strftime("%Y-%m-%d %H:%M:%S")
        r = sess.get(REALEARTH_SHAPES_URL, params=params, timeout=15)
        if r.status_code != 200:
            return prod, False, []
        gj = r.json()
        return prod, True, gj.get("features") or []

    with ThreadPoolExecutor(max_workers=2) as ex:
        for prod, ok_http, feats in ex.map(_pull, prods):
            ok_by_prod[prod] = ok_http
            raw_by_prod[prod] = feats
            if feats:
                p0 = feats[0].get("properties") or {}
                timestamps[prod] = f"{p0.get('RE_PRODUCT_DATE', '')} {p0.get('RE_PRODUCT_TIME', '')}".strip()

    return _mosaic_lightningcast_raw_features(raw_by_prod, ok_by_prod, timestamps)
