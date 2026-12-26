"""GPS geotagging: image/grid coordinates -> latitude/longitude given a
synthetic field origin, ground-sample distance and drone heading."""
from __future__ import annotations
import math

EARTH_R_M = 6_371_000.0
# Synthetic demo origin near Islamabad (not a real farm).
ORIGIN = (33.6500, 73.0500)

def offset_to_latlon(lat, lon, east_m, north_m):
    dlat = math.degrees(north_m / EARTH_R_M)
    dlon = math.degrees(east_m / (EARTH_R_M * math.cos(math.radians(lat))))
    return round(lat + dlat, 7), round(lon + dlon, 7)

def cell_to_gps(row, col, field, origin=ORIGIN):
    """Grid cell centre -> GPS. Row 0 is the north edge."""
    east = (col + 0.5) * field.cell_m
    north = (field.rows - row - 0.5) * field.cell_m
    return offset_to_latlon(origin[0], origin[1], east, north)

def pixel_to_gps(px, py, tile_size, gsd_m, origin=ORIGIN, heading_deg=0.0):
    """Aerial-tile pixel -> GPS with heading rotation (0 = north-up)."""
    east = (px - tile_size / 2) * gsd_m
    north = (tile_size / 2 - py) * gsd_m
    h = math.radians(heading_deg)
    re = east * math.cos(h) + north * math.sin(h)
    rn = -east * math.sin(h) + north * math.cos(h)
    return offset_to_latlon(origin[0], origin[1], re, rn)

def haversine_m(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_R_M * math.asin(math.sqrt(h))

def geotag_detections(boxes, tile_size, gsd_m=0.08, origin=ORIGIN, heading_deg=0.0):
    out = []
    for b in boxes:
        lat, lon = pixel_to_gps(b.cx, b.cy, tile_size, gsd_m, origin, heading_deg)
        out.append({**b.to_dict(), "lat": lat, "lon": lon,
                    "gsd_m": gsd_m, "heading_deg": heading_deg})
    return out

def geotag_clusters(clusters, field, origin=ORIGIN):
    out = []
    for z in clusters:
        lat, lon = cell_to_gps(z["centroid_row"], z["centroid_col"], field, origin)
        out.append({k: v for k, v in z.items() if k != "cell_list"} | {"lat": lat, "lon": lon})
    return out
