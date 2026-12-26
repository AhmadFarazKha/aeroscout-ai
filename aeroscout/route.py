"""Spray / inspection route planning: priority nearest-neighbour + 2-opt,
boustrophedon coverage sweeps, distance/time/battery estimates."""
from __future__ import annotations
import math
from .geotag import haversine_m

def _dist(a, b): return haversine_m((a["lat"], a["lon"]), (b["lat"], b["lon"]))

def nearest_neighbour(points, start):
    remaining, route, cur = list(points), [], start
    while remaining:
        nxt = min(remaining, key=lambda p: _dist(cur, p))
        route.append(nxt); remaining.remove(nxt); cur = nxt
    return route

def two_opt(route, start):
    """Improve an open route (start fixed, no return leg forced)."""
    def total(r):
        pts = [start] + r
        return sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    best, improved = list(route), True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if total(cand) < total(best) - 1e-9:
                    best, improved = cand, True
    return best

def plan_route(points, start, speed_mps=8.0, battery_min=22.0, spray_l_per_ha=12.0):
    """points: dicts with lat/lon (+ optional area_ha, label). Returns ordered
    waypoints with leg distances, totals, flight time and battery segments."""
    if not points:
        return {"waypoints": [], "total_m": 0, "flight_min": 0, "battery_segments": 0,
                "spray_litres": 0, "nn_total_m": 0, "saved_pct": 0}
    nn = nearest_neighbour(points, start)
    route = two_opt(nn, start)
    def total(r):
        pts = [start] + r
        return sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    nn_total, total_m = total(nn), total(route)
    waypoints, prev = [], start
    for i, p in enumerate(route, 1):
        leg = _dist(prev, p)
        waypoints.append({"seq": i, "label": p.get("label", f"WP{i}"),
                          "lat": p["lat"], "lon": p["lon"],
                          "leg_m": round(leg, 1),
                          "action": p.get("action", "inspect")})
        prev = p
    flight_min = total_m / speed_mps / 60
    return {"waypoints": waypoints, "total_m": round(total_m, 1),
            "nn_total_m": round(nn_total, 1),
            "saved_pct": round(100 * (nn_total - total_m) / nn_total, 1) if nn_total else 0,
            "flight_min": round(flight_min, 2),
            "battery_segments": max(1, math.ceil(flight_min / battery_min)),
            "spray_litres": round(sum(p.get("area_ha", 0) for p in points) * spray_l_per_ha, 2),
            "speed_mps": speed_mps}

def coverage_route(width_m, height_m, swath_m=18.0):
    """Boustrophedon (lawnmower) survey sweep over a rectangular field."""
    lanes = max(1, math.ceil(width_m / swath_m))
    pts = []
    for i in range(lanes):
        x = min(width_m, (i + 0.5) * swath_m)
        ys = (0, height_m) if i % 2 == 0 else (height_m, 0)
        pts += [(round(x, 1), ys[0]), (round(x, 1), ys[1])]
    dist = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))
    return {"lanes": lanes, "waypoints_xy": pts, "distance_m": round(dist, 1),
            "coverage_ha": round(width_m * height_m / 10_000, 2), "swath_m": swath_m}
