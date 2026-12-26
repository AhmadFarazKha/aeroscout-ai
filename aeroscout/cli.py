"""CLI: demo / analyze / route / benchmark. All data synthetic + seeded."""
from __future__ import annotations
import argparse, json, os, sys
from .analysis import detect_objects, health_summary, stress_clusters
from .dataset import generate_field, generate_tile
from .evaluate import benchmark, detection_metrics, stress_metrics
from .geotag import ORIGIN, geotag_clusters, geotag_detections
from .route import coverage_route, plan_route

def run_pipeline(seed=42):
    field, tile = generate_field(seed), generate_tile(seed)
    clusters = stress_clusters(field)
    detections = detect_objects(tile)
    clusters_gps = geotag_clusters(clusters, field)
    points = [{"lat": z["lat"], "lon": z["lon"], "label": f"Zone {z['id']}",
               "area_ha": z["area_ha"], "action": "spray+inspect"} for z in clusters_gps]
    route = plan_route(points, {"lat": ORIGIN[0], "lon": ORIGIN[1]})
    return {"seed": seed, "data": "deterministic seeded synthetic — no real farm/drone/imagery",
            "health": health_summary(field),
            "stress_zones": clusters_gps,
            "stress_metrics": stress_metrics(field),
            "detections": geotag_detections(detections, tile.size),
            "detection_metrics": detection_metrics(detections, tile.ground_truth),
            "route": route,
            "coverage": coverage_route(field.cols * field.cell_m, field.rows * field.cell_m),
            "benchmark": benchmark(seed=seed),
            "_field": field, "_tile": tile, "_clusters": clusters,
            "_detections": detections}

def _public(result):
    return {k: v for k, v in result.items() if not k.startswith("_")}

def main(argv=None):
    p = argparse.ArgumentParser(prog="aeroscout", description=__doc__)
    p.add_argument("command", choices=["demo", "analyze", "route", "benchmark"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs")
    args = p.parse_args(argv)
    if args.command == "benchmark":
        print(json.dumps(benchmark(seed=args.seed), indent=2)); return 0
    result = run_pipeline(args.seed)
    if args.command == "analyze":
        print(json.dumps({k: result[k] for k in
                          ("health", "stress_zones", "stress_metrics",
                           "detection_metrics")}, indent=2)); return 0
    if args.command == "route":
        print(json.dumps({"route": result["route"], "coverage": result["coverage"]},
                         indent=2)); return 0
    os.makedirs(args.out, exist_ok=True)
    from . import render
    f, t = result["_field"], result["_tile"]
    render.ndvi_heatmap(f, result["_clusters"], f"{args.out}/ndvi_heatmap.png")
    render.detection_overlay(t, result["_detections"], f"{args.out}/detection_overlay.png")
    render.route_map(f, result["stress_zones"], result["route"], f"{args.out}/route_map.png")
    render.benchmark_chart(result["benchmark"], result["detection_metrics"],
                           f"{args.out}/benchmark_chart.png")
    render.dashboard(f, result["_clusters"], t, result["_detections"], result["route"],
                     result["benchmark"], result["detection_metrics"],
                     f"{args.out}/dashboard.png")
    with open(f"{args.out}/report.json", "w") as fh:
        json.dump(_public(result), fh, indent=2)
    m, b = result["detection_metrics"]["overall"], result["benchmark"]
    print(f"AeroScout AI demo (seed {args.seed}, synthetic data)")
    print(f"  field {result['health']['area_ha']} ha, mean NDVI {result['health']['mean_ndvi']}, "
          f"{len(result['stress_zones'])} stress zones")
    print(f"  detections {len(result['detections'])}  P={m['precision']} R={m['recall']} F1={m['f1']}")
    print(f"  route {result['route']['total_m']} m, {result['route']['flight_min']} min, "
          f"spray {result['route']['spray_litres']} L")
    print(f"  latency {b['detection_ms_median']} ms/tile ({b['tiles_per_second']} tiles/sec)")
    print(f"  wrote charts + report.json to {args.out}/")
    return 0

if __name__ == "__main__":
    sys.exit(main())
