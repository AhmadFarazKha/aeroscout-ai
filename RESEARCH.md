# AeroScout AI — research notes & honest scorecard

## Why this project (demand check)

Civilian drone agriculture and aerial inspection are recurring hiring themes
across agri-tech, GIS/remote-sensing and edge-AI roles: NDVI crop-health
mapping, small-object detection from altitude, GPS geotagging, and
mission/route planning. Most portfolio demos stop at "ran a detector on a
photo". AeroScout AI deliberately covers the full decision chain a real
product needs — health map → clustered treatment zones → geotagged
detections → optimised route with spray/time/battery numbers → measured
latency — because that end-to-end chain is the scarce, hireable skill.

## Design choices

- **Classical detector, honestly labelled.** A threshold + connected
  components + NMS detector on a seeded synthetic tile proves the pipeline
  logic and gives a latency floor (25.1 ms/tile, 39.8 tiles/sec, pure Python
  CPU). It is a baseline shell: a learned detector can drop in behind the
  same interface. Detection P/R/F1 = 1.000 on synthetic data is reported
  with the caveat everywhere, never as real-world accuracy.
- **Calibrated NDVI threshold.** Sweeping the stress threshold
  (0.45 → 0.55) moved stress-cell F1 from 0.635 to 0.882; 0.52
  (P 0.921 / R 0.740 / F1 0.820) is the precision-leaning operating point —
  false spray zones cost chemical, so precision is favoured deliberately.
- **Route = nearest-neighbour + 2-opt**, with boustrophedon coverage for
  full surveys (14 lanes, 3,591.0 m, 5.76 ha). 2-opt saved 0.0% on this
  5-zone instance (NN was already optimal) — reported as measured.
- **Pure stdlib core** so the edge-latency claim is meaningful and anyone can
  run it with zero installs; Pillow only renders charts.

## Scorecard (honest, /100)

| Dimension | Score | Evidence |
|---|---|---|
| Problem relevance / hiring keywords | 16/20 | Drone agri + aerial inspection + edge AI chain |
| Technical depth | 17/20 | NDVI, clustering, detection+NMS, geotag math, 2-opt routing, benchmark |
| Measured evidence | 15/20 | Real run numbers, threshold sweep, 41 tests; synthetic-only data caps this |
| Completeness / polish | 16/20 | CLI, charts, dashboard, demo video, examples, README |
| Originality | 12/20 | Full decision chain is uncommon; individual algorithms are classical |
| **Total** | **76/100** | Above the 70 ship gate; not flagship-claimed |

## Weaknesses / next proof steps

Synthetic renderer and detector share an intensity-band family; real
multispectral tiles, shadows and crop texture are untested. Next proof step
is a real-tile adapter plus a learned detector benchmarked against this
baseline on the same evaluation harness.
