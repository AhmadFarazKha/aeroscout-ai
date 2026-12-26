# AeroScout AI — civilian drone crop-health + aerial small-object inspection

AeroScout AI turns one civilian drone survey into three decisions a farmer
can act on the same day: **where the crop is stressed** (NDVI health map with
clustered stress zones), **what exactly is wrong on the ground** (aerial
small-object detection — weed patches, irrigation leaks, missing plants, pest
damage — each GPS-geotagged), and **the shortest spray/inspection route** to
fix it (nearest-neighbour + 2-opt waypoints with distance, flight time,
battery segments and spray volume). The whole pipeline is pure Python
standard library (Pillow only draws the charts) and runs on CPU at
**25.1 ms per 384×384 tile (39.8 tiles/sec)** — fast enough for edge
hardware on the drone or a laptop in the field.

> **Honest data statement.** All data is **deterministic, seeded and
> synthetic**: a 48×48 NDVI field grid (5 m cells, 5.76 ha) with planted
> Gaussian stress blobs, and a synthetic 384×384 aerial tile with 26 labelled
> small objects (9–26 px). No real farm, drone, camera or imagery is used;
> the GPS origin near Islamabad is a demo coordinate. The detector and the
> synthetic renderer share an intensity-band family, so the detection numbers
> prove the pipeline logic (anomaly mask → connected components → NMS →
> geotag → route) — they do **not** prove accuracy on real aerial photos.
> Civilian agriculture/inspection use only.

![AeroScout AI dashboard](outputs/dashboard.png)

## Problem

A farmer walking a 5-hectare field sees stress late and treats everything
uniformly: full-field spraying wastes chemical, water and money, while the
one leaking irrigation line or pest pocket keeps spreading. Commercial
drone-analytics platforms solve this but are priced for large estates and
need cloud uploads. AeroScout AI is the missing middle: an offline,
CPU-only pipeline that maps crop health, pinpoints small problems with GPS
coordinates, and plans a targeted route — so treatment goes only where the
data says it is needed.

## Features

- **NDVI crop-health mapping** — NDVI from red/NIR bands, four health classes
  (healthy / watch / stressed / critical), per-class area percentages.
- **Stress-zone clustering** — BFS connected components over sub-threshold
  cells (calibrated threshold 0.52, chosen by a precision/recall sweep),
  each zone with area (ha), centroid, mean/min NDVI and severity.
- **Aerial small-object detection** — anomaly mask against the vegetation
  texture band, connected-component boxes, class from intensity band,
  confidence from contrast, IoU non-maximum suppression. Four classes:
  `weed_patch`, `irrigation_leak`, `missing_plant`, `pest_damage`.
- **GPS geotagging** — grid cells and tile pixels to latitude/longitude with
  ground-sample distance and drone-heading rotation; haversine distances.
- **Route planning** — priority nearest-neighbour + 2-opt spray/inspection
  route (leg distances, flight time, battery segments, spray litres) plus a
  boustrophedon coverage sweep for full-field surveys.
- **Edge latency benchmark** — median per-tile detection and per-field
  clustering time over repeated runs.
- **Real generated visuals** — NDVI heatmap, detection overlay, route map,
  benchmark chart and dashboard, all rendered from actual pipeline output.

## Architecture

```mermaid
flowchart LR
    A[Seeded synthetic field<br/>48x48 NDVI grid] --> B[NDVI health<br/>classification]
    B --> C[Stress-zone clustering<br/>connected components]
    D[Seeded synthetic aerial tile<br/>384x384, 26 labelled objects] --> E[Small-object detector<br/>anomaly mask + NMS]
    C --> F[GPS geotagging<br/>GSD + heading]
    E --> F
    F --> G[Route planner<br/>nearest-neighbour + 2-opt]
    G --> H[Waypoints, spray volume,<br/>flight time, battery]
    C --> I[Evaluation vs<br/>ground truth]
    E --> I
    I --> J[Measured report + charts]
```

## Screenshots (real generated output)

| NDVI health map | Detection overlay |
|---|---|
| ![NDVI heatmap](outputs/ndvi_heatmap.png) | ![Detection overlay](outputs/detection_overlay.png) |

| Route map | Benchmark |
|---|---|
| ![Route map](outputs/route_map.png) | ![Benchmark chart](outputs/benchmark_chart.png) |

Demo video (real output frames): `outputs/aeroscout-ai_demo.mp4` (~31 s).

## Measured results (seed 42, this CPU, synthetic ground truth)

| Metric | Measured |
|---|---|
| Field | 48×48 cells × 5 m = **5.76 ha**, mean NDVI **0.6765** |
| Health split | healthy 81.8% · watch 11.8% · stressed 5.0% · critical 1.4% |
| Stress zones found | **5** (0.035–0.200 ha each; 3 critical, 2 stressed) |
| Stress-cell precision / recall / F1 | **0.921 / 0.740 / 0.820** (TP 233, FP 20, FN 82 of 2,304 cells) |
| Aerial objects | **26 detected / 26 labelled** (9 weed, 7 leak, 3 missing-plant, 7 pest) |
| Detection precision / recall / F1 (IoU ≥ 0.30) | **1.000 / 1.000 / 1.000** on the synthetic tile — see honest data statement |
| Spray/inspection route | **467.8 m**, **0.97 min** at 8 m/s, 1 battery segment, **7.52 L** spray at 12 L/ha |
| Coverage sweep | 14 lanes, 3,591.0 m for full 5.76 ha at 18 m swath |
| Detection latency (median, 12 runs) | **25.1 ms/tile → 39.8 tiles/sec**, pure Python CPU |
| NDVI clustering latency (median) | **0.58 ms/field** |
| Tests | **41 passing** (`python -m unittest discover tests`) |

The stress threshold was calibrated by sweep, not guessed: F1 rises from
0.635 at threshold 0.45 to 0.820 at 0.52 and 0.882 at 0.55; 0.52 was kept as
the precision-leaning operating point (fewer false spray zones).

## Setup

Linux / macOS:

```bash
git clone https://github.com/AhmadFarazKha/aeroscout-ai.git
cd aeroscout-ai
python3 -m pip install -r requirements.txt   # Pillow only, for charts
python3 -m aeroscout demo --seed 42
python3 -m unittest discover tests
```

Windows PowerShell:

```powershell
git clone https://github.com/AhmadFarazKha/aeroscout-ai.git
cd aeroscout-ai
py -m pip install -r requirements.txt
py -m aeroscout demo --seed 42
py -m unittest discover tests
```

The core pipeline needs no installs at all — only chart rendering uses
Pillow. Python 3.10+.

## Usage

```bash
python3 -m aeroscout demo --seed 42       # full pipeline: charts + outputs/report.json
python3 -m aeroscout analyze --seed 42    # health, stress zones, metrics (JSON)
python3 -m aeroscout route --seed 42      # spray route + coverage sweep (JSON)
python3 -m aeroscout benchmark --seed 42  # edge-latency benchmark (JSON)
```

Example inputs/outputs live in `examples/` (`field_survey.json`,
`aerial_inspection.json`, `edge_benchmark.json`, `sample_output.json`).

## Project structure

```
aeroscout/
  dataset.py    seeded synthetic NDVI field + aerial tile with labelled boxes
  analysis.py   NDVI health, stress clustering, small-object detector, NMS
  geotag.py     pixel/cell -> GPS (GSD, heading), haversine
  route.py      nearest-neighbour + 2-opt route, coverage sweep
  evaluate.py   precision/recall/F1 vs ground truth, latency benchmark
  render.py     Pillow charts: heatmap, overlay, route map, dashboard
  cli.py        demo / analyze / route / benchmark
tests/          41 unit tests
examples/       scenario JSON + sample output
outputs/        generated charts, report.json, demo video
```

## Credits & licenses

Built by **Ahmad Faraz Khan** (Islamabad). NDVI follows the standard
(NIR − Red)/(NIR + Red) definition used across remote sensing. No external
datasets, models or imagery are used — every input is generated in
`aeroscout/dataset.py`. Pillow is used under its HPND license for rendering
only. This project is MIT-licensed (see `LICENSE`).

## Limitations

- Synthetic data only: real multispectral imagery, real camera optics, wind,
  shadows and crop variety will all degrade the classical detector; a learned
  model (e.g. a small YOLO) trained on labelled real tiles is the production
  path, with this pipeline as the geotag/route/evaluation shell around it.
- Single-tile, single-field demo scale; no orthomosaic stitching, no terrain
  following, no airspace/regulatory logic. Always fly under local civilian
  drone rules.
- Spray rate (12 L/ha), speed (8 m/s) and battery (22 min) are stated
  assumptions, configurable in `aeroscout/route.py`.

## Roadmap

- Real-tile adapter: load GeoTIFF/PNG tiles + EXIF GPS, keep the same
  geotag/route/evaluation shell.
- Learned small-object detector behind the same `detect_objects` interface,
  benchmarked against this classical baseline.
- Multi-field mission queue with battery-swap scheduling and per-zone
  treatment history.
- Urdu/English farmer report export (PDF) from `report.json`.

## Author

**Ahmad Faraz Khan** — Senior Full-Stack AI Engineer, Islamabad, Pakistan.
Open to AI / Computer Vision / ML roles, remote worldwide and
Islamabad/Rawalpindi/Pakistan.
