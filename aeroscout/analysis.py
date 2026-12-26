"""NDVI health classification, stress-zone clustering (connected components),
and aerial small-object detection (threshold + components + NMS)."""
from __future__ import annotations
from collections import deque
from .dataset import Box, CLASS_INTENSITY

def ndvi_from_bands(red, nir):
    denom = nir + red
    return 0.0 if denom == 0 else (nir - red) / denom

def health_class(v):
    if v >= 0.60: return "healthy"
    if v >= 0.45: return "watch"
    if v >= 0.30: return "stressed"
    return "critical"

def health_summary(field):
    counts = {"healthy": 0, "watch": 0, "stressed": 0, "critical": 0}
    total = 0.0
    for row in field.ndvi:
        for v in row:
            counts[health_class(v)] += 1; total += v
    n = field.rows * field.cols
    return {"mean_ndvi": round(total / n, 4), "cells": n,
            "area_ha": round(field.area_ha, 2),
            **{k: {"cells": c, "pct": round(100 * c / n, 1)} for k, c in counts.items()}}

def stress_clusters(field, threshold=0.52, min_cells=4):
    """BFS connected components over cells below threshold (4-connectivity)."""
    seen = [[False] * field.cols for _ in range(field.rows)]
    clusters = []
    for r in range(field.rows):
        for c in range(field.cols):
            if seen[r][c] or field.ndvi[r][c] >= threshold:
                continue
            q, cells = deque([(r, c)]), []
            seen[r][c] = True
            while q:
                cr, cc = q.popleft(); cells.append((cr, cc))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if (0 <= nr < field.rows and 0 <= nc < field.cols
                            and not seen[nr][nc] and field.ndvi[nr][nc] < threshold):
                        seen[nr][nc] = True; q.append((nr, nc))
            if len(cells) < min_cells:
                continue
            vals = [field.ndvi[r][c] for r, c in cells]
            clusters.append({
                "id": len(clusters) + 1, "cells": len(cells),
                "area_ha": round(len(cells) * field.cell_m ** 2 / 10_000, 3),
                "centroid_row": round(sum(r for r, _ in cells) / len(cells), 1),
                "centroid_col": round(sum(c for _, c in cells) / len(cells), 1),
                "mean_ndvi": round(sum(vals) / len(vals), 3),
                "min_ndvi": round(min(vals), 3),
                "severity": "critical" if min(vals) < 0.30 else "stressed",
                "cell_list": cells})
    clusters.sort(key=lambda z: z["mean_ndvi"])
    for i, z in enumerate(clusters, 1):
        z["id"] = i
    return clusters

def _classify(mean_intensity):
    return min(CLASS_INTENSITY, key=lambda k: abs(CLASS_INTENSITY[k] - mean_intensity))

def iou(a: Box, b: Box):
    ix = max(0, min(a.x2, b.x2) - max(a.x, b.x))
    iy = max(0, min(a.y2, b.y2) - max(a.y, b.y))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union else 0.0

def nms(boxes, iou_threshold=0.4):
    kept = []
    for b in sorted(boxes, key=lambda z: -z.score):
        if all(iou(b, k) < iou_threshold for k in kept):
            kept.append(b)
    return kept

def detect_objects(tile, low=82, high=132, min_area=28, max_area=900):
    """Anomaly mask = pixels far from vegetation texture band [low, high];
    connected components become boxes; class from mean intensity band;
    confidence from contrast distance. Pure stdlib, edge-friendly."""
    size, raster = tile.size, tile.raster
    seen = [bytearray(size) for _ in range(size)]
    boxes = []
    for y in range(size):
        row = raster[y]
        for x in range(size):
            if seen[y][x] or low <= row[x] <= high:
                continue
            q, pts = deque([(x, y)]), []
            seen[y][x] = 1
            while q:
                cx, cy = q.popleft(); pts.append((cx, cy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if (0 <= nx < size and 0 <= ny < size and not seen[ny][nx]
                            and not (low <= raster[ny][nx] <= high)):
                        seen[ny][nx] = 1; q.append((nx, ny))
            if not (min_area <= len(pts) <= max_area):
                continue
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            mean_i = sum(raster[py][px] for px, py in pts) / len(pts)
            contrast = min(abs(mean_i - low), abs(mean_i - high)) if low <= mean_i <= high \
                else min(abs(mean_i - low), abs(mean_i - high))
            score = max(0.5, min(0.99, 0.55 + contrast / 160))
            boxes.append(Box(_classify(mean_i), min(xs), min(ys),
                             max(xs) - min(xs) + 1, max(ys) - min(ys) + 1,
                             round(score, 3)))
    return nms(boxes)
