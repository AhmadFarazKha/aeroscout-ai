"""Evaluation vs synthetic ground truth + edge-latency benchmark."""
from __future__ import annotations
import statistics, time
from .analysis import detect_objects, iou, stress_clusters
from .dataset import CLASSES, generate_field, generate_tile

def detection_metrics(detections, ground_truth, iou_threshold=0.30):
    """Greedy IoU matching; overall + per-class precision/recall/F1."""
    matched_gt, tp = set(), 0
    per = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    for d in sorted(detections, key=lambda z: -z.score):
        best, best_iou = None, iou_threshold
        for i, g in enumerate(ground_truth):
            if i in matched_gt:
                continue
            v = iou(d, g)
            if v >= best_iou:
                best, best_iou = i, v
        if best is None:
            per[d.cls]["fp"] += 1
        else:
            matched_gt.add(best); tp += 1
            if ground_truth[best].cls == d.cls:
                per[d.cls]["tp"] += 1
            else:
                per[d.cls]["fp"] += 1; per[ground_truth[best].cls]["fn"] += 1
    for i, g in enumerate(ground_truth):
        if i not in matched_gt:
            per[g.cls]["fn"] += 1
    fp, fn = len(detections) - tp, len(ground_truth) - tp
    def prf(t, f, n):
        p = t / (t + f) if t + f else 0.0
        r = t / (t + n) if t + n else 0.0
        return {"precision": round(p, 3), "recall": round(r, 3),
                "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                "tp": t, "fp": f, "fn": n}
    return {"overall": prf(tp, fp, fn),
            "per_class": {c: prf(v["tp"], v["fp"], v["fn"]) for c, v in per.items()},
            "iou_threshold": iou_threshold,
            "detections": len(detections), "ground_truth": len(ground_truth)}

def stress_metrics(field, threshold=0.52):
    tp = fp = fn = tn = 0
    for r in range(field.rows):
        for c in range(field.cols):
            pred = field.ndvi[r][c] < threshold
            truth = field.stress_truth[r][c]
            tp += pred and truth; fp += pred and not truth
            fn += truth and not pred; tn += not pred and not truth
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "tp_cells": tp, "fp_cells": fp, "fn_cells": fn, "tn_cells": tn}

def benchmark(runs=12, seed=42):
    """Edge-latency: full per-tile detection + per-field NDVI clustering,
    timed on this CPU with time.perf_counter (median reported)."""
    tile, field = generate_tile(seed), generate_field(seed)
    det_ms, ndvi_ms = [], []
    for _ in range(runs):
        t0 = time.perf_counter(); detect_objects(tile)
        det_ms.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); stress_clusters(field)
        ndvi_ms.append((time.perf_counter() - t0) * 1000)
    med_det, med_ndvi = statistics.median(det_ms), statistics.median(ndvi_ms)
    return {"runs": runs, "tile_px": tile.size,
            "detection_ms_median": round(med_det, 1),
            "ndvi_cluster_ms_median": round(med_ndvi, 2),
            "tiles_per_second": round(1000 / med_det, 1) if med_det else 0,
            "note": "CPU, pure Python stdlib, synthetic tile; indicative edge latency"}
