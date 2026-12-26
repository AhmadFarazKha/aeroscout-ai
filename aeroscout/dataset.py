"""Seeded synthetic data: NDVI field grid + aerial tile raster with labelled
small objects. Deterministic for a given seed; no real farm, drone or imagery.
"""
from __future__ import annotations
import math, random
from dataclasses import dataclass, field

CLASSES = ("weed_patch", "irrigation_leak", "missing_plant", "pest_damage")
# Mean raster intensity each class is drawn with (detector classifies by band).
CLASS_INTENSITY = {"weed_patch": 62, "irrigation_leak": 205,
                   "missing_plant": 158, "pest_damage": 34}

@dataclass
class Box:
    cls: str; x: int; y: int; w: int; h: int; score: float = 1.0
    @property
    def x2(self): return self.x + self.w
    @property
    def y2(self): return self.y + self.h
    @property
    def cx(self): return self.x + self.w / 2
    @property
    def cy(self): return self.y + self.h / 2
    @property
    def area(self): return self.w * self.h
    def to_dict(self):
        return {"class": self.cls, "x": self.x, "y": self.y, "w": self.w,
                "h": self.h, "score": round(self.score, 3)}

@dataclass
class Field:
    rows: int; cols: int; cell_m: float
    ndvi: list          # rows x cols floats in [-1, 1]
    red: list; nir: list
    stress_truth: list  # rows x cols bool (planted stress blobs)
    blob_centers: list = field(default_factory=list)
    seed: int = 42
    @property
    def area_ha(self): return self.rows * self.cols * self.cell_m ** 2 / 10_000

def generate_field(seed=42, rows=48, cols=48, cell_m=5.0, n_blobs=7):
    """Healthy crop NDVI ~0.72 with a gentle gradient; seeded Gaussian stress
    blobs pull NDVI down. Red/NIR bands are derived so NDVI=(NIR-Red)/(NIR+Red)
    reconstructs the grid exactly."""
    rng = random.Random(seed)
    blobs = [(rng.uniform(4, rows - 5), rng.uniform(4, cols - 5),
              rng.uniform(2.2, 4.2), rng.uniform(0.35, 0.55)) for _ in range(n_blobs)]
    ndvi, red, nir, truth = [], [], [], []
    for r in range(rows):
        nrow, rrow, irow, trow = [], [], [], []
        for c in range(cols):
            v = 0.72 + 0.05 * math.sin(c / cols * math.pi) + rng.gauss(0, 0.025)
            stressed = False
            for br, bc, sigma, depth in blobs:
                d2 = (r - br) ** 2 + (c - bc) ** 2
                pull = depth * math.exp(-d2 / (2 * sigma ** 2))
                v -= pull
                if pull > 0.18:
                    stressed = True
            v = max(-0.1, min(0.95, v))
            # Solve bands for target NDVI with a fixed brightness sum.
            total = 0.62
            n = total * (1 + v) / 2; rd = total - n
            nrow.append(round(v, 4)); rrow.append(round(rd, 4))
            irow.append(round(n, 4)); trow.append(stressed)
        ndvi.append(nrow); red.append(rrow); nir.append(irow); truth.append(trow)
    return Field(rows, cols, cell_m, ndvi, red, nir, truth,
                 [(round(b[0], 1), round(b[1], 1)) for b in blobs], seed)

@dataclass
class Tile:
    size: int
    raster: list        # size x size ints 0..255 (synthetic aerial intensity)
    ground_truth: list  # list[Box]
    seed: int = 42

def generate_tile(seed=42, size=384, n_objects=26):
    """Synthetic aerial tile: vegetation texture (~105) with small labelled
    objects drawn as filled ellipses at class intensities. Objects are placed
    non-overlapping so connected-component detection is a fair test."""
    rng = random.Random(seed + 10_000)
    raster = [[max(0, min(255, int(105 + rng.gauss(0, 9)))) for _ in range(size)]
              for _ in range(size)]
    boxes, placed = [], []
    attempts = 0
    while len(boxes) < n_objects and attempts < 4000:
        attempts += 1
        cls = CLASSES[len(boxes) % len(CLASSES)] if attempts % 3 else rng.choice(CLASSES)
        w = rng.randint(9, 26); h = rng.randint(9, 26)
        x = rng.randint(4, size - w - 5); y = rng.randint(4, size - h - 5)
        if any(not (x > px + pw + 6 or px > x + w + 6 or
                    y > py + ph + 6 or py > y + h + 6) for px, py, pw, ph in placed):
            continue
        placed.append((x, y, w, h)); boxes.append(Box(cls, x, y, w, h))
        base = CLASS_INTENSITY[cls]
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                ex = (xx - (x + w / 2)) / (w / 2); ey = (yy - (y + h / 2)) / (h / 2)
                if ex * ex + ey * ey <= 1.0:
                    raster[yy][xx] = max(0, min(255, int(base + rng.gauss(0, 5))))
    return Tile(size, raster, boxes, seed)
