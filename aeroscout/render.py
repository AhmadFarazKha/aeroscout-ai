"""Chart / screenshot rendering with Pillow (real generated output images)."""
from __future__ import annotations
import os
from PIL import Image, ImageDraw, ImageFont

COLORS = {"weed_patch": (255, 193, 7), "irrigation_leak": (33, 150, 243),
          "missing_plant": (255, 112, 67), "pest_damage": (229, 57, 53)}
BG, INK, MUTED = (248, 250, 247), (27, 46, 32), (96, 115, 100)

def _font(size, bold=False):
    names = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
             else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for n in names:
        if os.path.exists(n):
            return ImageFont.truetype(n, size)
    return ImageFont.load_default()

def _ndvi_color(v):
    stops = [(0.0, (165, 15, 21)), (0.3, (244, 109, 67)), (0.45, (254, 224, 139)),
             (0.6, (166, 217, 106)), (0.85, (0, 104, 55))]
    v = max(0.0, min(0.85, v))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= v <= b:
            t = (v - a) / (b - a)
            return tuple(int(ca[i] + t * (cb[i] - ca[i])) for i in range(3))
    return stops[-1][1]

def ndvi_heatmap(field, clusters, path, cell=13):
    W, H = field.cols * cell + 40, field.rows * cell + 110
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    d.text((20, 14), "AeroScout AI — NDVI crop-health map (synthetic field)",
           font=_font(20, True), fill=INK)
    for r in range(field.rows):
        for c in range(field.cols):
            x, y = 20 + c * cell, 52 + r * cell
            d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=_ndvi_color(field.ndvi[r][c]))
    for z in clusters:
        x = 20 + z["centroid_col"] * cell; y = 52 + z["centroid_row"] * cell
        d.ellipse([x - 13, y - 13, x + 13, y + 13], outline=(255, 255, 255), width=3)
        d.text((x - 4, y - 8), str(z["id"]), font=_font(14, True), fill=(255, 255, 255))
    d.text((20, H - 42), "Red = critical stress   Yellow = watch   Green = healthy"
           f"   |   {len(clusters)} stress zones circled",
           font=_font(15), fill=MUTED)
    img.save(path); return path

def detection_overlay(tile, detections, path, scale=2):
    S = tile.size
    img = Image.new("RGB", (S * scale, S * scale + 96), BG)
    base = Image.new("RGB", (S, S))
    px = base.load()
    for y in range(S):
        for x in range(S):
            v = tile.raster[y][x]
            px[x, y] = (int(v * 0.55), min(255, int(v * 1.25)), int(v * 0.5))
    img.paste(base.resize((S * scale, S * scale), Image.NEAREST), (0, 52))
    d = ImageDraw.Draw(img)
    d.text((16, 14), "Aerial small-object detection (synthetic tile, real detector output)",
           font=_font(19, True), fill=INK)
    for b in detections:
        col = COLORS[b.cls]
        d.rectangle([b.x * scale, 52 + b.y * scale, b.x2 * scale, 52 + b.y2 * scale],
                    outline=col, width=3)
        d.text((b.x * scale, 52 + b.y * scale - 15), f"{b.cls} {b.score:.2f}",
               font=_font(12, True), fill=col)
    lx = 16
    for cls, col in COLORS.items():
        d.rectangle([lx, S * scale + 62, lx + 14, S * scale + 76], fill=col)
        d.text((lx + 19, S * scale + 60), cls, font=_font(14), fill=INK)
        lx += 19 + int(d.textlength(cls, font=_font(14))) + 26
    img.save(path); return path

def route_map(field, clusters_gps, route, path):
    W, H = 760, 700
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    d.text((20, 14), "Spray / inspection route — stress zones in visit order",
           font=_font(20, True), fill=INK)
    cell = 12
    for r in range(field.rows):
        for c in range(field.cols):
            x, y = 20 + c * cell, 56 + r * cell
            d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=_ndvi_color(field.ndvi[r][c]))
    pts = []
    by_label = {f"Zone {z['id']}": z for z in clusters_gps}
    for wp in route["waypoints"]:
        z = by_label.get(wp["label"])
        if z:
            pts.append((20 + z["centroid_col"] * cell, 56 + z["centroid_row"] * cell, wp["seq"]))
    d.line([(28, 64)] + [(x, y) for x, y, _ in pts], fill=(21, 101, 192), width=4)
    d.ellipse([20, 56, 36, 72], fill=(21, 101, 192))
    d.text((40, 56), "HOME", font=_font(14, True), fill=(21, 101, 192))
    for x, y, seq in pts:
        d.ellipse([x - 14, y - 14, x + 14, y + 14], fill=(21, 101, 192),
                  outline=(255, 255, 255), width=3)
        d.text((x - 5, y - 8), str(seq), font=_font(15, True), fill=(255, 255, 255))
    d.text((20, H - 44), f"Route {route['total_m']} m  |  flight {route['flight_min']} min"
           f"  |  spray {route['spray_litres']} L  |  2-opt saved {route['saved_pct']}%",
           font=_font(16), fill=MUTED)
    img.save(path); return path

def benchmark_chart(bench, metrics, path):
    W, H = 860, 520
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    d.text((24, 18), "Measured results — synthetic ground truth, this CPU",
           font=_font(21, True), fill=INK)
    rows = [("Detection precision", metrics["overall"]["precision"]),
            ("Detection recall", metrics["overall"]["recall"]),
            ("Detection F1", metrics["overall"]["f1"])]
    y = 84
    for label, v in rows:
        d.text((24, y), label, font=_font(17), fill=INK)
        d.rectangle([300, y, 300 + int(430 * v), y + 24], fill=(46, 125, 50))
        d.text((742, y), f"{v:.3f}", font=_font(17, True), fill=INK); y += 52
    lines = [f"Detection latency (median): {bench['detection_ms_median']} ms / {bench['tile_px']}px tile",
             f"Throughput: {bench['tiles_per_second']} tiles/sec (pure Python, CPU)",
             f"NDVI clustering (median): {bench['ndvi_cluster_ms_median']} ms / field",
             f"Benchmark runs: {bench['runs']}  |  IoU match threshold: {metrics['iou_threshold']}"]
    for line in lines:
        d.text((24, y + 12), line, font=_font(18), fill=MUTED); y += 44
    img.save(path); return path

def dashboard(field, clusters, tile, detections, route, bench, metrics, path):
    W, H = 1280, 800
    img = Image.new("RGB", (W, H), (18, 38, 26)); d = ImageDraw.Draw(img)
    d.text((36, 28), "AeroScout AI", font=_font(44, True), fill=(255, 255, 255))
    d.text((36, 84), "Civilian drone crop-health + aerial inspection  •  synthetic demo data",
           font=_font(20), fill=(178, 223, 178))
    cell = 10
    for r in range(field.rows):
        for c in range(field.cols):
            x, y = 36 + c * cell, 140 + r * cell
            d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=_ndvi_color(field.ndvi[r][c]))
    d.text((36, 640), f"{len(clusters)} stress zones  •  route {route['total_m']} m"
           f"  •  spray {route['spray_litres']} L", font=_font(19), fill=(255, 255, 255))
    S, scale = tile.size, 1
    base = Image.new("RGB", (S, S)); px = base.load()
    for yy in range(S):
        for xx in range(S):
            v = tile.raster[yy][xx]
            px[xx, yy] = (int(v * 0.55), min(255, int(v * 1.25)), int(v * 0.5))
    img.paste(base.resize((480,480), Image.NEAREST), (580, 140)); d = ImageDraw.Draw(img)
    for b in detections:
        d.rectangle([580 + b.x*1.25, 140 + b.y*1.25, 580 + b.x2*1.25, 140 + b.y2*1.25],
                    outline=COLORS[b.cls], width=2)
    o = metrics["overall"]
    d.text((580, 640), f"{len(detections)} detections  •  P {o['precision']:.3f}"
           f"  R {o['recall']:.3f}  F1 {o['f1']:.3f}", font=_font(19), fill=(255, 255, 255))
    d.text((580, 680), f"{bench['detection_ms_median']} ms/tile  •  "
           f"{bench['tiles_per_second']} tiles/sec  •  pure Python CPU",
           font=_font(19), fill=(178, 223, 178))
    d.text((36, 740), "Ahmad Faraz Khan  •  Islamabad  •  deterministic seeded synthetic data",
           font=_font(17), fill=(150, 190, 160))
    img.save(path); return path
