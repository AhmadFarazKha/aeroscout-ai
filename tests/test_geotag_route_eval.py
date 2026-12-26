import unittest
from aeroscout.analysis import detect_objects, stress_clusters
from aeroscout.dataset import generate_field, generate_tile
from aeroscout.evaluate import benchmark, detection_metrics, stress_metrics
from aeroscout.geotag import (cell_to_gps, geotag_clusters, geotag_detections,
                              haversine_m, offset_to_latlon, pixel_to_gps)
from aeroscout.route import coverage_route, nearest_neighbour, plan_route, two_opt

class TestGeotag(unittest.TestCase):
    def setUp(self):
        self.field = generate_field(42); self.tile = generate_tile(42)
    def test_offset_north_increases_lat(self):
        lat, _ = offset_to_latlon(33.65, 73.05, 0, 1000)
        self.assertGreater(lat, 33.65)
    def test_offset_east_increases_lon(self):
        _, lon = offset_to_latlon(33.65, 73.05, 1000, 0)
        self.assertGreater(lon, 73.05)
    def test_haversine_known(self):
        # 1 degree of latitude ~= 111.19 km
        self.assertAlmostEqual(haversine_m((33.0, 73.0), (34.0, 73.0)), 111195, delta=60)
    def test_haversine_zero(self):
        self.assertEqual(haversine_m((33.65, 73.05), (33.65, 73.05)), 0.0)
    def test_cell_gps_inside_field_bounds(self):
        lat, lon = cell_to_gps(24, 24, self.field)
        self.assertTrue(33.65 <= lat <= 33.653)
        self.assertTrue(73.05 <= lon <= 73.053)
    def test_pixel_center_is_origin(self):
        self.assertEqual(pixel_to_gps(192, 192, 384, 0.08), (33.65, 73.05))
    def test_heading_rotates(self):
        a = pixel_to_gps(300, 192, 384, 0.08, heading_deg=0)
        b = pixel_to_gps(300, 192, 384, 0.08, heading_deg=90)
        self.assertNotEqual(a, b)
    def test_geotag_detections_fields(self):
        out = geotag_detections(detect_objects(self.tile), self.tile.size)
        self.assertTrue(out and all("lat" in d and "lon" in d for d in out))
    def test_geotag_clusters_no_cell_list(self):
        out = geotag_clusters(stress_clusters(self.field), self.field)
        self.assertTrue(all("cell_list" not in z for z in out))

class TestRoute(unittest.TestCase):
    def setUp(self):
        self.start = {"lat": 33.65, "lon": 73.05}
        self.pts = [{"lat": 33.651 + i * 0.0004, "lon": 73.051 + (i % 3) * 0.0005,
                     "label": f"Z{i}", "area_ha": 0.1} for i in range(6)]
    def test_nn_visits_all(self):
        self.assertEqual(len(nearest_neighbour(self.pts, self.start)), 6)
    def test_two_opt_not_worse(self):
        nn = nearest_neighbour(self.pts, self.start)
        opt = two_opt(nn, self.start)
        def total(r):
            p = [self.start] + r
            return sum(haversine_m((p[i]["lat"], p[i]["lon"]),
                                   (p[i+1]["lat"], p[i+1]["lon"])) for i in range(len(p)-1))
        self.assertLessEqual(total(opt), total(nn) + 1e-6)
    def test_plan_route_totals(self):
        r = plan_route(self.pts, self.start)
        self.assertEqual(len(r["waypoints"]), 6)
        self.assertGreater(r["total_m"], 0)
        self.assertGreaterEqual(r["battery_segments"], 1)
        self.assertAlmostEqual(r["spray_litres"], 7.2, places=1)
    def test_plan_route_empty(self):
        self.assertEqual(plan_route([], self.start)["total_m"], 0)
    def test_coverage_route(self):
        c = coverage_route(240, 240, swath_m=18)
        self.assertEqual(c["lanes"], 14)
        self.assertAlmostEqual(c["coverage_ha"], 5.76, places=2)
        self.assertGreater(c["distance_m"], 240 * 14)

class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.field = generate_field(42); self.tile = generate_tile(42)
    def test_detection_metrics_strong(self):
        m = detection_metrics(detect_objects(self.tile), self.tile.ground_truth)
        self.assertGreaterEqual(m["overall"]["f1"], 0.85)
        self.assertEqual(m["ground_truth"], 26)
    def test_per_class_present(self):
        m = detection_metrics(detect_objects(self.tile), self.tile.ground_truth)
        self.assertEqual(len(m["per_class"]), 4)
    def test_stress_metrics(self):
        s = stress_metrics(self.field)
        self.assertGreater(s["f1"], 0.5)
        self.assertEqual(s["tp_cells"] + s["fp_cells"] + s["fn_cells"] + s["tn_cells"], 2304)
    def test_benchmark_runs(self):
        b = benchmark(runs=3)
        self.assertGreater(b["detection_ms_median"], 0)
        self.assertGreater(b["tiles_per_second"], 0)

if __name__ == "__main__":
    unittest.main()
