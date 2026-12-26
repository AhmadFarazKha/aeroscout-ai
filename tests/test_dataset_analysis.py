import unittest
from aeroscout.analysis import (detect_objects, health_class, health_summary,
                                iou, ndvi_from_bands, nms, stress_clusters)
from aeroscout.dataset import Box, CLASSES, generate_field, generate_tile

class TestDataset(unittest.TestCase):
    def setUp(self):
        self.field = generate_field(42); self.tile = generate_tile(42)
    def test_field_shape(self):
        self.assertEqual((self.field.rows, self.field.cols), (48, 48))
        self.assertEqual(len(self.field.ndvi), 48)
    def test_field_deterministic(self):
        self.assertEqual(generate_field(42).ndvi, self.field.ndvi)
    def test_field_seed_changes(self):
        self.assertNotEqual(generate_field(7).ndvi, self.field.ndvi)
    def test_ndvi_range(self):
        vals = [v for row in self.field.ndvi for v in row]
        self.assertTrue(all(-1 <= v <= 1 for v in vals))
    def test_bands_reconstruct_ndvi(self):
        for r in (0, 20, 47):
            for c in (0, 20, 47):
                self.assertAlmostEqual(
                    ndvi_from_bands(self.field.red[r][c], self.field.nir[r][c]),
                    self.field.ndvi[r][c], places=3)
    def test_field_area(self):
        self.assertAlmostEqual(self.field.area_ha, 5.76, places=2)
    def test_stress_truth_exists(self):
        self.assertGreater(sum(sum(r) for r in self.field.stress_truth), 20)
    def test_tile_objects(self):
        self.assertEqual(len(self.tile.ground_truth), 26)
    def test_tile_classes_present(self):
        self.assertEqual({b.cls for b in self.tile.ground_truth}, set(CLASSES))
    def test_tile_boxes_inside(self):
        for b in self.tile.ground_truth:
            self.assertTrue(0 <= b.x and b.x2 <= self.tile.size)
            self.assertTrue(0 <= b.y and b.y2 <= self.tile.size)
    def test_tile_small_objects(self):
        for b in self.tile.ground_truth:
            self.assertLessEqual(max(b.w, b.h), 26)
    def test_tile_deterministic(self):
        self.assertEqual(generate_tile(42).raster, self.tile.raster)

class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.field = generate_field(42); self.tile = generate_tile(42)
    def test_health_classes(self):
        self.assertEqual(health_class(0.8), "healthy")
        self.assertEqual(health_class(0.5), "watch")
        self.assertEqual(health_class(0.35), "stressed")
        self.assertEqual(health_class(0.1), "critical")
    def test_health_summary_sums(self):
        s = health_summary(self.field)
        self.assertEqual(sum(s[k]["cells"] for k in
                             ("healthy", "watch", "stressed", "critical")), 2304)
    def test_ndvi_zero_denominator(self):
        self.assertEqual(ndvi_from_bands(0, 0), 0.0)
    def test_clusters_found(self):
        self.assertGreaterEqual(len(stress_clusters(self.field)), 3)
    def test_clusters_sorted_by_severity(self):
        cl = stress_clusters(self.field)
        self.assertEqual([z["mean_ndvi"] for z in cl],
                         sorted(z["mean_ndvi"] for z in cl))
    def test_cluster_area_positive(self):
        for z in stress_clusters(self.field):
            self.assertGreater(z["area_ha"], 0)
    def test_iou_identical(self):
        b = Box("weed_patch", 0, 0, 10, 10); self.assertEqual(iou(b, b), 1.0)
    def test_iou_disjoint(self):
        self.assertEqual(iou(Box("weed_patch", 0, 0, 5, 5),
                             Box("weed_patch", 20, 20, 5, 5)), 0.0)
    def test_nms_suppresses_overlap(self):
        boxes = [Box("weed_patch", 0, 0, 10, 10, 0.9),
                 Box("weed_patch", 1, 1, 10, 10, 0.8),
                 Box("pest_damage", 50, 50, 10, 10, 0.7)]
        self.assertEqual(len(nms(boxes)), 2)
    def test_detect_finds_most(self):
        dets = detect_objects(self.tile)
        self.assertGreaterEqual(len(dets), 20)
    def test_detect_scores_valid(self):
        for d in detect_objects(self.tile):
            self.assertTrue(0.5 <= d.score <= 0.99)
            self.assertIn(d.cls, CLASSES)

if __name__ == "__main__":
    unittest.main()
