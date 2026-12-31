"""No device, recording, or model files are needed for this test."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(
    importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
    "requires OpenCV and NumPy",
)
class TagSweep(unittest.TestCase):
    def test_positive_and_negative_scenes_reach_the_inspection_gate(self):
        from tools import tag_sweep as sweep

        samples = {}
        for spec in sweep.cases("dev"):
            samples.setdefault(spec["family"], spec)
        for family in ("clean", "wrong", "missing", "duplicate", "hidden_copy", "bad_matrix"):
            with self.subTest(family=family):
                self.assertIn(family, samples)
                result = sweep.evaluate(samples[family])
                expected = family in ("clean", "hidden_copy", "bad_matrix")
                self.assertEqual(result["confirmed"], expected)
                self.assertEqual(result["hits"], 8 if expected else 0)
                self.assertEqual(result["visible_false_hits"], 0)
                self.assertEqual(result["ambiguous_confirm"], family == "hidden_copy")
                if family == "bad_matrix":
                    self.assertEqual(result["ranges"], 0)

    def test_identical_scene_replay_is_paired_and_aggregate_keeps_adverse_rows(self):
        from tools import tag_sweep as sweep

        options = [s for s in sweep.cases("dev") if s["family"] == "hidden_copy"]
        self.assertTrue(options)
        sample = options[0]
        first = sweep.evaluate(sample)
        self.assertEqual(first, sweep.evaluate(sample))
        self.assertEqual(len(first["pixels_sha256"]), 64)
        summary = sweep.summarize([first])
        self.assertEqual(summary["ambiguous_confirm"], 1)
        self.assertEqual(summary["scenes"], 1)
        self.assertEqual(summary["frames"], 8)


if __name__ == "__main__":
    unittest.main()
