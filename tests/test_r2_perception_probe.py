"""Camera and clearance cannot certify motion from two ambiguous snapshots."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("cv2", "numpy", "mujoco")), "lab dependencies"
)
class PerceptionProbe(unittest.TestCase):
    def test_identical_input_but_different_physical_scene(self):
        from tools.r2_perception_probe import corner

        value = corner()
        self.assertAlmostEqual(value["gap_mm"], 40)
        self.assertEqual(value["changed_pixels"], {"960x540": 0, "540x960": 0})
        self.assertIs(value["same_as_empty_165"], True)
        self.assertIsNone(value["fan_fault"])
        self.assertEqual(value["floor_fault"], "floor_close")

    def test_two_successive_confirmations_reset_both_sensors(self):
        from tools.r2_perception_probe import observe

        for camera, clear in ((0, 150), (150, 0), (0, 0), (125, 125)):
            for changing in (False, True):
                result = list(observe(camera, clear, changing))
                self.assertEqual(len(result), 2)
                for elapsed, window in result:
                    self.assertEqual(len(window), 5)
                    self.assertGreater(min(window), 0)
                    if not changing:
                        self.assertEqual(elapsed, 125 + max(camera, clear))
