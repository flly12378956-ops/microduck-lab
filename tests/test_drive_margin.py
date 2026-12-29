"""Offline F00 actuator checks. No device or measured servo data is needed."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

READY = all(find_spec(name) is not None for name in ("numpy", "mujoco"))
if READY:
    import mujoco as mj
    import numpy as np

    from sim import plant, study
    from sim.drive_margin import DriveMargin


@unittest.skipUnless(READY, "optional numpy and mujoco required")
class DriveTests(unittest.TestCase):
    def test_invalid_ratios_and_windows(self):
        for key in ("torque_scale", "voltage_scale"):
            for bad in (True, "0.9", None, 0, -1, 1.1, float("inf"), float("nan")):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    DriveMargin(**{key: bad})
        for start, end in ((-1, 1), (9, 9), (4, 2), (0, 14001), (1.5, 4), (0, True)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                DriveMargin(start_ms=start, end_ms=end)
        for i in (-1, 0.5, True):
            with self.subTest(i=i), self.assertRaises(ValueError):
                DriveMargin().force_limit(None, None, None, i)

    def test_torque_and_supply_have_different_speed_effects(self):
        cap, intercept, speed = DriveMargin().envelope()
        self.assertEqual((cap, intercept, speed), (1.43825, 4.0425, 6.5633333333))
        k = 0.8
        self.assertEqual(
            DriveMargin(torque_scale=k).envelope(), (cap * k, intercept * k, speed)
        )
        self.assertEqual(
            DriveMargin(voltage_scale=k).envelope(), (cap * k, intercept * k, speed * k)
        )

    def test_real_model_driving_braking_and_overspeed_both_signs(self):
        m = plant.model()
        d = mj.MjData(m)
        d.qpos[:] = m.key_qpos[0]
        drive = DriveMargin(torque_scale=0.9, voltage_scale=0.8)
        cap, intercept, speed = drive.envelope()
        self.assertAlmostEqual(cap, 1.43825 * 0.72)
        self.assertAlmostEqual(intercept, 4.0425 * 0.72)
        # Back-driven axes can exceed the zero-drive speed. Braking still has a cap.
        d.qvel[6:] = speed * np.array([0, 0.1, -0.1, 0.9, -0.9, 1, -1.1, 1.1, -1.1, 0])
        demand = np.array([2, 2, -2, 2, -2, 2, -2, -2, 2, 0.1])
        goal = d.qpos[7:] + (demand + 0.6 * d.qvel[6:]) / 40
        velocity = d.qvel.copy()
        d.ctrl[:] = goal
        self.assertTrue(drive.force_limit(m, d, goal, 0))
        expected = np.array([cap] * 3 + [intercept * 0.1] * 2 + [0] * 2 + [cap] * 3)
        np.testing.assert_allclose(m.actuator_forcerange[:, 1], expected)
        np.testing.assert_allclose(m.actuator_forcerange[:, 0], -expected)
        mj.mj_forward(m, d)
        np.testing.assert_allclose(d.actuator_force, np.clip(demand, -expected, expected))
        np.testing.assert_array_equal(d.qvel, velocity)
        np.testing.assert_array_equal(d.ctrl, goal)
        self.assertFalse(np.any(d.qfrc_applied) or np.any(d.xfrc_applied))

    def test_half_open_substeps_and_independent_bindings(self):
        m = plant.model()
        d = mj.MjData(m)
        goal = np.full(m.nu, 1 / 40)
        drive = DriveMargin(torque_scale=0.5, start_ms=1, end_ms=3)
        first, second = drive.bind(), drive.bind()
        for i, active in enumerate([False, False, True, True, True, True, False]):
            self.assertIs(first(m, d, goal), active)
            self.assertEqual(m.actuator_forcerange[0, 1], 1.43825 * (0.5 if active else 1))
            self.assertIs(drive.force_limit(m, d, goal, i), active)
        self.assertIs(second(m, d, goal), False)

    def test_original_saturation_tolerance_is_preserved(self):
        m = plant.model()
        d = mj.MjData(m)
        drive = DriveMargin(voltage_scale=0.9)
        cap = drive.envelope()[0]
        for extra, expected in ((0.5e-6, False), (1.5e-6, True)):
            goal = np.zeros(m.nu)
            goal[-1] = -(cap + extra) / 40
            self.assertIs(drive.force_limit(m, d, goal, 0), expected)

    def test_w28_nominal_is_bitwise_identical_including_failed_screen(self):
        before = plant.run("pulse", "pulse")
        with patch.object(plant, "force_limit", DriveMargin().bind()):
            after = plant.run("pulse", "pulse")
        for key, old in vars(before).items():
            new = getattr(after, key)
            if isinstance(old, np.ndarray):
                self.assertEqual((old.shape, old.dtype), (new.shape, new.dtype), key)
                self.assertTrue(old.tobytes() == new.tobytes(), key)
            else:
                self.assertEqual(old, new, key)
        self.assertTrue(study.compare_archive(after, "pulse")["match"])
        self.assertFalse(study.summary(after)["screen"]["twist_max_half_degree"])


if __name__ == "__main__":
    unittest.main()
