"""Synthetic and fixed-model checks for offline comparisons."""

from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest

AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "mujoco"))
if AVAILABLE:
    import numpy as np
    from sim import plant
    from tools import gait_candidate as study


@unittest.skipUnless(AVAILABLE, "optional numpy and mujoco required")
class TimedWalk(unittest.TestCase):
    def test_unique_holdout(self):
        jobs = study.holdout()
        self.assertEqual(len(jobs), 60)
        self.assertEqual(len(study.cases("development")), 45)
        self.assertEqual({r["seed"] for r in jobs}, set(range(91200, 91260)))
        key = {
            json.dumps(
                {k: v for k, v in r.items() if k not in ("seed", "group")},
                sort_keys=True,
            )
            for r in jobs
        }
        self.assertEqual(len(key), 60)
        self.assertEqual(len(study.cases("inertia")), 129)
        self.assertEqual(len(study.cases("window")), 30)

    def test_common_prefix_and_limits(self):
        m = plant.model()
        level = plant.targets(m, "level")
        walk, short = study.plans(m)
        np.testing.assert_array_equal(walk[:435], short[:435])
        self.assertTrue((walk[435] != short[435]).any())
        self.assertTrue((walk[:317] == level[:317]).all())
        self.assertTrue((walk[750:] == level[750:]).all())
        self.assertTrue((short[490:] == short[490]).all())
        for plan in (walk, short):
            raw = plan[2:] / plant.TICK
            np.testing.assert_allclose(raw, np.rint(raw), atol=1e-10, rtol=0)
            self.assertLessEqual(abs(raw).max(), 512)
        self.assertLessEqual(abs(walk - level).max(), 12 * plant.TICK + 1e-12)

    def test_request_boundary_and_bad_input(self):
        m = plant.model()
        for t in (4330, 4340):
            policy = study.Candidate(m, request_ms=t)
            for i in range(436):
                value = policy.tick(i, np.zeros(3), None)
            self.assertEqual(policy.brake, t == 4330)
            self.assertEqual(policy.status()["too_late"], t == 4340)
            np.testing.assert_array_equal(
                value, (policy.short if policy.brake else policy.walk)[435]
            )
            with self.assertRaises(ValueError):
                policy.tick(435, np.zeros(3), None)
        for t in (-10, False, 4, 14600):
            with self.assertRaises(ValueError):
                study.Candidate(m, request_ms=t)
        with self.assertRaises(ValueError):
            study.Candidate(m).tick(0, [1, 2, float("nan")], None)

    def test_no_future_feedback_or_label(self):
        m = plant.model()
        ref = np.zeros((plant.SAMPLES, 3))
        policies = [study.Candidate(m, flat_gyro=ref), study.Candidate(m)]
        for p in policies:
            for i in range(430):
                p.tick(i, np.ones(3) if i >= 426 else np.zeros(3), None)
            self.assertFalse(p.brake)
            p.tick(430, np.ones(3), None)
        self.assertTrue(policies[0].brake)
        self.assertFalse(policies[1].brake)
        self.assertEqual(policies[0].status()["trigger_ms"], 4300)
        self.assertIsNone(policies[1].status()["trigger_ms"])

    def test_joined_yaw_audit_preserves_original(self):
        feet = SimpleNamespace(yaw=np.zeros((220, 2)), clearance=np.zeros((220, 2)))
        loads = np.ones((220, 2)) * 2
        loads[100:102, 0] = 0
        feet.yaw[:, 0] = np.deg2rad(np.linspace(0, 0.72, 220))
        self.assertEqual(study.strict_yaw(feet, loads), 0.72)
        loads[100:113, 0] = 0
        self.assertLess(study.strict_yaw(feet, loads), 0.5)

    def test_three_terrains_and_stop(self):
        for case in study.cases("core"):
            rec = study.evaluate((case, "candidate", None))
            self.assertTrue(rec["checks_pass"], rec)
            self.assertFalse(rec["hardware_output"])
            self.assertEqual(rec["samples"], 1400)
            self.assertFalse(rec["switch"]["switched"])
            self.assertTrue(rec["rest_tail"]["quiet_diagnostic"])
        rec = study.evaluate((dict(group="core", terrain="strip"), "settle", None))
        self.assertFalse(rec["checks_pass"])
        self.assertTrue(rec["switched_to_short"])
        self.assertTrue(rec["two_step_tail_quiet"])
        self.assertEqual(rec["saturation_substeps"], 0)
        self.assertLessEqual(rec["peak_twist_deg"], 0.5)
        for side in ("left", "right"):
            self.assertGreater(rec["rest_tail"][f"min_load_{side}_N"], 7)
