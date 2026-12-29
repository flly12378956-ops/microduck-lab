"""Offline timing regression for the extra landing option."""

from importlib.util import find_spec
import json
import unittest

AVAILABLE = all(find_spec(name) is not None for name in ("mujoco", "numpy"))
if AVAILABLE:
    import numpy as np
    from sim import plant
    from tools import late_settle as late


@unittest.skipUnless(AVAILABLE, "optional numpy and mujoco required")
class LateSettle(unittest.TestCase):
    def test_reference_preserves_history(self):
        walk, _ = late.frozen.plans(plant.model())
        untouched = walk.copy()
        third = late.third_plan(walk)
        np.testing.assert_array_equal(untouched, walk)
        np.testing.assert_array_equal(third[:523], walk[:523])
        self.assertTrue((third[531:] == third[531]).all())
        raw = third[523:] / plant.TICK
        np.testing.assert_allclose(raw, np.rint(raw), atol=1e-10, rtol=0)

    def test_boundary_times_and_late_warning(self):
        model = plant.model()
        for k, n in ((4330, 2), (4340, 3), (4820, 3), (5210, 3), (5220, 4), (5800, 4)):
            control = late.SecondWindow(model, request_ms=k)
            for i in range(581):
                value = control.tick(i, np.zeros(3), None)
            expected = {
                2: control.first.short,
                3: control.third,
                4: control.first.walk,
            }[n]
            np.testing.assert_array_equal(value, expected[580])
            self.assertEqual(n, control.status()["planned_steps"])
            self.assertEqual(n == 4, control.status()["too_late"])

    def test_causal_gyro_requires_five(self):
        c = late.SecondWindow(plant.model(), flat_gyro=np.zeros((plant.SAMPLES, 3)))
        for i in range(482):
            c.tick(i, np.ones(3) if i >= 478 else np.zeros(3), None)
        self.assertEqual(c.status()["planned_steps"], 4)
        c.tick(482, np.ones(3), None)
        self.assertEqual(c.status()["planned_steps"], 3)
        self.assertEqual(c.status()["trigger_ms"], 4820)
        with self.assertRaises(ValueError):
            c.tick(482, np.ones(3), None)

    def test_fresh_cases(self):
        def conditions(rows):
            return {
                json.dumps(
                    {
                        k: v
                        for k, v in x.items()
                        if k not in ("seed", "noise_dps", "group")
                    },
                    sort_keys=True,
                )
                for x in rows
            }

        fresh = conditions(late.new_cases())
        self.assertEqual(len(fresh), 31)
        self.assertTrue(fresh.isdisjoint(conditions(late.frozen.holdout())))
        self.assertTrue(fresh.isdisjoint(conditions(late.frozen.cases("development"))))

    def test_pulse_model(self):
        r = late.compare((dict(group="core", terrain="pulse"), 4820, None))
        self.assertEqual(r["identical_prefix_samples"], 523)
        self.assertTrue(r["second"]["three_step_diagnostic"])
        self.assertFalse(r["second"]["checks_pass"])
        self.assertEqual(r["original"]["later_landings"], 2)
        self.assertEqual(r["second"]["later_landings"], 1)
        self.assertLess(
            r["second"]["max_post_request_xy_mm"],
            r["original"]["max_post_request_xy_mm"],
        )
