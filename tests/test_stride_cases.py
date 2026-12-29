"""Every comparison uses fresh synchronized perturbations, never truth as a sensor."""

import unittest
from importlib.util import find_spec

READY = all(find_spec(name) is not None for name in ("numpy", "mujoco"))


@unittest.skipUnless(READY, "install lab dependencies")
class InputTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("sim.stride_cases"), "missing independent stress inputs"
        )
        from sim import stride_cases

        self.c = stride_cases

    def test_regression_and_locked_seeds_are_disjoint(self):
        saved = set()
        for tag, groups in [
            ("past", 402),
            ("load", 24),
            ("blind", 108),
            ("outside", 36),
            ("supply", 48),
        ]:
            rows = list(self.c.inputs(tag))
            self.assertEqual(len(rows), 3 * groups)
            self.assertEqual(len(set((s.name, s.row) for s in rows)), len(rows))
            for a, b, c in zip(rows[::3], rows[1::3], rows[2::3]):
                self.assertEqual(
                    [r.case["terrain"] for r in (a, b, c)], ["level", "pulse", "strip"]
                )
                self.assertEqual([a.row + 1, a.row + 2], [b.row, c.row])
                seed = a.case["seed"]
                for z in self.c.seeds(seed):
                    self.assertNotIn(z, saved)
                    saved.add(z)
                for r in (b, c):
                    for k, v in a.case.items():
                        if k != "terrain":
                            self.assertEqual(r.case[k], v)
                    self.assertEqual(a.drive, r.drive)
        self.assertEqual(len(saved), 3 * (402 + 24 + 108 + 36 + 48))

    def test_all_dimensions_are_exercised_and_not_leaked(self):
        import numpy as np

        items = list(self.c.inputs("blind"))[::3]
        self.assertEqual({r.case["delay_ms"] for r in items}, set(range(9)))
        self.assertTrue(
            all(tuple(r.case["trunk_shift_mm"]).count(0.0) == 0 for r in items)
        )
        self.assertTrue(all(r.case["noise_dps"] > 0 for r in items))
        self.assertGreater(len(set(r.case["mu"] for r in self.c.inputs("outside"))), 4)
        drives = [r.drive for r in self.c.inputs("supply")]
        self.assertTrue(
            any(d.torque_scale < 1 and d.voltage_scale == 1 for d in drives)
        )
        self.assertTrue(
            any(d.voltage_scale < 1 and d.torque_scale == 1 for d in drives)
        )
        self.assertTrue(any(d.torque_scale < 1 and d.voltage_scale < 1 for d in drives))
        self.assertTrue(any(0 < d.start_ms < d.end_ms < 14000 for d in drives))
        for r in items[:3]:
            b, s, x, h = self.c.noise(r)
            self.assertEqual(b.shape, (3,))
            self.assertGreater(s, 0)
            self.assertEqual(h.shape, (1400, 3))
            self.assertFalse(np.array_equal(x, h))
            c = next(m for m in self.c.inputs("blind") if m.row == r.row + 1)
            for a, z in zip((b, s, x, h), self.c.noise(c)):
                np.testing.assert_array_equal(a, z)

    def test_repeatable_and_no_training_load_in_blind(self):
        aa = list(self.c.training())
        b = list(self.c.inputs("blind"))
        self.assertEqual(aa, list(self.c.training()))
        self.assertEqual(b, list(self.c.inputs("blind")))

        def key(r):
            return (
                r.get("delta_g", 0),
                tuple(r.get("trunk_shift_mm", [0] * 3)),
                r["delay_ms"],
            )

        self.assertFalse(set(map(key, aa)) & {key(r.case) for r in b})
        self.assertTrue(all("seed" not in row for row in aa))
        with self.assertRaises(ValueError):
            list(self.c.inputs("typo"))


if __name__ == "__main__":
    unittest.main()
