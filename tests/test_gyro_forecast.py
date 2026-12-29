"""Independent alarm, timing and scoring checks. No sensors or servos."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

READY = all(find_spec(n) is not None for n in ("numpy", "mujoco"))
if READY:
    import numpy as np
    from sim import plant
    from tools import forecast_scenarios as fs, gyro_forecast as f


@unittest.skipUnless(READY, "optional numpy and mujoco required")
class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = np.zeros((2, plant.SAMPLES, 3))
        cls.params = (
            np.zeros((plant.SAMPLES, 3)),
            np.zeros((plant.SAMPLES, 3 * f.WINDOW, 3)),
        )

    def policy(self):
        return f.Dual(self.bank, self.params, np.zeros(3), 0.0)

    def test_delay_and_first_integer_change(self):
        p = self.policy()
        for row, when in [(p.chosen.first.short, 4350), (p.chosen.third, 5250)]:
            self.assertEqual(
                f.first_difference(row, p.chosen.first.walk, 7), (when, when + 7)
            )
        old = f.late.SecondWindow(plant.model())
        for before, after, n in (
            (old.first.short, p.chosen.first.short, 1400),
            (old.first.walk, p.chosen.first.walk, 552),
            (old.third, p.chosen.third, 525),
        ):
            np.testing.assert_array_equal(before[:n], after[:n])
        self.assertEqual(f.first_difference(old.third, old.first.walk, 0), (5250, 5250))
        self.assertEqual(
            f.first_difference(old.first.walk, old.first.walk, 5), (None, None)
        )

    def test_float_vs_tick(self):
        p = self.policy()
        b = p.chosen
        self.assertEqual(f.exact_departure(b.first.walk, b.third), 5230)
        self.assertEqual(f.first_difference(b.third, b.first.walk, 7), (5250, 5257))
        self.assertEqual(f.exact_departure(b.first.walk, b.first.walk), None)

    def test_five_consecutive_and_boundary(self):
        for t, mag, count, trigger, n in [
            (429, 1.21, 4, None, 4),
            (429, 1.19, 6, None, 4),
            (429, 1.21, 5, 4330, 2),
            (430, 1.21, 5, 4340, 3),
            (517, 1.21, 6, 5210, 3),
            (518, 1.21, 5, 5220, 4),
        ]:
            p = self.policy()
            for i in range(550):
                x = np.zeros(3)
                if t <= i < t + count:
                    x[2] = mag
                p.tick(i, x, None)
            s = p.status()
            self.assertEqual(s["trigger_ms"], trigger)
            self.assertEqual(s["planned_steps"], n)
            self.assertEqual(s["too_late"], trigger is not None and n == 4)

    def test_excess_includes_prior_samples_only(self):
        p = self.policy()
        for i in range(434):
            y = np.full(3, 0.25) if i < 433 else np.full(3, 50.0)
            p.tick(i, y, None)
        self.assertIsNone(p.status()["trigger_ms"])
        self.assertAlmostEqual(p.status()["checks"][0]["innovation"], 0.25)
        p = self.policy()
        for i in range(434):
            p.tick(i, np.full(3, 0.251), None)
        self.assertEqual(p.status()["trigger_ms"], 4330)

    def test_bad_data_stop(self):
        p = self.policy()
        with self.assertRaises(ValueError):
            p.tick(1, np.zeros(3), None)
        with self.assertRaises(ValueError):
            p.tick(0, [0, 0, np.nan], None)
        with self.assertRaises(ValueError):
            f.Dual(self.bank, self.params, np.ones(2), 0.1)
        with self.assertRaises(ValueError):
            f.train(np.ones((2, 3, 4)))
        q = f.Forecast(self.params)
        with self.assertRaises(ValueError):
            q.observe(np.zeros(3))
        q.expected()
        with self.assertRaises(ValueError):
            q.expected()

    def test_forecast_has_no_self_or_future_observation(self):
        rng = np.random.default_rng(91)
        x = rng.normal(size=(6, plant.SAMPLES, 3))
        # Exercise the fit on a tiny calibration grid. Change only future curves.
        z = x.copy()
        z[:, 23:] += 4.0
        a, b = f.train(x), f.train(z)
        np.testing.assert_array_equal(a[1][:23], b[1][:23])
        p = f.Forecast(a)
        v = rng.normal(size=(plant.SAMPLES, 3))
        predicted = []
        for i, row in enumerate(v):
            predicted.append(p.expected())
            p.observe(row)
        i = 131
        delta = v[i - f.WINDOW : i] - a[0][i - f.WINDOW : i]
        np.testing.assert_allclose(predicted[i], a[0][i] + delta.ravel() @ a[1][i])
        with self.assertRaises(ValueError):
            p.expected()

    def test_perturb_future_only(self):
        a, b = self.policy(), self.policy()
        for i in range(600):
            y = np.zeros(3)
            z = y.copy()
            if i >= 481:
                z[1] = 2
            left = a.tick(i, y, None)
            right = b.tick(i, z, None)
            if i < 481:
                self.assertEqual(a.status(), b.status())
            if i < 523:
                np.testing.assert_array_equal(left, right)
            if i == 523:
                self.assertGreater(float(np.max(np.abs(left - right))), 0)
                self.assertLess(float(np.max(np.abs(left - right))), 1e-15)
            if i < 525:
                np.testing.assert_array_equal(
                    np.rint(left / plant.TICK), np.rint(right / plant.TICK)
                )
            if i == 525:
                self.assertFalse(
                    np.array_equal(
                        np.rint(left / plant.TICK), np.rint(right / plant.TICK)
                    )
                )
        self.assertEqual(a.status()["planned_steps"], 4)
        self.assertEqual(b.status()["planned_steps"], 3)

    def test_fill_gaps_before_duration_filter(self):
        fts = SimpleNamespace(
            yaw=np.zeros((120, 2)),
            clearance=np.zeros((120, 2)),
            points=np.zeros((120, 2, 3)),
        )
        fts.yaw[60:, 0] = np.deg2rad(0.6)
        fts.points[60:, 0, 0] = 0.0022
        load = np.full((120, 2), 12.0)
        load[55:65, 0] = 0.0
        b = f.joined_support(fts, load)
        self.assertFalse(b["within"])
        self.assertAlmostEqual(b["twist_deg"], 0.6)
        self.assertAlmostEqual(b["slip_mm"], 2.2)
        self.assertEqual(b["intervals"][0]["loaded"], 110)
        self.assertIsNone(f.joined_support(fts, load * 0)["twist_deg"])

    def test_independent_calibrations_and_exact_old_traces(self):
        grid = f.gm.library_conditions() + f.extension()
        self.assertEqual(len(set(grid)), 405)
        for r in fs.scenarios("original"):
            b, _, trace = fs.inputs(r)
            b0, t0 = f.gm.signals(r)
            np.testing.assert_array_equal(b0, b)
            np.testing.assert_array_equal(t0, trace)

    def test_conditions_and_pairing(self):
        z = fs.challenge()
        self.assertEqual(len(z), 120)
        groups = set()
        for j in range(0, len(z), 3):
            a, b, c = z[j : j + 3]
            self.assertEqual(
                [k["terrain"] for k in (a, b, c)], ["level", "pulse", "strip"]
            )
            for k in (b, c):
                np.testing.assert_array_equal(fs.inputs(a)[2], fs.inputs(k)[2])
            groups.add((a["delta_g"], tuple(a["trunk_shift_mm"]), a["delay_ms"]))
            self.assertNotIn(
                (a["delta_g"], tuple(a["trunk_shift_mm"]), a["delay_ms"]),
                f.extension() + f.gm.library_conditions(),
            )
        self.assertEqual(len(groups), 20)
        self.assertEqual(fs.physical(dict(z[0], mu=0.33))["mu"], 0.33)
        with self.assertRaises(ValueError):
            fs.inputs(dict(z[0], latency="ignored"))
        with self.assertRaises(ValueError):
            fs.inputs(dict(z[0], pulse_mu=0.6))
        with self.assertRaises(ValueError):
            fs.inputs(dict(z[0], rho=1.0))

    def test_late_and_stopped_are_not_clean(self):
        data = []
        for late in (True, False):
            for n in (2, 3, 4):
                v = dict(
                    switch=dict(too_late=late, planned_steps=n),
                    sides="RLRL"[:n],
                    checks_pass=n == 4,
                    branch_ok=not late,
                    physical_screen=True,
                    four_clean=n == 4 and not late,
                    saturation_substeps=0,
                )
                data.append(dict(case={"terrain": "level"}, veto=v, forecast=v))
        rows = f.aggregate(data)["initial/level/forecast"]
        self.assertEqual(
            [
                rows[k]
                for k in (
                    "count",
                    "two",
                    "three",
                    "four_seven",
                    "four_clean",
                    "too_late",
                )
            ],
            [6, 2, 2, 2, 1, 3],
        )


if __name__ == "__main__":
    unittest.main()
