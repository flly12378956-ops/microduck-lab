"""The long-sequence screen is additional. It must not manufacture a four-step pass."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(m) for m in ("numpy", "mujoco")), "install lab dependencies"
)
class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.stride_score"), "missing duration screen")
        from sim import stride_score as scorer

        self.scorer = scorer

    def example(self, n=12):
        return dict(
            samples=1400,
            stop_s=None,
            warnings=0,
            rest_tail={"quiet_diagnostic": True},
            sides="RL" * (n // 2) + "R" * (n % 2),
            steps_mm=[20.0] * n,
            intervals_ms=[700] * (n - 1),
            peak_twist_deg=0.5,
            joined_twist_deg=0.49999,
            peak_slip_mm=2.0,
            saturation_substeps=0,
            filled={"twist_deg": 0.5, "slip_mm": 2.0, "within": True},
        )

    def test_equal_limits_and_boundary_crossings(self):
        s = self.scorer
        for n in [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
            self.assertEqual(s.reasons(self.example(n), n), [])
        for n in [5, 7, 9]:
            for key, value in (
                ("steps_mm", [19.99999] * n),
                ("intervals_ms", [701] * (n - 1)),
                ("peak_twist_deg", 0.500001),
                ("peak_slip_mm", 2.00001),
                ("saturation_substeps", 1),
                ("sides", "L" * n),
            ):
                self.assertTrue(s.reasons(dict(self.example(n), **{key: value}), n))
        for invalid in (1, False, 13, 5.0):
            with self.assertRaises(ValueError):
                s.reasons(self.example(), invalid)
        r = self.example()
        for name, bad in (
            ("warnings", 1),
            ("stop_s", 13.9995),
            ("samples", 1399),
            ("sides", "LR" * 6),
            ("intervals_ms", [701] + [500] * 10),
            ("steps_mm", [24.0] * 11 + [19.99999]),
            ("saturation_substeps", 1),
            ("rest_tail", None),
            ("rest_tail", {"quiet_diagnostic": False}),
            ("peak_twist_deg", 0.500001),
            ("peak_slip_mm", 2.0001),
            ("joined_twist_deg", 0.5000001),
            ("joined_twist_deg", None),
            ("filled", dict(r["filled"], within=False)),
            ("filled", dict(r["filled"], slip_mm=2.00001)),
        ):
            self.assertTrue(s.reasons(dict(r, **{name: bad}), 12), name)
        self.assertTrue(s.reasons(r, 4))
        self.assertTrue(s.reasons(self.example(2), 0))

    def test_nonnumeric_or_short_results_are_never_accepted(self):
        s = self.scorer
        for val in [float("nan"), float("inf"), None, True]:
            for k in ["peak_twist_deg", "peak_slip_mm", "joined_twist_deg"]:
                self.assertTrue(s.reasons(dict(self.example(), **{k: val}), 12))
            self.assertTrue(s.reasons(dict(self.example(), steps_mm=[val] * 12), 12))
        self.assertTrue(s.reasons(dict(self.example(), steps_mm=[]), 12))
        self.assertTrue(s.reasons(dict(self.example(), intervals_ms=[]), 12))
        with self.assertRaises(ValueError):
            s.reasons(self.example(), -1)

    def test_raw_crossing_beats_rounded_half_degree(self):
        for n in [0, 4, 12]:
            item = self.example(n)
            with_flag = dict(
                item, screen={"twist_max_half_degree": False}, first_over_ms=120
            )
            self.assertIn("twist", self.scorer.reasons(with_flag, n))
            self.assertIn("twist", self.scorer.reasons(dict(item, first_over_ms=0), n))
            self.assertEqual(
                self.scorer.reasons(
                    dict(
                        item, first_over_ms=None, screen={"twist_max_half_degree": True}
                    ),
                    n,
                ),
                [],
            )

    def test_no_alignment_to_noncausal_telemetry(self):
        f = self.scorer.Fixed
        from sim.stride_plans import reference
        import numpy as np

        w = reference("s1")
        a = f(w)
        b = f(w)
        for i in range(1400):
            np.testing.assert_array_equal(
                a.tick(i, np.ones(3), np.zeros(10)),
                b.tick(i, np.zeros(3), np.full(10, 0.5)),
            )
        self.assertFalse(hasattr(a, "actuate"))

    def test_hold_load_is_recorded_only_after_actuation(self):
        import numpy as np

        minimum = self.scorer.hold_minimum
        a = np.array([[0.0, 0.0], [4.0, 4.0], [2.0, 3.0]])
        self.assertEqual(minimum(a, 1), 2.0)
        self.assertEqual(minimum(a, 0), 0.0)
        self.assertIsNone(minimum(a, 3))
        self.assertIsNone(minimum(a, None))
        self.assertIsNone(minimum(a, -1))
        self.assertIsNone(minimum(np.full((4, 2), np.nan), 1))


if __name__ == "__main__":
    unittest.main()
