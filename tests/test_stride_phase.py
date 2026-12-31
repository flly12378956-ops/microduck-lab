"""The nine delayed targets are fixed and gain decisions remain causal."""

from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class PhaseTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from sim import stride_phase as phase
        from tools import distance_phase as fixture

        self.p = phase
        self.f = fixture
        self.np = np

    def test_nine_fixed_delays_and_no_future_receipts(self):
        p, np = self.p, self.np
        n = 6116
        original = (4,) * n
        later = original[:248] + (2, 6) * ((n - 248) // 2)
        a, meta = p.Transport("shaped", original).compile(n)
        b, changed = p.Transport("shaped", later).compile(n)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(meta["release_half_sha"], changed["release_half_sha"])
        self.assertNotEqual(meta["receipt_sha"], changed["receipt_sha"])
        raw, _ = p.Transport("direct", later).compile(n)
        self.assertFalse(np.array_equal(raw, b))
        starts = np.searchsorted(a, np.arange(1, n + 1))
        expected = 20 * np.arange(n) + 8
        expected[245:254] += np.array([1, 2, 2, 3, 3, 3, 2, 2, 1])
        np.testing.assert_array_equal(starts, expected)
        self.assertEqual(meta["period_ms"], [9.5, 10.5])
        self.assertEqual(meta["released_before_end"], n)
        self.assertEqual(meta["lead_ms"], 20)
        for bad in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                p.offset(bad)

    def test_rejects_unrepresentable_or_unordered_timing(self):
        p = self.p
        for broken in (
            p.Transport("x", (4,) * 1400),
            p.Transport("direct", (4,) * 1399),
            p.Transport("direct", (False,) * 1400),
            p.Transport("direct", (10, 0) * 700),
            p.Transport("anchored", (11,) * 1400),
            p.Transport("shaped", (9,) * 1400),
        ):
            with self.assertRaises(ValueError):
                broken.compile(1400)

    def test_same_trace_for_all_arms_and_distinct_backgrounds(self):
        from collections import Counter

        f, p = self.f, self.p
        jobs = f.jobs("clock18")
        self.assertEqual(len(jobs), 108)
        self.assertEqual(len({f.t.stream.identity(j) for j in jobs}), 108)
        self.assertEqual(
            Counter(j.condition for j in jobs),
            {"cycle": 36, "burst": 36, "uniform": 36},
        )
        self.assertEqual(len({j.run.case["seed"] for j in jobs}), 36)
        for i in range(0, len(jobs), 6):
            trace = f.delays(jobs[i])
            self.assertTrue(all(f.delays(j) == trace for j in jobs[i : i + 6]))
            self.assertTrue(0 <= min(trace) <= max(trace) <= 8)
            for mode in p.MODES:
                _, stats = p.Transport(mode, trace).compile(f.COUNT)
                self.assertLessEqual(stats["peak_pending"], 4)
                self.assertEqual(stats["targets"], 6116)
                if mode == "shaped":
                    self.assertEqual(stats["period_ms"], [9.5, 10.5])
                if mode != "direct":
                    self.assertGreaterEqual(stats["wait_ms"][0], 16)

    def test_preserves_the_controller_and_rejects_foreign_schedule(self):
        from sim import stride_distance as d

        with self.assertRaises(ValueError):
            d.simulate(self.f.jobs("demo")[0], 84, transport=object())
        with self.assertRaises(ValueError):
            self.f.jobs("other")

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_original_and_buffered_engine_parity(self):
        from sim import stride_distance as d, stride_playout as clock

        job = self.f.jobs("range")[13]
        trace = self.f.delays(job)[: d.length(12)]
        plant, _ = clock.plant_input(job, d.length(12), "anchored")
        noise = d.errors(job, 12)

        def trial(j, mode=None):
            return d.simulate(
                j,
                12,
                controller=d.heading.Heading(12),
                noise=noise,
                transport=None if mode is None else self.p.Transport(mode, trace),
            )

        for fixture, kind in ((job, "direct"), (plant, "anchored")):
            a, b = trial(fixture), trial(job, kind)
            for name in ("history", "commands", "gyro", "loads"):
                self.np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        shifted = trial(job, "shaped")
        self.np.testing.assert_array_equal(b.history[:245], shifted.history[:245])
        self.np.testing.assert_array_equal(b.commands[:757], shifted.commands[:757])
        self.assertFalse(self.np.array_equal(b.gyro, shifted.gyro))


if __name__ == "__main__":
    unittest.main()
