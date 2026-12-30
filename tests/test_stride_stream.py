"""Strict separation of stream clocks, motion choices and post-run truth."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class Sources(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("sim.stride_stream"), "no transport model")
        from sim import stride_stream as stream

        self.s = stream

    def test_paired_rail_hypotheses_keep_the_same_noise(self):
        import numpy as np

        s = self.s
        all_jobs = list(s.select("rails"))
        self.assertEqual(len(all_jobs), 144)
        self.assertEqual(len({s.identity(x) for x in all_jobs}), 144)
        for i in range(0, len(all_jobs), 36):
            y = s.signals(all_jobs[i])
            for j in range(i, i + 36):
                z = s.signals(all_jobs[j])
                if j % 3 == 0:
                    np.testing.assert_array_equal(y.even, z.even)
                    np.testing.assert_array_equal(y.odd, z.odd)
                    self.assertEqual(y.stats, z.stats)
                    self.assertEqual(y.channel, z.channel)
            self.assertEqual(len({v.run.drive for v in all_jobs[i : i + 36]}), 12)

    def test_legacy_sequences_survive_interleaving(self):
        import numpy as np

        q = self.s
        p = next(q.select("past"))
        z = q.signals(p)
        b, s, x, half = q.cases.noise(p.run)
        np.testing.assert_array_equal(b, z.stats.bias)
        np.testing.assert_array_equal(x, z.even)
        np.testing.assert_array_equal(half, z.odd)
        self.assertEqual(s, z.stats.sigma)
        self.assertEqual(z.channel, q.Channel())
        self.assertAlmostEqual(z.stats.correlation, 0.0, delta=0.04)

    def test_fresh_seeds_and_independent_clusters(self):
        s = self.s
        used = set()
        for suite, size in (("fresh", 486), ("wild", 270)):
            rows = list(s.select(suite))
            self.assertEqual(size, len(rows))
            self.assertEqual(len(set(s.identity(j) for j in rows)), size)
            seeds = {c for j in rows for c in s.cases.seeds(j.run.case["seed"])}
            self.assertEqual(len(seeds), size)
            self.assertFalse(used & seeds)
            used.update(seeds)
            for i in range(0, size, 9):
                self.assertEqual(
                    len(set(j.run.case["cluster"] for j in rows[i : i + 9])), 1
                )
                self.assertEqual(
                    len(set(j.run.case["delta_g"] for j in rows[i : i + 9])), 1
                )
                self.assertEqual(
                    len(set(j.run.case["seed"] for j in rows[i : i + 9])), 3
                )
        previous = {
            c
            for t in s.cases.FAMILIES
            for r in s.cases.inputs(t)
            for c in s.cases.seeds(r.case["seed"])
        }
        self.assertFalse(previous & used)
        self.assertFalse({s.cases.FIT_SEED, 58096717} & used)

    def test_200hz_is_one_autocorrelated_stream(self):
        import numpy as np
        from dataclasses import replace

        q = self.s
        p = next(q.select("fresh"))
        r = p.run
        row = dict(r.case, noise_dps=0.35, rho=0.55, ramp=[0] * 3, bias=[0] * 3)
        sig = q.signals(replace(p, run=replace(r, case=row)))
        full = np.stack([sig.even, sig.odd], axis=1).reshape(-1, 3)
        for lag in [1, 2]:
            self.assertAlmostEqual(
                np.corrcoef(full[lag:].ravel(), full[:-lag].ravel())[0, 1],
                0.55**lag,
                delta=0.04,
            )
        self.assertAlmostEqual(sig.stats.correlation, 0.55, delta=0.04)
        self.assertAlmostEqual(sig.stats.sigma, 0.35, delta=0.02)
        self.assertEqual(sig.stats.lag_ticks, 1)
        self.assertEqual(q.signals(next(q.select("past"))).stats.lag_ticks, 2)

    def test_channel_validates_real_times(self):
        q = self.s
        for args in (
            (-1, 1, 0),
            (9, 1, 0),
            (3, 8, 0),
            (3, 0, 3),
            (False, 0, 0),
            (2, 2.5, 0),
        ):
            with self.assertRaises(ValueError):
                q.Channel(*args)
        a = q.Channel(4, 1, 1)
        for k in range(50):
            self.assertTrue(3 <= a.received(k) - 5 * k <= 5)
            self.assertEqual(a.ready(k), a.received(k) + 1)
            self.assertLess(a.ready(k), a.ready(k + 1))
        with self.assertRaises(ValueError):
            list(q.select("training"))

    def test_one_at_a_time_and_jitter(self):
        import numpy as np

        s = self.s
        for suite in ("bench", "timing", "frames"):
            group = list(s.select(suite))
            self.assertEqual(len(group) % 3, 0)
            self.assertEqual(len(group), len({s.identity(x) for x in group}))
        timings = list(s.select("timing"))
        self.assertTrue(any(x.jitter > 0 for x in timings))
        for x in timings:
            z = s.delivery(x)
            self.assertEqual(len(z), 1400)
            durations = z - 10 * np.arange(len(z))
            self.assertTrue((np.diff(z) > 0).all() and (durations >= 0).all())
            self.assertLessEqual(
                abs(durations - x.run.case["delay_ms"]).max(), x.jitter
            )
            np.testing.assert_array_equal(z, s.delivery(x))


if __name__ == "__main__":
    unittest.main()
