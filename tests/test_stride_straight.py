"""Frozen drift comparisons must not share fits or change the 84 step gate."""

from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(all(find_spec(d) for d in ("mujoco", "numpy")), "lab extras")
class Straight(unittest.TestCase):
    def setUp(self):
        from tools import distance_trial as t

        self.t = t
        self.d = t.d
        self.c = t.training

    def test_profiles_preserve_prefix_and_never_share_training_fingerprints(self):
        import numpy as np

        cmds = {
            "straight4": (
                "99e10116a7d18697c2fc463525f8b370bea759337f3daf84e5e052797ee2ca31",
                "171c64944ad7e072c025d4abac5bb4c18a77fbe475ac188d8644c66e1632cb2e",
            ),
            "straight6": (
                "ff8fe23e8c02a021a65073dcf1633005a96935bc7e045f5bed07cf76af9ef287",
                "f745c1dcef6fa774d86f6b2bcab0f4c9efe1df5de275c31a4d1bdc88e0c4b94e",
            ),
        }
        d, t, c = self.d, self.t, self.c
        stamps = set()
        for profile, keys in cmds.items():
            for steps, key in zip((12, 84), keys):
                a = d.reference(steps, profile)
                self.assertEqual(c.digest(a), key)
                np.testing.assert_array_equal(a[:757], d.reference(steps)[:757])
                for gain in range(1, 4):
                    copy = a.copy()
                    for k in range(t.h.cycles(steps)):
                        d.adjust(copy, 757 + 131 * k, gain)
                    self.assertTrue(d.within_limits(copy))
                raw = d.reference(steps, profile, settling=False)
                first = np.flatnonzero((raw != a).any(axis=1))[0]
                self.assertGreater(first, 757 + 131 * (t.h.cycles(steps) - 1))
            head = t.manifest("demo", 84, profile, 2)
            stamps.add(head["calibration"])
            t.compatible(head, t.manifest("demo", 84, "corrected", 2))
            self.assertNotEqual(head["calibration"], c.OBS)
            self.assertFalse(head["protective_return"])
            with self.assertRaises(ValueError):
                t.process(t.jobs("demo")[0], 84, profile, None)
        self.assertEqual(len(stamps), 2)
        with self.assertRaises(ValueError):
            d.reference(84, "truth")
        with self.assertRaises(ValueError):
            c.verify(None, None, None, profile="absent")
        with self.assertRaises(ValueError):
            d.simulate(t.jobs("demo")[0], 12, profile="straight4", settling=False)

    @unittest.skipUnless(
        os.environ.get("MICRODUCK_NATIVE_PARITY") == "1", "native opt-in"
    )
    def test_only_repeating_cycles_train_the_estimator(self):
        c, t = self.c, self.t
        job = c.design()[0]
        for mode, key in (
            (
                "straight4",
                "08502059be84b912773a6b656fda8928e4e564fcf6ff8f5fc272e3684b0220c4",
            ),
            (
                "straight6",
                "e31b21d3fd84c520eb3781dbf6d2eb9775ab8dd0b810a1ea0d24a52b8722894a",
            ),
        ):
            rec, seg = c.run(job, profile=mode)
            self.assertEqual(c.digest(seg), key)
            import numpy as np

            model = t.h.fit(seg[None], np.asarray([rec["gains"]]))
            j = t.jobs("demo")[0]
            row = t.process(j, 12, mode, model)
            t.check(row, j, 12, mode)
            with self.assertRaises(ValueError):
                t.check(row, j, 12, "corrected")
