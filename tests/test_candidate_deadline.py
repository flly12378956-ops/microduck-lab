"""Extra late branch and maximum possible depth at a fixed trunk origin."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco", "cv2")), "offline exercise packages"
)
class Deadline(unittest.TestCase):
    def test_only_three_receiver_ticks_change_and_the_patch_is_scoped(self):
        from tools import candidate_deadline as ext
        from sim import stride_interrupt as old, stride_plans as plans

        original = old.choice
        self.assertEqual(plans.first(ext.extra(), old.full()), (10690, 10690))
        self.assertFalse(ext.extra().flags.writeable)
        self.assertEqual(
            plans.digest(ext.extra()),
            "9ff681f42428391272eebfc0d873c9fdb2b0163ae2b34bc107b3894563c5f4a0",
        )
        with self.assertRaisesRegex(RuntimeError, "end test"):
            with ext.single_process_trial():
                for k in range(1400):
                    before, a = original(k)
                    after, b = old.choice(k)
                    if 1065 <= k <= 1067:
                        self.assertIsNone(a)
                        self.assertEqual((before, after), (12, 11))
                        self.assertIs(b, ext.extra())
                    else:
                        self.assertEqual(before, after)
                        self.assertIs(b, a)
                for v in (1066.0, True, -1, 1400, None):
                    with self.assertRaises(ValueError):
                        old.choice(v)
                raise RuntimeError("end test")
        self.assertIs(old.choice, original)

    def test_two_extensions_preserve_old_and_earlier_options(self):
        from tools import candidate_deadline as ext
        from sim import stride_interrupt as old, stride_plans as plans

        original = old.choice
        self.assertEqual(plans.first(ext.latest(), old.full()), (10720, 10720))
        self.assertFalse(ext.latest().flags.writeable)
        self.assertEqual(
            plans.digest(ext.latest()),
            "35aa77db796505292853bde95e59fbeba0ae37b73f666d661ac324a6b6fdb907",
        )
        with ext.single_process_trial(extended=True):
            for k in range(1400):
                n, candidate = old.choice(k)
                if 1065 <= k <= 1070:
                    self.assertIsNone(original(k)[1])
                    self.assertEqual(n, 11)
                    self.assertIs(candidate, ext.extra() if k <= 1067 else ext.latest())
                    self.assertGreaterEqual(
                        plans.first(candidate, old.full())[0] - 10 * k, 20
                    )
                else:
                    self.assertEqual(n, original(k)[0])
                    self.assertIs(candidate, original(k)[1])
                self.assertIs(old.choice(k, rear=True)[1], original(k, rear=True)[1])
        self.assertIs(old.choice, original)

    def test_preview_exclusion_does_not_grant_an_action(self):
        from tools import candidate_deadline as ext

        self.assertTrue(ext.excludes("follow_person", 1.08))
        self.assertFalse(ext.excludes("follow_person", 1.09))
        self.assertFalse(ext.excludes("follow_person", None))
        self.assertFalse(ext.excludes("approach_parcel", 1.05))

    def test_late_box_arrivals_include_sensor_phase_and_transport(self):
        from tools import candidate_deadline as ext

        for suite, expected in [("development", 0), ("audit", 1)]:
            late = [src for _, _, src in ext.focus(suite) if src.name == "late_box"]
            self.assertEqual(len(late), 3 if suite == "development" else 9)
            self.assertTrue(all(src.onset == 10650 for src in late))
            self.assertEqual(
                sum(10660 + src.floor_ms <= 10670 for src in late), expected
            )

    def test_only_orientation_cannot_exceed_the_distance_bound(self):
        import numpy as np
        from tools import candidate_deadline as ext
        from sim import candidate_scene as scene

        origin = np.array([0.0, 0.0, 0.2])
        target = origin + [0.4, 0.3, 0]
        best = ext.ceiling(target, origin)
        self.assertAlmostEqual(best, 500 - 1000 * scene.OFFSET[0])
        self.assertLess(best, 450)
        self.assertAlmostEqual(
            ext.ceiling(target, origin - (target - origin) * ((450 - best) / 500)),
            450,
        )
