"""Fixed matched experiments for the synthetic camera and gait trials."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(m) for m in ("mujoco", "cv2", "numpy")), "install lab dependencies"
)
class Matrix(unittest.TestCase):
    def setUp(self):
        from tools import vision_stride_trial as t

        self.t = t

    def test_matching_uses_a_shared_scene_not_the_control_output(self):
        t = self.t
        p = t.matrix("paired")
        b = t.matrix("challenge")
        self.assertEqual(len(p), 360)
        self.assertEqual(len(p), len(b))
        self.assertEqual(len(set(p)), 360)
        self.assertTrue({i.seed for i in p}.isdisjoint({i.seed for i in b}))
        self.assertEqual({i.scan_period for i in b}, {50})
        self.assertEqual({i.scan_period for i in p}, {20})
        self.assertEqual({i.surface for i in p}, {0, 1, 2})
        self.assertTrue(all(i.method == "reactive" for i in t.matrix("demo")))
        for idx in range(0, len(p), 4):
            group = p[idx : idx + 4]
            self.assertEqual({i.method for i in group}, set(t.METHODS))
            self.assertEqual(len({i.key() for i in group}), 1)
        with self.assertRaises(ValueError):
            t.matrix("retune")

    def test_a_wrong_early_stop_is_not_a_success(self):
        t = self.t
        i = next(i for i in t.matrix("paired") if i.name == "crossing")

        def check(result, reason, request, issues=()):
            return t.grade(
                i,
                dict(
                    perception=dict(veto=reason, request_ms=request),
                    outcome=result,
                    replay=dict(issues=issues),
                ),
            )

        self.assertEqual(check("short", "clearance", 5320), [])
        self.assertIn("wrong_trigger", check("short", "off_axis", 3040))
        self.assertIn("wrong_time", check("short", "clearance", 5290))
        self.assertIn("wrong_response", check("complete", "clearance", 5320))
        self.assertIn("saturation", check("failed", "clearance", 5320, ["saturation"]))

    def test_only_scene_specific_denial_is_expected(self):
        t = self.t
        for i in t.matrix("paired")[:60:4]:
            r = dict(
                perception=dict(veto="preflight", request_ms=None),
                outcome="denied",
                replay=None,
            )
            self.assertEqual(t.grade(i, r) == [], i.name == "camera_only")
            r["perception"]["veto"] = "clearance"
            self.assertEqual(t.grade(i, r) == [], i.name == "low_box")

    def test_missing_one_slow_scan_changes_the_expected_reaction(self):
        for suite, action, why, stamp in [
            ("paired", "complete", None, None),
            ("challenge", "short", "scan_stale", 5360),
        ]:
            i = next(i for i in self.t.matrix(suite) if i.name == "missed_scan")
            r = dict(
                perception=dict(veto=why, request_ms=stamp),
                outcome=action,
                replay=dict(issues=[]),
            )
            self.assertEqual(self.t.grade(i, r), [])
            r["outcome"] = "denied"
            self.assertTrue(self.t.grade(i, r))

    def test_input_stamps_and_sources_are_bound(self):
        t = self.t
        m = t.manifest("paired", 1)
        self.assertEqual(m["expected"], 360)
        self.assertNotEqual(m["input_sha"], t.manifest("challenge", 1)["input_sha"])
        for name in (
            "vision/marker.py",
            "vision/tag_watch.py",
            "sim/sightline.py",
            "sim/stride_interrupt.py",
            "sim/stride_look.py",
            "vision/inertial_view.py",
            "sim/stride_brake.py",
        ):
            self.assertRegex(m["sources"][name], r"^[0-9a-f]{64}$")
        with self.assertRaises(ValueError):
            t.manifest("paired", True)
        self.assertFalse(m["hardware_output"])


if __name__ == "__main__":
    unittest.main()
