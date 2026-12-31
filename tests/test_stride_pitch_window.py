"""Check pitch-window return paths, calibration isolation and score parity."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "mujoco")), "lab dependencies")
class PitchWindow(unittest.TestCase):
    def test_all_branches_and_both_deadlines(self):
        import numpy as np
        from sim import stride_pitch_window as curr, stride_takeoff as old
        from sim import plant, stride_plans as plans

        a, b = old.full(), curr.full()
        self.assertEqual(
            plans.digest(a),
            "9d48c17601996f1bbcece5176fbc220e6f7fe63a500be6fce6a2260803b0fa00",
        )
        self.assertEqual(
            plans.digest(b),
            "13b44e98fd495ca734b24a0cfc335a0e0c4b2633b0d5f85e39979c970a268b42",
        )
        delta = np.rint((b - a) / plant.TICK)
        self.assertEqual(np.flatnonzero(delta.any(0)).tolist(), [2, 7])
        np.testing.assert_array_equal(delta[:, 2], delta[:, 7])
        np.testing.assert_array_equal(np.flatnonzero(delta[:, 2]), np.arange(304, 633))
        self.assertEqual((delta.min(), delta.max()), (0, 5))
        self.assertFalse(b.flags.writeable)
        seen = set()
        for k in range(1400):
            n, prev = old.choice(k)
            steps, new = curr.choice(k)
            self.assertEqual(n, steps)
            if prev is None:
                self.assertIsNone(new)
                continue
            if n == 0:
                self.assertIs(prev, new)
            self.assertEqual(plans.first(prev, a), plans.first(new, b))
            if id(prev) not in seen:
                seen.add(id(prev))
                self.assertIs(plans.check(new), new)
                np.testing.assert_allclose(
                    (new - prev) / plant.TICK, delta if n else 0, atol=1e-10
                )
        self.assertEqual(len(seen), 12)
        for bad in (1.25, False, -1, 1400):
            with self.assertRaises(ValueError):
                curr.choice(bad)

    def test_guard_has_the_same_decisions(self):
        from sim import stride_pitch_window as curr, stride_takeoff as old

        for name in ("ingest", "_gates", "_trip", "status", "_combine"):
            self.assertIs(getattr(curr.M30, name), getattr(old.M29, name))

    def test_fit_rejects_wrong_sets_and_reordered_ids(self):
        from tools import pitch_fit as fit
        import numpy as np

        a = np.zeros((2, 2800, 3))
        ids = np.array([1, 2])
        self.assertNotEqual(
            fit.signature("basic", ids, a), fit.signature("broad", ids, a)
        )
        for bad in (ids[::-1], ids.astype(float), np.array([2, 2]), np.array([2, 703])):
            with self.assertRaises(ValueError):
                fit.signature("basic", bad, a)
        with self.assertRaises(ValueError):
            fit.signature("eval", ids, a)
        a[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit.signature("basic", ids, a)
        from tools import takeoff_trial as t

        with self.assertRaises(ValueError):
            fit.sample(t.panel("examples")[0].run)

    def test_new_inputs_are_matched_without_seed_reuse(self):
        from sim import stride_pitch_cases as case, stride_stream as stream
        from tools import takeoff_trial as old, stride_reserve

        data = case.jobs()
        self.assertEqual(len(data), 648)
        self.assertEqual(len(set(map(stream.identity, data))), 648)
        self.assertEqual(len({r.run.case["cluster"] for r in data}), 54)
        self.assertEqual(len({r.run.case["seed"] for r in data}), 108)
        seen = {
            x.run.case["seed"]
            for name in ("fresh", "reserve", "challenge")
            for x in old.panel(name)
        }
        self.assertFalse(seen & {x.run.case["seed"] for x in data})
        for a, b in zip(data[::2], data[1::2], strict=True):
            self.assertEqual(
                (a.run.case, a.channel, a.jitter), (b.run.case, b.channel, b.jitter)
            )
            self.assertNotEqual(a.run.drive, b.run.drive)
            self.assertLessEqual(a.channel.ready(863), 4330)
        self.assertEqual(stride_reserve.signature(data), case.FINGERPRINT)

    def test_score_refuses_tampering_and_fake_completion(self):
        import copy
        from tools import pitch_trial as trial

        row = dict(
            arm="m30",
            outcome="complete",
            planned=12,
            dist=[21.0] * 12,
            intervals=[651] * 11,
            twist=0.47,
            slip=1.96,
            sat=0,
            errors=[],
            req=None,
            hardware_output=False,
            first_sat=None,
            physical=dict(
                sides="RL" * 6,
                saturation_substeps=0,
                samples=1400,
                warnings=0,
                stop_s=None,
                rest_tail=dict(quiet_diagnostic=True),
                duration_reasons=[],
            ),
        )
        trial.verify_arm("m30", row)
        for field, value in (
            ("arm", "m29"),
            ("sat", 1),
            ("first_sat", 4990),
            ("req", 4330),
            ("errors", ["slip"]),
            ("planned", 2),
            ("twist", 0.5000001),
            ("slip", 2.0000001),
            ("dist", [19.999999] * 12),
            ("dist", [float("nan")] * 12),
            ("intervals", [701] * 11),
            ("hardware_output", True),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    trial.verify_arm("m30", dict(row, **{field: value}))
        for field, value in (
            ("warnings", 1),
            ("samples", 1399),
            ("sides", "LR" * 6),
            ("duration_reasons", ["twist"]),
            ("rest_tail", dict(quiet_diagnostic=False)),
        ):
            v = copy.deepcopy(row)
            v["physical"][field] = value
            with self.assertRaises(ValueError):
                trial.verify_arm("m30", v)
        with self.assertRaises(ValueError):
            trial.panel("typo")

    def test_preselected_cases_cover_sag_and_a_new_regression(self):
        from tools import pitch_trial as trial
        from sim import stride_stream as stream

        ref = trial.panel("development")
        panel = trial.panel("saturation")
        self.assertEqual(len(panel), 15)
        self.assertIn(stream.identity(ref[598]), set(map(stream.identity, panel)))
        self.assertTrue(all(j.run.drive.voltage_scale == 0.94 for j in panel))
        self.assertEqual(len(trial.panel("blind")), 648)
