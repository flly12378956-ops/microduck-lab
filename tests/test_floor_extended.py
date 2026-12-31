"""A later decision is useful only if it gives a physical branch in time."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(p) for p in ("numpy", "mujoco", "cv2")), "lab dependencies"
)
class Cutoffs(unittest.TestCase):
    def test_extended_includes_every_deadline_once(self):
        from sim import floor_return as f, stride_interrupt as u, stride_plans as p

        rows = list(f.windows(extended=True))
        self.assertEqual(
            [(a, b, n) for a, b, n, _ in rows[-3:]],
            [(9590, 10430, 11), (10440, 10640, 11), (10650, 13990, 12)],
        )
        self.assertNotEqual(p.digest(rows[-3][3]), p.digest(rows[-2][3]))
        self.assertEqual(
            [k for a, b, n, _ in rows for k in range(a, b + 1, 10)],
            list(range(0, 14000, 10)),
        )
        for lo, hi, n, table in rows:
            for k in range(lo, hi + 1, 10):
                planned, ts = u.choice(k // 10)
                self.assertEqual(n, planned)
                if n < 12:
                    self.assertIs(ts, table)
            if n < 12:
                self.assertGreaterEqual(p.first(table, u.full())[0], hi + 20)
        self.assertEqual(len(list(f.windows())), 11)
        with self.assertRaises(ValueError):
            list(f.windows(extended=1))

    def test_timer_keeps_actual_alarm_at_deadline(self):
        from tools import floor_compare as c

        self.assertEqual(
            c.deadline(dict(started=True, request_ms=None, fault=None), 10640),
            dict(started=True, fault="deadline", request_ms=10640),
        )
        for started, when in [
            (False, None),
            (True, 10430),
            (True, 10640),
            (True, 10650),
        ]:
            view = dict(started=started, request_ms=when, fault="floor_close")
            timed = c.deadline(view, 10640)
            if when == 10650:
                self.assertEqual(timed["fault"], "deadline")
                self.assertEqual(timed["request_ms"], 10640)
            else:
                self.assertEqual(timed, view)
            self.assertEqual(view["fault"], "floor_close")

    def test_labels_do_not_hide_the_cost_of_prior_restraint(self):
        from tools import floor_compare as c

        rows = [
            {"case": "clear", "r": dict(planned=n, issues=issues, outcome=action)}
            for n, issues, action in [
                (12, [], "complete"),
                (11, [], "short"),
                (12, ["late", "front_screen"], "failed"),
                (None, [], "denied"),
            ]
        ]
        a = c.summary(rows, ("r",))["r"]
        self.assertEqual(a["total"], 4)
        self.assertEqual(a["failures"], {"front_screen": 1, "late": 1})
        self.assertEqual(
            a["responses"], {"complete": 1, "short": 1, "failed": 1, "denied": 1}
        )
        self.assertEqual(a["clear_steps"], [12, 11, 12, None])
