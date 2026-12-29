"""Independent review may reject an archive, never rescue an unsafe row."""

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("mujoco", "numpy")), "install lab dependencies"
)
class Review(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(find_spec("tools.stride_review"), "no independent reader")
        from tools import stride_review as sr

        self.s = sr

    def test_never_promote_short_or_unprotected(self):
        fn = self.s.result
        self.assertEqual(fn(4, 4, [], True), "complete")
        self.assertEqual(fn(12, 4, [], True), "short")
        self.assertEqual(fn(12, 0, [], True), "hold")
        self.assertEqual(fn(12, 12, [], False), "reference")
        self.assertEqual(fn(12, 12, ["slip"], False), "failed")
        self.assertEqual(fn(4, 4, ["unhandled_request"], True), "failed")
        self.assertEqual(fn(4, 0, ["hold_load"], True), "failed")
        for total, n, guard in [
            (4, 6, True),
            (12, 3, True),
            (12, 2, False),
            (12, False, True),
            (12, 12, 1),
        ]:
            with self.assertRaises(ValueError):
                fn(total, n, [], guard)

    def test_recheck_exact_transition_time(self):
        s = self.s

        def check(t, n, slot, goal, lag=6, d=6):
            sw = dict(
                planned_steps=n,
                trigger_ms=t,
                fork_ms=slot,
                tick_fork_ms=goal,
                switched=slot is not None,
                too_late=t is not None and slot is None,
            )
            return s.transition(
                dict(
                    switch=sw,
                    planned_fork_ms=slot,
                    first_float_goal_ms=slot,
                    first_float_applied_ms=slot + lag if slot else None,
                    first_changed_goal_ms=goal,
                    first_applied_ms=goal + lag if goal else None,
                    after_hold_min_N=2.0,
                ),
                12,
                d,
            )

        self.assertEqual(check(None, 12, None, None), [])
        self.assertEqual(check(4930, 4, 4950, 4990), [])
        self.assertEqual(check(5400, 6, 6260, 6300), [])
        self.assertEqual(check(500, 0, 520, 520), [])
        for row in [
            (4930, 4, 4950, 4990, 7),
            (4940, 4, 4950, 4990),
            (4940, 6, 6260, 6290),
            (4330, 6, 6260, 6300),
            (8860, 12, None, None),
            (8870, 12, None, None),
        ]:
            self.assertTrue(check(*row), row)

    def test_no_holds_in_previous_h(self):
        v = dict(
            switch=dict(
                trigger_ms=2290,
                planned_steps=2,
                switched=True,
                too_late=False,
                fork_ms=4350,
            ),
            planned_fork_ms=4350,
            first_float_goal_ms=4350,
            first_changed_goal_ms=4350,
            first_float_applied_ms=4353,
            first_applied_ms=4353,
        )
        self.assertEqual(self.s.transition(v, 4, 3), [])
        self.assertTrue(self.s.transition(dict(v, requested=4), 4, 3))

    def test_reject_manual_log_edit_and_missing_footer(self):
        sr = self.s
        with TemporaryDirectory() as temp:
            out = Path(temp) / "a"
            with sr.protocol.Log(out, dict(expected=1)) as writer:
                writer.append(dict(ok=True))
            self.assertEqual(sr.read_log(out)[1], [{"ok": True}])
            for name in ("manifest.json", "rows.jsonl", "complete.json"):
                path = out / name
                original = path.read_bytes()
                path.write_bytes(b"{}\n")
                with self.assertRaises(ValueError):
                    sr.read_log(out)
                path.write_bytes(original)
            (out / "complete.json").unlink()
            with self.assertRaises(ValueError):
                sr.read_log(out)

    def test_input_order_and_scope(self):
        s = self.s
        rows = s.protocol.select(["past", "load"], 1)
        ids = [s.protocol.identity(r) for r in rows]
        h = dict(
            families=["past", "load"],
            groups=1,
            expected=6,
            input_sha=sha256(s.protocol.pack(ids).encode()).hexdigest(),
        )
        self.assertEqual([i for i, r in s.inputs(h)], ["past"] * 3 + ["load"] * 3)
        for k, v in (
            ("expected", 3),
            ("families", ["load", "past"]),
            ("groups", 2),
            ("input_sha", ids[0]),
        ):
            with self.assertRaises(ValueError):
                s.inputs(dict(h, **{k: v}))

    def test_delay_metrics_exclude_unhandled_requests_and_track_movement(self):
        rows = [
            dict(
                outcome="failed",
                late=True,
                sat=1,
                errors=["unhandled_request"],
                req=9400,
                applied=None,
                after=3,
                move=82,
                planned=12,
            ),
            dict(
                outcome="short",
                late=False,
                sat=0,
                errors=[],
                req=4900,
                applied=4998,
                after=2,
                move=40,
                planned=4,
            ),
            dict(
                outcome="hold",
                late=False,
                sat=0,
                errors=[],
                req=510,
                applied=2525,
                after=0,
                move=2,
                planned=0,
            ),
        ]
        counts = self.s.statistics(rows)
        self.assertEqual(counts["responded"], 2)
        self.assertEqual(counts["max_wait_ms"], 2015)
        self.assertEqual(counts["max_later_steps"], 2)
        self.assertEqual(counts["max_later_xy_mm"], 40)
        self.assertEqual(counts["max_later_failed_xy_mm"], 82)
        self.assertEqual(counts["max_short_wait_ms"], 98)

    def test_paired_clusters_and_lost_successes(self):
        s = self.s
        rows = [
            dict(
                id=str(i),
                family="blind",
                terrain="level",
                cluster=i // 3,
                outcome="complete" if i < 3 else "failed",
            )
            for i in range(6)
        ]
        other = [
            dict(t, outcome="short" if i == 0 else "complete")
            for i, t in enumerate(rows)
        ]
        r = s.pair(rows, other)
        self.assertEqual((r["gained"], r["lost"], r["same_complete"]), (3, 1, 2))
        self.assertEqual((r["clusters"], r["cases"]), (2, 6))
        self.assertAlmostEqual(r["delta"], 2 / 6)
        self.assertLess(r["ci95"][0], 0)
        self.assertEqual(r, s.pair(rows, other))
        for y in [other[:-1], other[::-1], other + other[-1:]]:
            with self.assertRaises(ValueError):
                s.pair(rows, y)


if __name__ == "__main__":
    unittest.main()
