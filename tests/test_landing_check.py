"""Offline checks for the two follow-up simulations. No device access."""

import copy
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from tools import step_review as v

READY = all(find_spec(n) is not None for n in ("numpy", "mujoco"))
if READY:
    import numpy as np
    from tools import landing_check as ankle, landing_review as review, last_window as w


class PublishedRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.published, _ = v.embedded(
            (v.ROOT / "docs/landing.html").read_text(encoding="utf8")
        )

    def test_count_unique_inputs_and_preserve_failures(self):
        groups = self.published["groups"]
        self.assertEqual(len({(g["suite"], g["row"]) for g in groups}), 426)
        self.assertEqual(
            sum(sum(t is not None for t in g["hashes"]) * 3 for g in groups), 2313
        )
        self.assertTrue(all(len(g["surfaces"]) == 3 for g in groups))

        def summary(tag, index):
            data = [g["surfaces"][index] for g in groups if g["suite"] == tag]
            scores = [s[3] if s[4] == "=" else s[4] for s in data]
            return tuple(
                sum(s["ok"] and s["planned"] == n for s in scores) for n in [4, 3, 2]
            ) + (sum(not s["ok"] for s in scores),)

        self.assertEqual(summary("cross", 0), (16, 28, 37, 0))
        self.assertEqual(summary("cross", 1), (0, 44, 37, 0))
        self.assertEqual(summary("cross", 2), (0, 1, 80, 0))
        self.assertEqual(summary("new", 0), (11, 15, 46, 0))
        self.assertEqual(summary("blind", 0), (10, 9, 29, 0))
        for i in range(3):
            self.assertEqual(summary("mass", i), (0, 0, 10, 14))

    def test_recovery_and_conservatism_are_separate(self):
        table = {
            (g["suite"], g["row"]): g["surfaces"][0] for g in self.published["groups"]
        }
        for key in [("new", 1), ("cross", 139)]:
            _, _, _, b, c, active, excess = table[key]
            self.assertTrue(active and excess > 0.4 and b["late"] and c["ok"])
            self.assertEqual(
                (b["after"], c["after"], c["req"], c["sides"]), (1, 0, 5400, "RLR")
            )
            self.assertLess(c["move"], b["move"])
        for number in (172, 190):
            row = table["cross", number]
            self.assertTrue(row[3]["four"] and row[5] and not row[4]["four"])
        for number in (10, 82):
            row = table["blind", number]
            self.assertEqual(row[2]["req"], 5930)
            self.assertEqual(row[0], 5640)
            self.assertTrue(row[3]["four"])
        self.assertEqual(table["mass", 64][3]["sat"], 853)

    @unittest.skipUnless(READY, "optional numpy and mujoco required")
    def test_compare_rejects_modifications_and_allows_subset(self):
        subset = copy.deepcopy(self.published)
        row = next(d for d in subset["groups"] if d["suite"] == "new" and d["row"] == 1)
        subset["groups"] = [row]
        row["hashes"][0] = None
        for s in row["surfaces"]:
            s[:3] = [None, None, None]
        review.compare(subset, self.published)
        row["surfaces"][0][3]["late"] = False
        with self.assertRaises(ValueError):
            review.compare(subset, self.published)


@unittest.skipUnless(READY, "optional numpy and mujoco required")
class DecisionTests(unittest.TestCase):
    def test_limits_and_recovery_prefix(self):
        self.assertEqual(w.g.EXTRA_FORK, 542)
        self.assertEqual(ankle.FIRST, 564)
        self.assertEqual((w.DECISION, w.LIMIT), (540, 0.40))
        w.check_profiles()

    def test_distinct_seeds_and_nine_pulse_settings_per_delay(self):
        samples = list(w.independent())
        self.assertEqual(len(samples), 243)
        old_seeds = {
            c["seed"]
            for name in ["new", "all", "mass"]
            for _, _, c in ankle.tests(name)
        }
        seeds = set()
        for delay in range(9):
            rows = [
                c
                for _, _, c in samples
                if c["delay_ms"] == delay and c["terrain"] == "pulse"
            ]
            self.assertEqual(len(rows), 9)
            self.assertEqual(
                len({(c["pulse_mu"], c["pulse_shift_ms"]) for c in rows}), 9
            )
            self.assertEqual(
                [sum(c["group"] == k for c in rows) for k in ("mass", "axis", "both")],
                [3, 3, 3],
            )
            seeds.update(c["seed"] for c in rows)
        self.assertEqual(len(seeds), 81)
        self.assertFalse(old_seeds & seeds)

    def test_extra_decision_uses_past_only_and_preserves_existing_alarm(self):
        for warn, alarm, old, expected in [
            (2700, None, 1.0, True),
            (None, None, 1.0, False),
            (2700, 5400, 1.0, False),
            (2700, None, 0.0, False),
            (5400, None, 1.0, False),
        ]:
            ref = SimpleNamespace(history=np.full((80, 3), old), noise=0)
            state = dict(baseline_first_ms=warn, trigger_ms=None, planned_steps=4)

            def tick(idx, gyro, nominal):
                ref.history[:] = gyro
                if alarm:
                    state.update(trigger_ms=alarm, planned_steps=3)
                return np.zeros(10)

            stub = SimpleNamespace(
                status=lambda: dict(state),
                tick=tick,
                inner=ref,
                plans={542: np.ones((600, 10))},
            )
            monitor = w.LastWindow(stub)
            r = monitor.tick(540, 1.0 - old, None)
            self.assertEqual(monitor.extra, expected)
            self.assertTrue(np.all(r == int(expected)))
            if alarm:
                self.assertEqual(monitor.status(), state)

    def test_metadata_and_gate_validation(self):
        low = dict(advisory=200, req=None)
        same = dict(before={}, after={}, active=False, excess=0.4)
        self.assertEqual(review.check_window(same, low, {}, 1), (False, 0.4))
        for modified in (
            dict(excess=0.401),
            dict(excess=None),
            dict(excess=float("nan")),
            dict(active=True),
            dict(after={"changed": True}),
        ):
            with self.assertRaises(ValueError):
                review.check_window({**same, **modified}, low, {}, 1)

    def test_triple_detects_changed_noise_or_history(self):
        row = dict(noise_sha="x", signatures=["left", "right"])
        ankle.verify_triple([row, row, row])
        for change in [dict(noise_sha="other"), dict(signatures=["left", "different"])]:
            with self.assertRaises(ValueError):
                ankle.verify_triple([row, {**row, **change}, row])


if __name__ == "__main__":
    unittest.main()
