"""The offline fusion variant changes only the first-transfer gyro prediction."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(x) for x in ("numpy", "mujoco")), "install lab dependencies"
)
class FirstTransferFusion(unittest.TestCase):
    def test_m20_guards_and_return_tables_are_inherited(self):
        from sim import stride_brake as brake, stride_fusion as fusion

        for method in (
            "__init__",
            "ingest",
            "decide",
            "_gates",
            "_trip",
            "_choice",
            "status",
        ):
            self.assertIs(getattr(fusion.M20F, method), getattr(brake.M20, method))
        obj = object.__new__(fusion.M20F)
        for k in range(1400):
            n, table = obj._choice(k)
            expected_n, expected_table = brake.choice(k)
            self.assertEqual(n, expected_n)
            self.assertIs(table, expected_table)

    def test_weights_and_unmodified_predictions(self):
        import numpy as np
        from sim import stride_brake as brake, stride_fusion as fusion
        from sim import stride_opening as opening

        self.assertEqual(
            (fusion.FIRST, fusion.END, fusion.COMPANION, fusion.LOCAL),
            (389, 397, (0.8, 0.2, 0.2), (0.3, 0.0, 0.5)),
        )
        self.assertGreater(fusion.FIRST, opening.LAST_ALERT)
        # The carry at END precedes the 80-sample history inspected at tick 493.
        self.assertLess(fusion.END, 493 - 80)
        ticks = []
        a, b, c = np.array([[4.0, 1.0, 3.0], [2.0, 7.0, 9.0], [8.0, 5.0, 1.0]])

        class Prior:
            def estimate(self, k):
                ticks.append(k)
                return c

        obj = object.__new__(fusion.M20F)
        obj.pattern = Prior()
        for k in range(1400):
            ticks.clear()
            prediction = obj._combine(k, a, b)
            seen = ticks.copy()
            ticks.clear()
            parent = brake.M20._combine(obj, k, a, b)
            self.assertEqual(ticks, seen)
            if 389 <= k <= 396:
                self.assertEqual(seen, [k])
                self.assertEqual(prediction[0], parent[0])
                np.testing.assert_allclose(
                    prediction, [4.08, 2.2, 2.6], atol=1e-14, rtol=0
                )
            else:
                np.testing.assert_array_equal(prediction, parent)

    def test_received_streak_controls_the_return(self):
        import numpy as np
        from sim import stride_controller as ctrl, stride_assist as assist
        from sim import stride_dispatch as dispatch, stride_local as local
        from sim import stride_stream as stream, stride_brake as brake
        from sim import stride_fusion as fusion

        x = np.zeros((2, 2800, 3))
        fit = ctrl.library(x, window=3)
        assessor = assist.fit(x[:, : assist.N], np.zeros((2, 2)))
        prior = local.templates(x)
        forward = local.fit_forward(x[:, : local.FORWARD_N], np.zeros(2))
        stats = stream.Stationary((0, 0, 0), 0.0, 0.0, 1)
        for event, lag, alert, count in (
            (393, 0, 393, 2),
            (521, 0, 521, 4),
            (565, 5, 566, 6),
        ):
            guard = fusion.M20F(
                fit,
                stats,
                second=fit.fitted,
                assessor=assessor,
                prior=prior,
                forward=forward,
            )
            queue = dispatch.Queue(guard, stream.Channel(receive_ms=lag))
            commands = []
            for k in range(1400):
                gyro = (3, 0, 0) if event - 4 <= k <= event else (0, 0, 0)
                commands.append(queue.tick(k, gyro, None))
                queue.observe_half(k, (0, 0, 0))
                if k < alert:
                    self.assertIsNone(queue.status()["trigger_ms"])
            queue.finish()
            record = queue.status()
            self.assertEqual(
                (record["evidence_ms"], record["trigger_ms"], record["planned_steps"]),
                (10 * event, 10 * alert, count),
            )
            np.testing.assert_array_equal(commands, brake.choice(alert)[1])


if __name__ == "__main__":
    unittest.main()
