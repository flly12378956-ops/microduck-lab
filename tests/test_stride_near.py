"""Checks for the targeted sensitivity experiment around seven known inputs."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(
    all(find_spec(k) for k in ("numpy", "mujoco")), "install lab dependencies"
)
class NearTests(unittest.TestCase):
    def test_perturbed_inputs_are_paired_and_all_included(self):
        from tools import distance_near as near

        parents = {key: near.exp.jobs(key[0])[key[1] - 1] for key in near.PARENTS}
        data = list(near.samples())
        self.assertEqual(len(data), 168)
        self.assertEqual(len(parents), 7)
        self.assertEqual(sum(meta["redraw"] for meta, _ in data), 84)
        for index in range(0, len(data), 2):
            a, first = data[index]
            b, other = data[index + 1]
            self.assertEqual(first.run.row, index + 1)
            self.assertEqual(other.run.row, index + 2)
            self.assertEqual(first.run.case, other.run.case)
            self.assertEqual(first.channel, other.channel)
            self.assertEqual(a, dict(b, scale=1.0))
            self.assertEqual(first.run.drive.torque_scale, 1.0)
            self.assertEqual(other.run.drive.torque_scale, 0.9)
            previous = parents[(a["family"], a["parent"])]
            self.assertEqual(
                near.exp.base.delays(previous)[0], near.exp.base.delays(first)[0]
            )
            prior, now = previous.run.case, first.run.case
            self.assertEqual(prior["terrain"], now["terrain"])
            self.assertEqual(prior["seed"] != now["seed"], a["redraw"])
            self.assertNotEqual(prior["trunk_shift_mm"], now["trunk_shift_mm"])
            self.assertLessEqual(abs(prior["delta_g"] - now["delta_g"]), a["radius"])
            self.assertLessEqual(abs(prior["mu"] - now["mu"]), 0.001 * a["radius"])
        head = near.manifest(1)
        self.assertIs(head["independent"], False)
        self.assertIs(head["hardware_output"], False)
        self.assertIs(head["authorizes_motion"], False)
        self.assertEqual(head["expected"], len(data))

    def test_matching_totals_do_not_hide_lost_passes(self):
        from tools import distance_near as near

        good = dict(ok=True, clipped=False)
        bad = dict(ok=False, clipped=True)
        scored = near.aggregate([
            dict(
                row=7, changed=True, anchored=good, response=good, selective=good,
                taper=bad,
            ),
            dict(
                row=8, changed=True, anchored=bad, response=bad, selective=bad,
                taper=good,
            ),
            dict(
                row=9, changed=False, anchored=good, response=bad, selective=bad,
                taper=bad,
            ),
        ])
        self.assertEqual(scored["inputs"], 3)
        self.assertEqual(scored["changed"], 2)
        self.assertEqual(scored["passed"]["taper"], scored["passed"]["response"])
        self.assertEqual(scored["gained"]["response"], [8])
        self.assertEqual(scored["lost"]["response"], [7])
        self.assertEqual(scored["lost"]["anchored"], [7, 9])


if __name__ == "__main__":
    unittest.main()
