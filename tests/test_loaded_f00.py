"""Optional offline regression tests for the public F00 sensitivity study."""

import contextlib
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "mujoco"))
if AVAILABLE:
    import numpy as np
    from tools import check_loaded_f00 as loaded


@unittest.skipUnless(AVAILABLE, "optional numpy and mujoco required")
class LoadedF00(unittest.TestCase):
    def test_shift_is_trunk_local_and_preserves_links(self):
        before = loaded.BASE_MODEL()
        after = loaded.inertial_variant(0, [1, 0, 0])
        self.assertAlmostEqual(loaded.BASE_MASS_G, 2824.214718267, places=5)
        self.assertEqual(len(list(loaded.variants())), 43)
        self.assertEqual(len(set(k for k, _, _ in loaded.variants())), 43)
        np.testing.assert_array_equal(after.body_mass, before.body_mass)
        np.testing.assert_array_equal(after.body_inertia, before.body_inertia)
        shift = loaded.initial(after)[1] - loaded.initial(before)[1]
        np.testing.assert_allclose(
            shift,
            [float(before.body("trunk").mass[0]) / before.body_mass.sum(), 0, 0],
            atol=1e-9,
        )

    def test_mass_is_assigned_only_to_trunk(self):
        base = loaded.BASE_MODEL()
        heavier = loaded.inertial_variant(20, [0, 0, 0])
        self.assertAlmostEqual(
            float(heavier.body_mass.sum() - base.body_mass.sum()), 0.020
        )
        self.assertAlmostEqual(
            float(heavier.body_subtreemass[1] - base.body_subtreemass[1]), 0.020
        )
        np.testing.assert_array_equal(heavier.body_mass[2:], base.body_mass[2:])
        np.testing.assert_array_equal(heavier.body_ipos, base.body_ipos)
        np.testing.assert_allclose(
            heavier.body_inertia[1] / base.body_inertia[1],
            heavier.body_mass[1] / base.body_mass[1],
        )

    def test_invalid_hypothesis_or_case_args(self):
        for delta, shift in [
            (float("nan"), [0, 0, 0]),
            (2000, [0, 0, 0]),
            (0, [0, 1]),
            (0, [float("nan"), 0, 0]),
            (0, [0, 0, 31]),
        ]:
            with self.assertRaises(ValueError):
                loaded.inertial_variant(delta, shift)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new"
            for args in [
                ["--matrix", "--mass-g", "2900"],
                ["--mass-g", "nan"],
                ["--mass-g", "0"],
                ["--mass-g", "4001"],
                ["--stop-window", "--compare"],
                ["--workers", "0"],
            ]:
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    loaded.main(["--out", str(out), *args])
                self.assertFalse(out.exists())
            with self.assertRaises(FileExistsError):
                loaded.main(["--out", tmp])

    def test_short_plan_has_a_cutoff_not_arbitrary_stopping(self):
        m = loaded.BASE_MODEL()
        for request, expected in ((4330, True), (4340, False)):
            p = loaded.HypotheticalRequest(m, request)
            self.assertEqual(p.fork, 435)
            nominal = loaded.plant.targets(m, "level")
            for k in range(436):
                result = p.tick(k, np.zeros(3), nominal[k])
            self.assertEqual(p.branch, expected)
            np.testing.assert_array_equal(
                result, (p.short if expected else nominal)[435]
            )
        with self.assertRaises(ValueError):
            loaded.HypotheticalRequest(m, 4335)

    def test_plus_twenty_grams_can_fail_while_still_walking_four_steps(self):
        m = loaded.inertial_variant(20, [0, 0, 0])
        guard = loaded.BranchGuard(m, loaded.stock_gyro(), trim=True)
        with loaded.patch.object(loaded.plant, "model", lambda: m):
            result = loaded.plant.run(feedback=guard)
        row = loaded.describe(result, guard, m)
        self.assertFalse(row["checks_pass"])
        self.assertEqual(row["failed"], ["no_saturation"])
        self.assertEqual(row["sides"], "RLRL")
        self.assertGreater(row["saturation_substeps"], 0)
        self.assertGreaterEqual(min(row["steps_mm"]), 20)
        self.assertLessEqual(max(row["intervals_ms"]), 700)
        self.assertIsNone(row["stop_s"])
        self.assertIs(loaded.plant.model, loaded.BASE_MODEL)
        json.dumps(row, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
