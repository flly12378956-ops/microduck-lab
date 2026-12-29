"""R2 fixed-head inertial hypotheses. Offline checks with no device access."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

READY = all(find_spec(name) is not None for name in ("numpy", "mujoco"))
if READY:
    import mujoco as mj
    import numpy as np

    from sim import plant, r2_inertia
    from tools import check_loaded_f00 as loaded


@unittest.skipUnless(READY, "install the optional simulation dependencies")
class R2Inertia(unittest.TestCase):
    def test_installed_mass_and_local_center(self):
        expected = {
            "r2_low": (2802.25909544, [26.87017195, -3.15896472, 16.66627532]),
            "r2": (2828.88546705, [25.95592895, -3.10044637, 16.35566996]),
            "r2_high": (2864.38729586, [24.78268855, -3.02535026, 15.95707272]),
        }
        for name, (grams, center) in expected.items():
            with self.subTest(name=name):
                m = r2_inertia.model(name)
                self.assertAlmostEqual(m.body_mass.sum() * 1000, grams, places=7)
                self.assertAlmostEqual(m.body_subtreemass[1] * 1000, grams, places=7)
                np.testing.assert_allclose(
                    m.body("trunk").ipos * 1000, center, rtol=0, atol=1e-8
                )

    def test_full_tensor_including_rotated_axes(self):
        # Independent CAD sums about the combined center, xx yy zz xy xz yz.
        expected = {
            "r2_low": [
                0.007851686, 0.011817670, 0.009354375, -0.000164874, -0.001372525, 0.000388341,
            ],
            "r2": [
                0.007957691, 0.012026321, 0.009522426, -0.000160647, -0.001434656, 0.000389942,
            ],
            "r2_high": [
                0.008098548, 0.012300001, 0.009742424, -0.000155270, -0.001516121, 0.000391989,
            ],
        }
        for name, want in expected.items():
            with self.subTest(name=name):
                body = r2_inertia.model(name).body("trunk")
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, body.iquat)
                rot = rot.reshape(3, 3)
                I = (rot * body.inertia) @ rot.T
                ix = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
                np.testing.assert_allclose(I[ix], want, atol=5e-9, rtol=0)
                self.assertTrue(np.all(body.inertia > 0))
                self.assertLess(2 * max(body.inertia), sum(body.inertia))

    def test_legacy_matches_original_dynamics(self):
        for grams, shift in [
            (0, [0, 0, 0]),
            (137.5, [1, -2, 0.3]),
            (np.float32(23.768), [1, 0, 0]),
            (-300, [-8, 8, 8]),
        ]:
            with self.subTest(grams=grams):
                ref = loaded.inertial_variant(grams, shift)
                new = r2_inertia.model("legacy", grams, shift)
                for field in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
                    np.testing.assert_array_equal(getattr(ref, field), getattr(new, field))
                states = []
                for m in (ref, new):
                    d = mj.MjData(m)
                    mj.mj_resetDataKeyframe(m, d, 0)
                    mj.mj_step(m, d, nstep=20)
                    states.append(np.r_[d.qpos, d.qvel, d.sensordata])
                np.testing.assert_array_equal(*states)

    def test_only_trunk_changes_and_models_are_independent(self):
        ref = plant.model()
        one = r2_inertia.model()
        two = r2_inertia.model("r2")
        self.assertNotEqual(ref.body_mass[1], one.body_mass[1])
        for field in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
            np.testing.assert_array_equal(getattr(ref, field)[2:], getattr(one, field)[2:])
            np.testing.assert_array_equal(getattr(one, field), getattr(two, field))
        for field in (
            "key_qpos", "key_ctrl", "jnt_axis", "geom_friction", "mesh_vert",
            "actuator_forcerange", "actuator_gainprm", "actuator_biasprm",
        ):
            np.testing.assert_array_equal(getattr(ref, field), getattr(one, field))
        one.actuator_forcerange[:] = 0
        np.testing.assert_array_equal(two.actuator_forcerange, ref.actuator_forcerange)

    def test_additional_shift_preserves_radius_of_gyration(self):
        for variant in ("r2_low", "r2", "r2_high"):
            for sign in (-1, 1):
                base = r2_inertia.model(variant)
                shift = np.array([8.0, -8.0, 2.5]) * sign
                m = r2_inertia.model(variant, sign * 300, shift)
                self.assertAlmostEqual(m.body_mass.sum() - base.body_mass.sum(), sign * 0.3)
                self.assertAlmostEqual(m.body_subtreemass[1], m.body_mass.sum())
                np.testing.assert_allclose(m.body_ipos[1] - base.body_ipos[1], shift / 1000)
                np.testing.assert_allclose(
                    m.body_inertia[1] / base.body_inertia[1], m.body_mass[1] / base.body_mass[1]
                )
                np.testing.assert_array_equal(m.body_iquat, base.body_iquat)
                np.testing.assert_array_equal(m.body_inertia[2:], base.body_inertia[2:])

    def test_reject_malformed_or_unbounded_hypotheses(self):
        for name in ("other", None, ["r2"]):
            with self.assertRaises(ValueError):
                r2_inertia.model(name)
        for variant in ("r2", "legacy"):
            for delta in (300.01, -300.01, float("nan"), float("inf"), True, "1", [1]):
                with self.subTest(delta=delta, variant=variant), self.assertRaises(ValueError):
                    r2_inertia.model(variant, delta)
            for shift in (
                [0, 0], [0, 8.01, 0], [-8.1, 0, 0], [0, 0, float("nan")],
                [0, float("inf"), 0], [[0, 0, 0]], None, "123", [1, True, 0],
            ):
                with self.subTest(shift=shift, variant=variant), self.assertRaises(ValueError):
                    r2_inertia.model(variant, 0, shift)

    def test_refuse_to_apply_to_different_source(self):
        source = (plant.ROOT / "models/f00.xml").read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            altered = Path(folder) / "models/f00.xml"
            altered.parent.mkdir()
            altered.write_bytes(source.replace(b'timestep="0.0005"', b'timestep="0.0006"'))
            with patch.object(plant, "ROOT", Path(folder)):
                for name in ("r2", "legacy"):
                    with self.assertRaisesRegex(ValueError, "source"):
                        r2_inertia.model(name)


if __name__ == "__main__":
    unittest.main()
