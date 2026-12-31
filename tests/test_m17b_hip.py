"""No hardware or policy training. Recheck fixed M17B examples on the 0.5 ms grid."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy") and find_spec("mujoco"), "lab dependencies")
class M17BHips(unittest.TestCase):
    def setUp(self):
        from tools import stride_hip_check

        self.tool = stride_hip_check

    def test_excludes_unchecked_inputs(self):
        for value in (None, 23.0, True, "52", 0, 22, 25, 56):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.tool.m17b_bench(value)

    def test_drive_failure_is_preserved_despite_clearance(self):
        result = self.tool.m17b_bench(52)
        self.assertEqual(result["branch"], "2")
        self.assertEqual(result["terrain"], "level")
        self.assertEqual(result["samples"], 28001)
        self.assertEqual(result["saturated_substeps"], 28)
        self.assertEqual(result["first_sat_ms"], 3640.0)
        self.assertEqual(result["left"]["lower_nm"], 335076)
        self.assertEqual(result["right"]["lower_nm"], 335076)
        self.assertFalse(result["hardware_output"])
        self.assertFalse(result["authorizes_motion"])
        self.assertEqual(
            result["qpos_sha256"],
            "47c6b883a2471356d9ec4ddd4a5871accf2099717fa7386c4ae7425b0a203f8d",
        )

    def test_hold_is_not_a_walk(self):
        result = self.tool.m17b_bench(27)
        self.assertEqual(result["branch"], "hold252")
        self.assertEqual(result["landings"], 0)
        self.assertEqual(result["saturated_substeps"], 0)
        self.assertIsNone(result["first_sat_ms"])
        self.assertEqual(
            result["qpos_sha256"],
            "7810bc03bbd08396e64620e6762e7f8007d80b9e939fe3a03c9bd701f560b6fc",
        )
