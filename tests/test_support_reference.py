from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy") and find_spec("mujoco"), "sim dependencies")
class BaselineOnly(unittest.TestCase):
    def test_never_resume_frozen_candidates_or_repeat_a(self):
        self.assertIsNotNone(find_spec("tools.support_reference"))
        from tools.support_reference import remaining

        self.assertEqual(list(remaining(16, 40, True)), list(range(25, 97)))
        self.assertEqual(list(remaining(25, 65, True)), list(range(26, 97)))
        with self.assertRaises(ValueError):
            remaining(16, 40, False)
        with self.assertRaises(ValueError):
            remaining(16, 267, True)
