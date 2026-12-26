import unittest
import run


class Checks(unittest.TestCase):
    def setUp(self):
        run.recent.clear()

    def test_unauthenticated(self):
        with self.assertRaises(run.HTTPException):
            run.admit("", 0)

    def test_quota(self):
        from unittest.mock import patch
        with patch.dict(run.os.environ, LAB_TOKEN="test"):
            for _ in range(20):
                run.admit("Bearer test", 0)
            with self.assertRaises(run.HTTPException):
                run.admit("Bearer test", 1)
            run.admit("Bearer test", 61)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            run.Prompt(text="A"*1201)
