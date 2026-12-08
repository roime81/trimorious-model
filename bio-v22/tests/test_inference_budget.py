import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "candidate"))
from inference_budget import safe_max_new_tokens

class ContextBudgetTests(unittest.TestCase):
    def test_short(self):
        self.assertEqual(safe_max_new_tokens(100, 512, 2048), 512)
    def test_clamp(self):
        self.assertEqual(safe_max_new_tokens(650, 2048, 2048), 1398)
    def test_exact(self):
        self.assertEqual(safe_max_new_tokens(2047, 512, 2048), 1)
    def test_invalid(self):
        for args in [(2048, 1, 2048), (2049, 1, 2048), (0, 1, 2048), (1, 0, 2048), (1, True, 2048)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                safe_max_new_tokens(*args)

if __name__ == "__main__":
    unittest.main()
