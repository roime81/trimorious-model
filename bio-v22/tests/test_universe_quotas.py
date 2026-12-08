import unittest
from candidate.universe_quotas import quotas,remaining,require_capacity
class Quotas(unittest.TestCase):
    def test_full(self):
        self.assertEqual(quotas(9000000),{"language":5400000,"science":2250000,"instruction":900000,"math":450000})
    def test_rounding(self):
        for n in range(1000):self.assertEqual(sum(quotas(n).values()),n)
    def test_remaining(self):
        q=quotas(100)
        self.assertEqual(remaining(100,q),dict.fromkeys(q,0))
    def test_capacity(self):
        with self.assertRaises(ValueError):require_capacity(100,{"language":59,"science":25,"instruction":10,"math":5})
if __name__=="__main__":unittest.main()
