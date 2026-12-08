import unittest
from candidate.universe_contamination import Exclusion
class Screening(unittest.TestCase):
    def test_matches(self):
        e=Exclusion([{"benchmark":"fixture","revision":"test","id":"1","prompt":"What is the sum?"},{"benchmark":"fixture","revision":"test","id":"2","prompt":"one two three four five six seven eight nine ten eleven twelve thirteen fourteen"}])
        self.assertEqual(e.matches("Prefix WHAT is the sum! suffix"),[("fixture","1")])
        self.assertEqual(e.matches("two three four five six seven eight nine ten eleven twelve thirteen fourteen"),[("fixture","2")])
        self.assertEqual(e.matches("unrelated text"),[])
    def test_empty(self):
        with self.assertRaises(ValueError):Exclusion([])
if __name__=="__main__":unittest.main()
