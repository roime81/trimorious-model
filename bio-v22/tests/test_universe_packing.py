import unittest
from candidate.universe_packing import causal_windows,sft_window,interleave
class Packing(unittest.TestCase):
    def test_causal(self):
        w=list(causal_windows(list(range(11)),4))
        self.assertEqual(sum(z[2] for z in w),10)
        self.assertEqual(w[0][0][-1],w[1][0][0])
    def test_sft(self):
        x,y,n=sft_window([1,2,3],[4,5],8,6)
        self.assertEqual(x,[1,2,3,4,5,6])
        self.assertEqual(y,[-100,-100,-100,4,5,6])
        self.assertEqual(sum(v!=-100 for v in y[1:]),n)
    def test_overflow(self):
        with self.assertRaises(ValueError):sft_window([1,2],[3,4],3,5)
    def test_mix(self):
        self.assertEqual(list(interleave({"a":[1,2,3],"b":[4,5]},{"a":2,"b":1})),[("a",1),("a",2),("b",4),("a",3),("b",5)])
if __name__=="__main__":unittest.main()
