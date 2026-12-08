import unittest,json
from candidate.universe_resume import advance
from candidate.universe_packing import sft_window,causal_windows
class Resume(unittest.TestCase):
    def test_partial(self):
        w=sft_window([1,2,3],[4,5,6,7],12,8)
        first,cursor=advance(0,0,w,2)
        cursor=json.loads(json.dumps(cursor))
        second,end=advance(*cursor,w,10)
        self.assertEqual(end,(1,0))
        self.assertEqual(first[2]+second[2],w[2])
        self.assertEqual([v for v in first[1]+second[1] if v!=-100],[4,5,6,7,8])
    def test_causal(self):
        w=next(causal_windows(list(range(9)),8))
        a,c=advance(4,0,w,3)
        b,d=advance(*c,w,5)
        self.assertEqual(d,(5,0))
        self.assertEqual([v for v in a[1]+b[1] if v!=-100],list(range(1,9)))
    def test_bad_cursor(self):
        with self.assertRaises(ValueError):advance(0,9,([1,2],[1,2],1),1)
if __name__=="__main__":unittest.main()
