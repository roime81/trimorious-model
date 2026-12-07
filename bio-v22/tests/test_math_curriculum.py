import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from math_curriculum import generate,make,KINDS,completion,prompt
import random
class MathCurriculumTests(unittest.TestCase):
    def test_reproducible_and_disjoint(self):
        train,val=generate(128,64)
        self.assertEqual((train,val),generate(128,64))
        self.assertEqual(len({r["id"] for r in train+val}),192)
        self.assertTrue(all(int(r["id"][:8],16)%10!=0 for r in train))
        self.assertTrue(all(int(r["id"][:8],16)%10==0 for r in val))
    def test_exact_templates(self):
        r=random.Random(42)
        for k in KINDS:
            for _ in range(40):
                row=make(r,k)
                self.assertEqual(str(int(row["answer"])),row["answer"])
                self.assertTrue(completion(row,True).endswith(row["answer"]))
                self.assertTrue(prompt(row).endswith("Answer:"))
if __name__=="__main__":unittest.main()
