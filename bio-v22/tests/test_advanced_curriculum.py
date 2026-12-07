import unittest,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from advanced_curriculum import generate,make,KINDS,prompt,completion
class AdvancedTests(unittest.TestCase):
    def test_reproducible(self):
        tr,va=generate(128,64)
        self.assertEqual((tr,va),generate(128,64))
        self.assertEqual(len({x["id"] for x in tr+va}),192)
        self.assertTrue(all(int(x["id"][:8],16)%10 for x in tr))
        self.assertTrue(all(int(x["id"][:8],16)%10==0 for x in va))
    def test_templates(self):
        r=random.Random(42)
        for k in KINDS:
            for _ in range(20):
                x=make(r,k)
                self.assertTrue(prompt(x).endswith("Answer:"))
                self.assertTrue(completion(x,True).endswith(x["answer"]))
                if x["numeric"]:self.assertEqual(str(int(x["answer"])),x["answer"])
