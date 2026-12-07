import sys,unittest,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from kv_cache_experiment import forward_cached,greedy,parity
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM
class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51);torch.set_num_threads(2)
        self.model=TrimoriousBioForCausalLM(TrimoriousBioConfig(vocab_size=128,hidden_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=96,max_position_embeddings=32)).eval()
    def test_left_padding_chunk_and_greedy(self):
        x=torch.tensor([[0,0,5,6,7,8],[3,4,5,6,7,8]]);mask=(x!=0).long()
        parity(self.model,x,mask)
        a,_=greedy(self.model,x,mask,4,False);b,past=greedy(self.model,x,mask,4,True)
        self.assertTrue(torch.equal(a,b));self.assertEqual(past[0][0].shape,(2,2,9,16))
    def test_boundary(self):
        x=torch.ones(1,32,dtype=torch.long)
        _,past=forward_cached(self.model,x,x)
        with self.assertRaises(ValueError):forward_cached(self.model,x[:,:1],torch.ones(1,33,dtype=torch.long),past)
        with self.assertRaises(ValueError):forward_cached(self.model,x[:,:1],torch.ones(1,2,dtype=torch.long))
