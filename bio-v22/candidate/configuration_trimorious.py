from transformers import PretrainedConfig

class TrimoriousBioConfig(PretrainedConfig):
    model_type = "trimorious_bio"
    def __init__(self, vocab_size=32768, hidden_size=2048, num_hidden_layers=18,
                 num_attention_heads=16, num_key_value_heads=4,
                 intermediate_size=2048, num_experts=4, num_experts_per_tok=2,
                 max_position_embeddings=2048, rope_theta=10000.0,
                 rms_norm_eps=1e-6, initializer_range=0.02,
                 rho=0.05, gamma=0.10, balance=0.25, variant="C2",
                 pad_token_id=0, bos_token_id=1, eos_token_id=2, **kwargs):
        kwargs.pop("tie_word_embeddings", None)
        kwargs.pop("is_decoder", None)
        kwargs.pop("use_cache", None)
        super().__init__(pad_token_id=pad_token_id,bos_token_id=bos_token_id,
                         eos_token_id=eos_token_id,tie_word_embeddings=False,
                         is_decoder=True, **kwargs)
        self.vocab_size=vocab_size
        self.hidden_size=hidden_size
        self.num_hidden_layers=num_hidden_layers
        self.num_attention_heads=num_attention_heads
        self.num_key_value_heads=num_key_value_heads
        self.intermediate_size=intermediate_size
        self.num_experts=num_experts
        self.num_experts_per_tok=num_experts_per_tok
        self.max_position_embeddings=max_position_embeddings
        self.rope_theta=rope_theta
        self.rms_norm_eps=rms_norm_eps
        self.initializer_range=initializer_range
        self.rho,self.gamma,self.balance,self.variant=rho,gamma,balance,variant
        self.use_cache=False
        if not (0<num_key_value_heads<num_attention_heads and num_attention_heads%num_key_value_heads==0 and hidden_size%num_attention_heads==0 and hidden_size//num_attention_heads%2==0):
            raise ValueError("Invalid grouped attention configuration")
        if num_experts_per_tok!=2 or num_experts<2 or variant not in ("B","C1","C2") or not 0<rho<=1:
            raise ValueError("Invalid C2 router configuration")
