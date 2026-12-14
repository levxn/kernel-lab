import torch

from kernel_lab.config import ModelConfig
from kernel_lab.model import SwapGPT
from kernel_lab.viz import attention_weights


def test_attention_weights_are_causal_probabilities():
    torch.manual_seed(0)
    cfg = ModelConfig(n_layer=2, n_embd=32, n_head=4, block_size=16, vocab_size=20)
    model = SwapGPT(cfg)
    idx = torch.randint(0, 20, (1, 12))
    w = attention_weights(model, idx, layer=-1)
    assert w.shape == (4, 12, 12)
    assert torch.allclose(w.sum(dim=-1), torch.ones(4, 12), atol=1e-5)  # each row is a distribution
    assert torch.all(torch.triu(w, diagonal=1) == 0)  # nothing attends to the future
