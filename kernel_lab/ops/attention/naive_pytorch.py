"""Reference attention written with plain PyTorch ops. Everything else is checked against this."""

import torch

from kernel_lab.registry import register_backend


@register_backend("attention", "naive_pytorch", tier=2, level=0, description="plain PyTorch, materializes the full score matrix")
def attention(q, k, v):
    # q, k, v: (batch, n_head, seq_len, head_dim)
    seq_len = q.size(-2)
    scale = q.size(-1) ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale  # (batch, n_head, seq_len, seq_len)
    # True above the diagonal = "future" positions, which must not be attended to.
    future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v
