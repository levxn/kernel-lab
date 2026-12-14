"""PyTorch's own fused attention kernel (scaled_dot_product_attention) as a second backend."""

import torch.nn.functional as F

from kernel_lab.registry import register_backend


@register_backend("attention", "sdpa_pytorch", tier=2, description="torch scaled_dot_product_attention (fused, is_causal=True)")
def attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
