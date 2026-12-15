"""Reference LayerNorm written with plain PyTorch ops."""

import torch

from kernel_lab.registry import register_backend


@register_backend("layernorm", "naive_pytorch", tier=2, level=0, description="plain PyTorch mean/variance/affine")
def layernorm(x, weight, bias, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return x_hat * weight + bias
