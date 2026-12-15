"""Reference matmul: a direct torch.matmul call."""

import torch

from kernel_lab.registry import register_backend


@register_backend("matmul", "naive_pytorch", tier=2, level=0, description="torch.matmul (vendor BLAS library underneath)")
def matmul(a, b):
    return torch.matmul(a, b)
