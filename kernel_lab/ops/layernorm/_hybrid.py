"""Shared helper that makes a forward-only Triton LayerNorm trainable.

`HybridLayerNorm.apply(x, weight, bias, eps, forward_fn)` runs the level's own `forward_fn` for the forward
pass. For the backward pass it recomputes the per-row mean and 1/std with PyTorch (two cheap reductions) and
then uses the Triton backward kernel from `triton_kernel.py`; the weight and bias gradients are plain sums.

So the *forward* pass is the level being studied and the backward pass is shared, which is what lets every
level of the ladder be used for real training.
"""

import torch

from kernel_lab.ops.layernorm.triton_kernel import _launch_config, _layernorm_bwd


class HybridLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, forward_fn):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return forward_fn(x, weight, bias, eps)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        rows, dim = x2.shape
        x32 = x2.float()
        mean = x32.mean(dim=1)
        rstd = torch.rsqrt(x32.var(dim=1, unbiased=False) + ctx.eps)
        dy2 = dy.reshape(rows, dim).contiguous()

        dx = torch.empty_like(x2)
        block, num_warps = _launch_config(dim)
        _layernorm_bwd[(rows,)](x2, dy2, weight.contiguous(), mean, rstd, dx, dim, BLOCK=block, num_warps=num_warps)

        xhat = (x32 - mean[:, None]) * rstd[:, None]
        dweight = (dy2.float() * xhat).sum(dim=0).to(weight.dtype)
        dbias = dy2.float().sum(dim=0).to(weight.dtype)
        return dx.reshape(shape), dweight, dbias, None, None
