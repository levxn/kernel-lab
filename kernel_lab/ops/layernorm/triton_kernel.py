"""Triton LayerNorm: forward and backward, one GPU "program" per row.

How it works (read this first if you are new to Triton):
  * The input is viewed as a (rows, dim) matrix. We launch one program per row.
  * Each program loads its whole row into registers (BLOCK = dim rounded up to a power of two,
    extra lanes are masked off), computes mean and variance in float32, normalizes, applies
    weight and bias, and writes the result. The row is read from memory once.
  * We also save mean and 1/sqrt(var+eps) ("rstd") per row, so the backward pass can reuse them.
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend

MAX_BLOCK = 65536  # a whole row must fit in one program; this simple kernel has no column loop


@triton.jit
def _layernorm_fwd(x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, rstd_ptr, dim, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim

    x = tl.load(x_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / dim
    centered = tl.where(mask, x - mean, 0.0)  # masked lanes must not add to the variance
    var = tl.sum(centered * centered, axis=0) / dim
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = centered * rstd * w + b

    tl.store(y_ptr + row * dim + cols, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def _layernorm_bwd(x_ptr, dy_ptr, w_ptr, mean_ptr, rstd_ptr, dx_ptr, dim, BLOCK: tl.constexpr):
    # Gradient w.r.t. the input, one row per program:
    #   xhat = (x - mean) * rstd
    #   dx   = rstd * (w*dy - mean(w*dy) - xhat * mean(w*dy*xhat))
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim

    x = tl.load(x_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)

    xhat = tl.where(mask, (x - mean) * rstd, 0.0)
    wdy = w * dy  # zero in masked lanes because dy and w were loaded as 0 there
    c1 = tl.sum(xhat * wdy, axis=0) / dim
    c2 = tl.sum(wdy, axis=0) / dim
    dx = (wdy - (xhat * c1 + c2)) * rstd
    tl.store(dx_ptr + row * dim + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _launch_config(dim):
    block = triton.next_power_of_2(dim)
    if block > MAX_BLOCK:
        raise ValueError(f"triton layernorm supports dim <= {MAX_BLOCK}, got {dim}")
    num_warps = max(1, min(block // 256, 8))  # more elements per row -> more warps
    return block, num_warps


class _TritonLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        if not x.is_cuda:
            raise ValueError("the triton layernorm backend needs a GPU tensor (got a CPU tensor)")
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        rows, dim = x2.shape
        weight, bias = weight.contiguous(), bias.contiguous()

        y = torch.empty_like(x2)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        block, num_warps = _launch_config(dim)
        _layernorm_fwd[(rows,)](x2, weight, bias, y, mean, rstd, dim, eps, BLOCK=block, num_warps=num_warps)

        ctx.save_for_backward(x2, weight, mean, rstd)
        ctx.shape = shape
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, mean, rstd = ctx.saved_tensors
        rows, dim = x2.shape
        dy2 = dy.reshape(rows, dim).contiguous()

        dx = torch.empty_like(x2)
        block, num_warps = _launch_config(dim)
        _layernorm_bwd[(rows,)](x2, dy2, weight, mean, rstd, dx, dim, BLOCK=block, num_warps=num_warps)

        # weight and bias gradients are sums over all rows: plain PyTorch is fine for these.
        xhat = (x2.float() - mean[:, None]) * rstd[:, None]
        dweight = (dy2.float() * xhat).sum(dim=0).to(weight.dtype)
        dbias = dy2.float().sum(dim=0).to(weight.dtype)
        return dx.reshape(ctx.shape), dweight, dbias, None


@register_backend("layernorm", "triton", tier=2, gpu_only=True, description="Triton: one program per row, fp32 statistics, with backward")
def layernorm(x, weight, bias, eps=1e-5):
    return _TritonLayerNorm.apply(x, weight, bias, eps)
