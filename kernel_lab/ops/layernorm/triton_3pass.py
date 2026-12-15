"""LayerNorm ladder, level 1: the most literal Triton version, three passes over each row.

What it does: one program per row. The row is walked in chunks, and the row is read from memory THREE times:
    pass 1: sum the values            -> mean
    pass 2: sum squared deviations    -> variance
    pass 3: normalize, scale, shift   -> write the output
Because the row is processed chunk by chunk, it works for any row length (there is no "whole row must fit
in registers" limit).

Why it is the first level: it is correct and simple, and it already fuses everything into one kernel, which
avoids the many separate steps of the PyTorch version. But it reads each element three times from memory.
The next levels reduce those reads.
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend
from kernel_lab.ops.layernorm._hybrid import HybridLayerNorm

CHUNK = 1024  # elements handled per loop iteration


@triton.jit
def _layernorm_3pass(x_ptr, w_ptr, b_ptr, y_ptr, dim, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * dim

    total = tl.zeros((BLOCK,), dtype=tl.float32)  # pass 1: mean
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < dim, other=0.0).to(tl.float32)
        total += x
    mean = tl.sum(total, axis=0) / dim

    sq = tl.zeros((BLOCK,), dtype=tl.float32)  # pass 2: variance
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < dim
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        d = tl.where(mask, x - mean, 0.0)
        sq += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(sq, axis=0) / dim + eps)

    for start in range(0, dim, BLOCK):  # pass 3: normalize, scale, shift
        cols = start + tl.arange(0, BLOCK)
        mask = cols < dim
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + base + cols, ((x - mean) * rstd * w + b).to(y_ptr.dtype.element_ty), mask=mask)


def _forward(x, weight, bias, eps=1e-5):
    if not x.is_cuda:
        raise ValueError("this backend needs a GPU tensor (got a CPU tensor)")
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    rows, dim = x2.shape
    y = torch.empty_like(x2)
    block = min(CHUNK, triton.next_power_of_2(dim))
    _layernorm_3pass[(rows,)](x2, weight.contiguous(), bias.contiguous(), y, dim, eps,
                              BLOCK=block, num_warps=max(1, min(block // 256, 8)))
    return y.reshape(x.shape)


@register_backend(
    "layernorm", "triton_3pass", tier=2, level=1, gpu_only=True,
    description="Triton, one program per row, three passes over memory (mean, variance, normalize). Any row length. Trainable (hybrid backward).",
)
def layernorm(x, weight, bias, eps=1e-5):
    return HybridLayerNorm.apply(x, weight, bias, eps, _forward)
