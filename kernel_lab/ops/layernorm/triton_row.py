"""LayerNorm ladder, level 3: keep the whole row on chip, read it from memory once.

What changed from level 2: instead of walking the row in chunks, each program loads its ENTIRE row into
registers in one go (the block is the row length rounded up to a power of two). The mean and variance are then
computed straight from registers and the output is written from the same registers. Memory is read once and
written once, which is the minimum possible for this operation.

The price is that the whole row must fit in registers (rows up to 65,536 values here); the chunked levels
below have no such limit.

Training: this level's forward pass has no training bookkeeping, and every level shares the same backward pass
(see `_hybrid.py`). The registered `triton` backend uses the same idea but also saves the statistics in its
forward pass, which costs a little extra per call; the ladder chart draws it as a dashed reference line.
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend
from kernel_lab.ops.layernorm._hybrid import HybridLayerNorm

MAX_BLOCK = 65536


@triton.jit
def _layernorm_row(x_ptr, w_ptr, b_ptr, y_ptr, dim, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim

    x = tl.load(x_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)  # the one and only read
    mean = tl.sum(x, axis=0) / dim
    centered = tl.where(mask, x - mean, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(centered * centered, axis=0) / dim + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * dim + cols, (centered * rstd * w + b).to(y_ptr.dtype.element_ty), mask=mask)


def _forward(x, weight, bias, eps=1e-5):
    if not x.is_cuda:
        raise ValueError("this backend needs a GPU tensor (got a CPU tensor)")
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    rows, dim = x2.shape
    block = triton.next_power_of_2(dim)
    if block > MAX_BLOCK:
        raise ValueError(f"triton_row supports rows up to {MAX_BLOCK} values, got {dim}")
    y = torch.empty_like(x2)
    _layernorm_row[(rows,)](x2, weight.contiguous(), bias.contiguous(), y, dim, eps,
                            BLOCK=block, num_warps=max(1, min(block // 256, 8)))
    return y.reshape(x.shape)


@register_backend(
    "layernorm", "triton_row", tier=2, level=3, gpu_only=True,
    description="Triton, one program per row, the whole row held in registers (one read, one write). Trainable (hybrid backward).",
)
def layernorm(x, weight, bias, eps=1e-5):
    return HybridLayerNorm.apply(x, weight, bias, eps, _forward)
