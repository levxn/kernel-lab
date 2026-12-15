"""LayerNorm ladder, level 2: one pass for the statistics instead of two.

What changed from level 1: mean AND variance are computed together in a single walk over the row. Each chunk
of the row is loaded once, its own mean and spread are computed from the values in registers, and that chunk
is MERGED into the running totals with a small formula (Chan et al.'s parallel version of Welford's method):

    combined mean = mean + (chunk_mean - mean) * n_chunk / n_total
    combined M2   = M2 + chunk_M2 + (chunk_mean - mean)^2 * n_seen * n_chunk / n_total

so only a handful of scalar operations are spent per chunk, not per element. That removes one of the three
reads of the row: the kernel now reads each element twice (statistics, then normalize).

Why not the shortcut "mean of squares minus square of the mean": it can lose precision when the values are
large compared with their spread; the merge formula stays accurate.

Expected effect: less memory traffic than level 1. How much that shows depends on whether the row is re-read
from cache or from memory, so the gain can be small for short rows.
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend
from kernel_lab.ops.layernorm._hybrid import HybridLayerNorm

CHUNK = 1024


@triton.jit
def _layernorm_2pass(x_ptr, w_ptr, b_ptr, y_ptr, dim, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * dim

    # Pass 1: statistics, merged chunk by chunk. (zero is a 0-d fp32 value so the loop variables keep one type.)
    zero = tl.sum(tl.zeros((BLOCK,), dtype=tl.float32), axis=0)
    count, mean, m2 = zero, zero, zero
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        valid = cols < dim
        x = tl.load(x_ptr + base + cols, mask=valid, other=0.0).to(tl.float32)
        n_chunk = tl.minimum(dim - start, BLOCK).to(tl.float32)
        chunk_mean = tl.sum(x, axis=0) / n_chunk
        d = tl.where(valid, x - chunk_mean, 0.0)
        chunk_m2 = tl.sum(d * d, axis=0)
        total = count + n_chunk
        delta = chunk_mean - mean
        mean = mean + delta * (n_chunk / total)
        m2 = m2 + chunk_m2 + delta * delta * (count * n_chunk / total)
        count = total
    rstd = 1.0 / tl.sqrt(m2 / count + eps)

    # Pass 2: normalize, scale, shift.
    for start in range(0, dim, BLOCK):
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
    _layernorm_2pass[(rows,)](x2, weight.contiguous(), bias.contiguous(), y, dim, eps,
                              BLOCK=block, num_warps=max(1, min(block // 256, 8)))
    return y.reshape(x.shape)


@register_backend(
    "layernorm", "triton_2pass", tier=2, level=2, gpu_only=True,
    description="Triton, one program per row, one statistics pass (chunk-wise merged mean/variance) plus a normalize pass. Trainable (hybrid backward).",
)
def layernorm(x, weight, bias, eps=1e-5):
    return HybridLayerNorm.apply(x, weight, bias, eps, _forward)
