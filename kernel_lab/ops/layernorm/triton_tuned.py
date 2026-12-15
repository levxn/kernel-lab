"""LayerNorm ladder, level 4: several rows per program, with the launch shape tuned automatically.

What changed from level 3 (`triton_row`: one row per program, the row held in registers): each program now normalizes a
small BLOCK of ROWS rows at once, and Triton's autotuner tries a few (rows-per-program, warps) combinations
and keeps the fastest for the row length it sees.

Why it should help: when rows are short (for example 128 values) one program per row is very little work, so
launch and scheduling overhead dominates. Handing each program several rows amortizes that overhead. For very
long rows several rows per program would not fit in registers, so those combinations are skipped.

Expected effect: a clear gain on short rows, little or none on long rows (where level 3 already moves
whole rows efficiently).
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend
from kernel_lab.ops.layernorm._hybrid import HybridLayerNorm

_CONFIGS = [triton.Config({"ROWS": rows}, num_warps=warps) for rows in (1, 2, 4, 8) for warps in (1, 4)]
MAX_TILE_ELEMENTS = 16384  # ROWS * BLOCK must stay small enough to live in registers


def _prune(configs, named_args, **kwargs):
    block = named_args["DIM_B"]  # the row length rounded up to a power of two (equals BLOCK)
    keep = [c for c in configs if c.kwargs["ROWS"] * block <= MAX_TILE_ELEMENTS]
    return keep or [configs[0]]  # always leave at least the one-row configuration


# The tuning key uses sizes rounded up to a power of two so nearby shapes share one tuning result.
@triton.autotune(configs=_CONFIGS, key=["DIM_B", "N_B"], prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _layernorm_tuned(x_ptr, w_ptr, b_ptr, y_ptr, n_rows, dim, eps, DIM_B, N_B,
                     BLOCK: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < dim)

    x = tl.load(x_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / dim
    centered = tl.where(mask, x - mean[:, None], 0.0)
    var = tl.sum(centered * centered, axis=1) / dim
    rstd = 1.0 / tl.sqrt(var + eps)

    col_mask = cols < dim
    w = tl.load(w_ptr + cols, mask=col_mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    y = centered * rstd[:, None] * w[None, :] + b[None, :]
    tl.store(y_ptr + rows[:, None] * dim + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)


def _forward(x, weight, bias, eps=1e-5):
    if not x.is_cuda:
        raise ValueError("this backend needs a GPU tensor (got a CPU tensor)")
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    n_rows, dim = x2.shape
    block = triton.next_power_of_2(dim)
    if block > MAX_TILE_ELEMENTS * 4:
        raise ValueError(f"triton_tuned supports rows up to {MAX_TILE_ELEMENTS * 4} values, got {dim}")
    y = torch.empty_like(x2)
    grid = lambda meta: (triton.cdiv(n_rows, meta["ROWS"]),)
    _layernorm_tuned[grid](x2, weight.contiguous(), bias.contiguous(), y, n_rows, dim, eps,
                           triton.next_power_of_2(dim), triton.next_power_of_2(n_rows), BLOCK=block)
    return y.reshape(x.shape)


@register_backend(
    "layernorm", "triton_tuned", tier=2, level=4, gpu_only=True,
    description="Triton, several rows per program with autotuned rows/warps; helps most on short rows. Trainable (hybrid backward).",
)
def layernorm(x, weight, bias, eps=1e-5):
    return HybridLayerNorm.apply(x, weight, bias, eps, _forward)
