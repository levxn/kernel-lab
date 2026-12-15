"""Flash-style Triton attention: one fused kernel, the T x T score matrix never touches memory.

Idea (online softmax): each program owns a block of BLOCK_M query rows. It walks over the keys one
BLOCK_N-sized block at a time and, for the rows it owns, keeps three running quantities in registers:
    m   the largest score seen so far
    l   the sum of exp(score - m) so far
    acc the weighted sum of the value vectors so far (also scaled by exp(score - m))
When a new key block reveals a larger maximum, the old `l` and `acc` are rescaled by exp(m_old - m_new)
so the final result equals an ordinary softmax. Scores only ever live in registers.

Causal block skipping: query rows in this block can never look past their own position, so key blocks
that start after the block's last row are not even visited (about half the work for long sequences).

Training: forward only here; the backward pass is recomputed with plain PyTorch ops (same hybrid wrapper
as triton_kernel.py).
"""

import torch
import triton
import triton.language as tl

from kernel_lab.ops.attention.triton_kernel import HybridAttention
from kernel_lab.registry import register_backend

BLOCK_M = 64
BLOCK_N = 64


@triton.jit
def _flash_fwd(q_ptr, k_ptr, v_ptr, o_ptr, T, scale, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)  # which block of query rows
    bh = tl.program_id(1).to(tl.int64)  # which (batch, head)
    base = bh * T * D

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < T, other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)  # keys after this block's last query row are fully masked
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + base + offs_n[None, :] * D + offs_d[:, None], mask=offs_n[None, :] < T, other=0.0)  # (D, BLOCK_N)
        s = tl.dot(q, k, input_precision="ieee") * scale  # (BLOCK_M, BLOCK_N) scores, kept in registers
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T)  # causal mask
        s = tl.where(keep, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)  # how much to shrink what we accumulated so far
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < T, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], acc.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < T)


def flash_forward(q, k, v):
    """q, k, v: (batch, n_head, seq_len, head_dim) on the GPU -> same shape."""
    if not q.is_cuda:
        raise ValueError("the triton_flash attention backend needs GPU tensors (got a CPU tensor)")
    B, H, T, D = q.shape
    if D < 16 or D > 256 or (D & (D - 1)) != 0:
        raise ValueError(f"triton_flash needs head_dim to be a power of two between 16 and 256, got {D}")
    q3, k3, v3 = (t.reshape(B * H, T, D).contiguous() for t in (q, k, v))
    out = torch.empty_like(q3)
    grid = (triton.cdiv(T, BLOCK_M), B * H)
    _flash_fwd[grid](q3, k3, v3, out, T, D ** -0.5, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4)
    return out.reshape(B, H, T, D)


@register_backend(
    "attention", "triton_flash", tier=2, level=4, gpu_only=True,
    description="Triton fused online-softmax attention with causal block skipping (no TxT matrix). Backward recomputed in PyTorch (hybrid).",
)
def attention(q, k, v):
    return HybridAttention.apply(q, k, v, flash_forward)
