"""Attention ladder, level 3: flash-style online softmax, but still visiting every key block.

What changed from level 2: the scores are computed only ONCE. While walking over the key blocks, each program
keeps three running quantities per query row (the largest score so far, the sum of exp(score - max), and the
weighted sum of V), and rescales the old values whenever a bigger maximum appears. That is "online softmax":
it removes level 2's second pass, so the expensive Q x K^T product is done once instead of twice.

What is still missing: every key block is visited, even those that lie entirely in the masked (future) half
of the matrix, where every score is thrown away. The next level (`triton_flash`) skips those blocks. This level
exists so the gain from skipping can be measured on its own.

Trainable through the shared hybrid wrapper (this forward pass, backward recomputed in PyTorch).
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend
from kernel_lab.ops.attention.triton_kernel import HybridAttention

BLOCK_M = 64
BLOCK_N = 64


@triton.jit
def _flash_noskip(q_ptr, k_ptr, v_ptr, o_ptr, T, scale, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = bh * T * D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < T, other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    for start_n in range(0, T, BLOCK_N):  # every key block, masked or not (the next level stops early)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + base + offs_n[None, :] * D + offs_d[:, None], mask=offs_n[None, :] < T, other=0.0)
        s = tl.dot(q, k, input_precision="ieee") * scale
        s = tl.where((offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T), s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < T, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], acc.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < T)


def _forward(q, k, v):
    if not q.is_cuda:
        raise ValueError("this backend needs GPU tensors (got a CPU tensor)")
    B, H, T, D = q.shape
    if D < 16 or D > 256 or (D & (D - 1)) != 0:
        raise ValueError(f"this backend needs head_dim to be a power of two between 16 and 256, got {D}")
    q3, k3, v3 = (t.reshape(B * H, T, D).contiguous() for t in (q, k, v))
    out = torch.empty_like(q3)
    grid = (triton.cdiv(T, BLOCK_M), B * H)
    _flash_noskip[grid](q3, k3, v3, out, T, D ** -0.5, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4)
    return out.reshape(B, H, T, D)


@register_backend(
    "attention", "triton_flash_noskip", tier=2, level=3, gpu_only=True,
    description="Triton, one fused kernel with online softmax; visits every key block (no causal block skipping). Trainable (hybrid backward).",
)
def attention(q, k, v):
    return HybridAttention.apply(q, k, v, _forward)
