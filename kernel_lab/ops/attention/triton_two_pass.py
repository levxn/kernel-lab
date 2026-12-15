"""Attention ladder, level 2: one fused kernel that never stores the T x T score matrix, using two passes.

What changed from level 1 (`triton`, three separate kernels that write the T x T matrix to memory): everything
now happens inside one kernel. Each program owns a block of query rows and walks over ALL key blocks twice:

    pass 1  recompute the scores block by block and keep only two running numbers per row: the largest score
            seen so far (m) and the sum of exp(score - m) (l), with the usual rescaling when a new maximum
            appears. Nothing is written to memory.
    pass 2  recompute the scores AGAIN, turn them into final probabilities exp(score - m) / l, and accumulate
            probabilities @ V into the output.

So the big matrix never touches memory, but the scores are computed twice. The next level (online-softmax
"flash" attention) removes that second computation by accumulating the output as it goes.

This level does not skip the masked half of the matrix either; it visits every key block and relies on the
mask. It is trainable through the shared hybrid wrapper (this forward pass, backward recomputed in PyTorch).
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend
from kernel_lab.ops.attention.triton_kernel import HybridAttention

BLOCK_M = 64
BLOCK_N = 64


@triton.jit
def _attention_two_pass(q_ptr, k_ptr, v_ptr, o_ptr, T, scale, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = bh * T * D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < T, other=0.0)

    # Pass 1: row statistics only (running max m and running sum l).
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start_n in range(0, T, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + base + offs_n[None, :] * D + offs_d[:, None], mask=offs_n[None, :] < T, other=0.0)
        s = tl.dot(q, k, input_precision="ieee") * scale
        s = tl.where((offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T), s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s - m_new[:, None]), axis=1)
        m_i = m_new

    # Pass 2: recompute the scores, form the final probabilities, accumulate probabilities @ V.
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    for start_n in range(0, T, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + base + offs_n[None, :] * D + offs_d[:, None], mask=offs_n[None, :] < T, other=0.0)
        s = tl.dot(q, k, input_precision="ieee") * scale
        s = tl.where((offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < T), s, float("-inf"))
        p = tl.exp(s - m_i[:, None]) / l_i[:, None]
        v = tl.load(v_ptr + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < T, other=0.0)
        acc += tl.dot(p.to(v.dtype), v, input_precision="ieee")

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
    _attention_two_pass[grid](q3, k3, v3, out, T, D ** -0.5, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4)
    return out.reshape(B, H, T, D)


@register_backend(
    "attention", "triton_two_pass", tier=2, level=2, gpu_only=True,
    description="Triton, one fused kernel, two passes over the keys (statistics, then probabilities @ V); no TxT matrix in memory. Trainable (hybrid backward).",
)
def attention(q, k, v):
    return HybridAttention.apply(q, k, v, _forward)
