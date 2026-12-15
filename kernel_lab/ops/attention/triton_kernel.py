"""Triton attention, the straightforward way: three steps that write the T x T score matrix to memory.

    1. scores = q @ k^T                (batched tiled matmul, reused from the matmul kernel file)
    2. probs  = causal_softmax(scores) (one program per row: scale, mask future positions, softmax)
    3. out    = probs @ v              (batched tiled matmul again)

This is easy to read and correct, but the (T x T) score and probability matrices are written to and
read back from GPU memory, which is exactly the cost that the fused "flash" version
(triton_flash.py) avoids.

Training: the forward pass is Triton; the backward pass is recomputed with plain PyTorch ops
(see `HybridAttention`). Writing a Triton backward for attention is a project of its own. (Recomputing
with PyTorch's fused SDPA instead was measured to be slower on the test GPU, so the plain version stays.)
"""

import torch
import triton
import triton.language as tl

from kernel_lab.ops.attention.naive_pytorch import attention as naive_attention
from kernel_lab.ops.matmul.triton_kernel import matmul_batched
from kernel_lab.registry import register_backend

MAX_BLOCK = 65536  # one softmax row must fit in a single program


@triton.jit
def _causal_softmax(s_ptr, p_ptr, T, scale, BLOCK: tl.constexpr):
    # One program per row of the (batch*heads*T, T) score matrix.
    row = tl.program_id(0).to(tl.int64)
    query_pos = row % T  # which query position this row belongs to (rows are grouped by head)
    cols = tl.arange(0, BLOCK)
    allowed = (cols <= query_pos) & (cols < T)  # a query may only look at itself and earlier positions

    s = tl.load(s_ptr + row * T + cols, mask=allowed, other=float("-inf")).to(tl.float32) * scale
    s_max = tl.max(s, axis=0)
    e = tl.exp(s - s_max)  # exp(-inf) = 0, so masked positions get probability 0
    p = e / tl.sum(e, axis=0)
    tl.store(p_ptr + row * T + cols, p.to(p_ptr.dtype.element_ty), mask=cols < T)


def attention_forward(q, k, v):
    """q, k, v: (batch, n_head, seq_len, head_dim) on the GPU -> same shape."""
    if not q.is_cuda:
        raise ValueError("the triton attention backend needs GPU tensors (got a CPU tensor)")
    B, H, T, D = q.shape
    block = triton.next_power_of_2(T)
    if block > MAX_BLOCK:
        raise ValueError(f"triton attention supports seq_len <= {MAX_BLOCK}, got {T}")
    q3, k3, v3 = (t.reshape(B * H, T, D) for t in (q, k, v))

    scores = matmul_batched(q3, k3.transpose(1, 2))  # (B*H, T, T)
    probs = torch.empty_like(scores)
    _causal_softmax[(B * H * T,)](scores, probs, T, D ** -0.5, BLOCK=block, num_warps=max(1, min(block // 256, 8)))
    out = matmul_batched(probs, v3)  # (B*H, T, D)
    return out.reshape(B, H, T, D)


class HybridAttention(torch.autograd.Function):
    """Makes any forward-only attention function trainable: run `forward_fn` for the forward pass and
    recompute the (differentiable) naive PyTorch attention to get gradients in the backward pass."""

    @staticmethod
    def forward(ctx, q, k, v, forward_fn):
        ctx.save_for_backward(q, k, v)
        return forward_fn(q, k, v)

    @staticmethod
    def backward(ctx, dout):
        q, k, v = ctx.saved_tensors
        with torch.enable_grad():
            q2, k2, v2 = (t.detach().requires_grad_() for t in (q, k, v))
            out = naive_attention(q2, k2, v2)
            dq, dk, dv = torch.autograd.grad(out, (q2, k2, v2), dout)
        return dq, dk, dv, None


@register_backend(
    "attention", "triton", tier=2, level=1, gpu_only=True,
    description="Triton: scores matmul + causal softmax + PV matmul (materializes TxT). Backward recomputed in PyTorch (hybrid).",
)
def attention(q, k, v):
    return HybridAttention.apply(q, k, v, attention_forward)
