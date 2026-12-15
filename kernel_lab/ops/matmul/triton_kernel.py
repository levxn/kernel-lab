"""Triton matmul: a tiled GEMM, forward and backward.

How it works (read this first if you are new to Triton):
  * The output C (M x N) is cut into BLOCK_M x BLOCK_N tiles. One program computes one tile.
  * To fill its tile a program walks along K in steps of BLOCK_K: it loads a BLOCK_M x BLOCK_K
    piece of A and a BLOCK_K x BLOCK_N piece of B, multiplies them with `tl.dot` (which uses the
    GPU's matrix units) and adds the result into a float32 accumulator held in registers.
    Each loaded value is reused BLOCK_N (or BLOCK_M) times, which is the point of tiling:
    far fewer trips to slow global memory than computing one output element at a time.
  * Masks handle sizes that are not multiples of the block size.
  * Strides are passed in, so a transposed view (like the model's weight.t()) works with no copy.
  * An optional batch dimension (third grid axis) lets the attention kernel reuse this later.

The block sizes are picked automatically (`triton.autotune`): the first call for a new shape tries
each config below and keeps the fastest.
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend

_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=2, num_stages=2),
]


# The autotune key uses sizes rounded up to a power of two (M_B, N_B, K_B), so a stream of slightly
# different shapes (e.g. text generation, where M grows by one each step) reuses one tuning result.
@triton.autotune(configs=_CONFIGS, key=["M_B", "N_B", "K_B"])
@triton.jit
def _matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K, M_B, N_B, K_B,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)  # which row tile of C
    pid_n = tl.program_id(1)  # which column tile of C
    pid_b = tl.program_id(2)  # which matrix in the batch

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K  # columns of K still to process (the last tile may be partial)
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision=PRECISION)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def matmul_batched(a, b):
    """a: (B, M, K), b: (B, K, N) with any strides -> (B, M, N) in a's dtype."""
    if not a.is_cuda:
        raise ValueError("the triton matmul backend needs GPU tensors (got a CPU tensor)")
    if b.dtype != a.dtype:
        b = b.to(a.dtype)
    B, M, K = a.shape
    N = b.shape[2]
    c = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
    # "ieee" keeps float32 inputs exact (no TF32 shortcut) so results match the reference.
    precision = "ieee"
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]), B)
    _matmul_kernel[grid](
        a, b, c, M, N, K,
        triton.next_power_of_2(M), triton.next_power_of_2(N), triton.next_power_of_2(K),
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        PRECISION=precision,
    )
    return c


def _matmul_2d(a, b):
    return matmul_batched(a.unsqueeze(0), b.unsqueeze(0))[0]


class _TritonMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _matmul_2d(a, b)

    @staticmethod
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        da = _matmul_2d(dc, b.t()) if ctx.needs_input_grad[0] else None  # dA = dC @ B^T
        db = _matmul_2d(a.t(), dc) if ctx.needs_input_grad[1] else None  # dB = A^T @ dC
        return da, db


@register_backend("matmul", "triton", tier=2, level=4, gpu_only=True, description="Triton tiled GEMM (tl.dot, fp32 accumulate), with backward")
def matmul(a, b):
    # Triton kernels ignore torch.autocast, so mimic what torch.matmul does under autocast:
    # run in the autocast dtype. The casts are ordinary autograd ops, so gradients still flow.
    if a.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        a, b = a.to(dtype), b.to(dtype)
    return _TritonMatmul.apply(a, b)
