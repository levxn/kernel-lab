"""Matmul ladder, levels 1 to 3: one tiled GEMM kernel, three fixed ways of launching it.

All three levels use the SAME kernel (below). The output matrix C is cut into BLOCK_M x BLOCK_N tiles, one
program computes one tile by walking along K, loading a BLOCK_M x BLOCK_K piece of A and a BLOCK_K x BLOCK_N
piece of B, multiplying them with `tl.dot` and accumulating in fp32. What changes between the levels is only
the launch configuration, which isolates what each idea buys:

    level 1  triton_tile32    32 x 32 tiles. Small tiles: every loaded value is reused only 32 times, so the
                              kernel spends most of its time waiting for memory.
    level 2  triton_tile128   128 x 128 tiles. Four times more reuse per load and far more arithmetic per
                              program, so the matrix units stay busy.
    level 3  triton_grouped   Same tiles, but the programs are launched in "grouped" order. Programs that run
                              at about the same time then work on neighbouring tiles and share rows of A and
                              columns of B through the GPU's caches instead of fetching them again.

The existing level 4 (`triton`, in triton_kernel.py) adds automatic tuning of the tile shape and warps.
These levels are trainable (tier 2): the backward pass uses the same kernel with the same settings.
"""

import torch
import triton
import triton.language as tl

from kernel_lab.registry import register_backend


@triton.jit
def _gemm_fixed(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)  # which output tile
    pid_b = tl.program_id(1)  # which matrix in the batch
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if GROUP_M == 1:
        # Plain order: walk along a row of tiles, then the next row.
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        # Grouped order: finish a column of GROUP_M tile-rows before moving right, so nearby programs reuse
        # the same pieces of A and B while they are still in cache.
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class _TiledMatmul(torch.autograd.Function):
    """Makes a fixed-configuration GEMM trainable: the backward pass uses the same kernel
    (dA = dC @ B^T and dB = A^T @ dC), so each level is also trained with its own tile settings."""

    @staticmethod
    def forward(ctx, a, b, run):
        ctx.save_for_backward(a, b)
        ctx.run = run
        return run(a, b)

    @staticmethod
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        da = ctx.run(dc, b.t()) if ctx.needs_input_grad[0] else None
        db = ctx.run(a.t(), dc) if ctx.needs_input_grad[1] else None
        return da, db, None


def _make_matmul(block_m, block_n, block_k, group_m, num_warps):
    def run(a, b):  # one plain kernel launch; a and b have the same dtype
        a3, b3 = a.unsqueeze(0), b.unsqueeze(0)
        _, M, K = a3.shape
        N = b3.shape[2]
        c = torch.empty((1, M, N), device=a.device, dtype=a.dtype)
        grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n), 1)
        _gemm_fixed[grid](
            a3, b3, c, M, N, K,
            a3.stride(0), a3.stride(1), a3.stride(2),
            b3.stride(0), b3.stride(1), b3.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=group_m, num_warps=num_warps,
        )
        return c[0]

    def matmul(a, b):
        if not a.is_cuda:
            raise ValueError("this backend needs GPU tensors (got a CPU tensor)")
        # Triton kernels ignore torch.autocast, so mimic what torch.matmul does under it.
        # These casts are ordinary autograd operations, so gradients still reach the original tensors.
        if torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            a, b = a.to(dtype), b.to(dtype)
        if b.dtype != a.dtype:
            b = b.to(a.dtype)
        return _TiledMatmul.apply(a, b, run)

    return matmul


# (name, level, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, description)
_LEVELS = [
    ("triton_tile32", 1, 32, 32, 32, 1, 2, "Triton tiled GEMM, small fixed 32x32 tiles (little reuse per load)."),
    ("triton_tile128", 2, 128, 128, 32, 1, 8, "Triton tiled GEMM, fixed 128x128 tiles (4x more reuse per load)."),
    ("triton_grouped", 3, 128, 128, 32, 8, 8, "Triton tiled GEMM, 128x128 tiles launched in grouped order for cache reuse."),
]

for _name, _level, _bm, _bn, _bk, _group, _warps, _description in _LEVELS:
    register_backend("matmul", _name, tier=2, level=_level, gpu_only=True, description=_description)(
        _make_matmul(_bm, _bn, _bk, _group, _warps))
