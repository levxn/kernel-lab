"""Per-op description used by the benchmark harness and the tests:
which shapes to try, how to build inputs, and how much work / memory traffic an op does.

Shapes "model" and "model_*" match what SwapGPT's default preset actually uses
(batch 32, context 256, 256-wide, 4 heads). "large" shows how backends scale.
"""

from dataclasses import dataclass
from typing import Callable

import torch


def _randn(shape, dtype, device, seed, scale=1.0):
    # Generated on the CPU so the same seed gives the same numbers on every device.
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(device=device, dtype=dtype)


@dataclass
class OpSpec:
    op: str
    shapes: list  # [{"name": str, "dims": dict, "large": bool}]
    test_shapes: list  # small dims dicts, used by pytest (include awkward, non-power-of-2 sizes)
    make_inputs: Callable  # (dims, dtype, device, seed) -> tuple of inputs
    flops: Callable  # (dims) -> floating point operations
    nbytes: Callable  # (dims, itemsize) -> minimum bytes that must move (ideal traffic)
    primary: str  # which throughput the bar chart shows: "tflops" or "gbps"


# ---- attention: dims = batch B, heads H, sequence T, head_dim D ----
def _attn_inputs(d, dtype, device, seed):
    shape = (d["B"], d["H"], d["T"], d["D"])
    return tuple(_randn(shape, dtype, device, seed + i) for i in range(3))


ATTENTION = OpSpec(
    op="attention",
    shapes=[
        {"name": "model", "dims": dict(B=32, H=4, T=256, D=64), "large": False},
        {"name": "long", "dims": dict(B=8, H=4, T=1024, D=64), "large": True},
        {"name": "longer", "dims": dict(B=2, H=4, T=2048, D=64), "large": True},
    ],
    test_shapes=[dict(B=2, H=2, T=16, D=16), dict(B=1, H=4, T=50, D=32), dict(B=2, H=2, T=128, D=64)],
    make_inputs=_attn_inputs,
    flops=lambda d: 4.0 * d["B"] * d["H"] * d["T"] ** 2 * d["D"],  # two matmuls, full (non-causal) count
    nbytes=lambda d, s: 4.0 * d["B"] * d["H"] * d["T"] * d["D"] * s,  # read q,k,v + write out
    primary="tflops",
)


# ---- layernorm: dims = rows (batch*seq), dim (features) ----
def _ln_inputs(d, dtype, device, seed):
    x = _randn((d["rows"], d["dim"]), dtype, device, seed)
    weight = (1.0 + 0.1 * _randn((d["dim"],), torch.float32, device, seed + 1)).to(dtype)
    bias = (0.1 * _randn((d["dim"],), torch.float32, device, seed + 2)).to(dtype)
    return x, weight, bias


LAYERNORM = OpSpec(
    op="layernorm",
    shapes=[
        {"name": "model", "dims": dict(rows=8192, dim=256), "large": False},
        {"name": "wide", "dims": dict(rows=8192, dim=2048), "large": True},
        {"name": "narrow", "dims": dict(rows=65536, dim=128), "large": True},  # many tiny rows
        {"name": "xwide", "dims": dict(rows=2048, dim=16384), "large": True},  # very long rows
    ],
    test_shapes=[dict(rows=4, dim=64), dict(rows=7, dim=100), dict(rows=33, dim=257), dict(rows=8, dim=1024),
                 dict(rows=5, dim=300), dict(rows=3, dim=4100)],
    make_inputs=_ln_inputs,
    flops=lambda d: 8.0 * d["rows"] * d["dim"],  # rough: mean, variance, normalize, scale, shift
    nbytes=lambda d, s: 2.0 * d["rows"] * d["dim"] * s,  # read x + write y
    primary="gbps",
)


# ---- matmul: dims = M, K, N  (a is MxK, b is KxN, passed as a transposed view like the model) ----
def _mm_inputs(d, dtype, device, seed):
    a = _randn((d["M"], d["K"]), dtype, device, seed)
    weight = _randn((d["N"], d["K"]), dtype, device, seed + 1, scale=d["K"] ** -0.5)
    return a, weight.t()


MATMUL = OpSpec(
    op="matmul",
    shapes=[
        {"name": "mlp_fc1", "dims": dict(M=8192, K=256, N=1024), "large": False},
        {"name": "mlp_fc2", "dims": dict(M=8192, K=1024, N=256), "large": False},
        {"name": "square_2048", "dims": dict(M=2048, K=2048, N=2048), "large": True},
    ],
    test_shapes=[dict(M=16, K=16, N=16), dict(M=33, K=47, N=65), dict(M=128, K=256, N=512)],
    make_inputs=_mm_inputs,
    flops=lambda d: 2.0 * d["M"] * d["K"] * d["N"],
    nbytes=lambda d, s: (d["M"] * d["K"] + d["K"] * d["N"] + d["M"] * d["N"]) * s,
    primary="tflops",
)

SPECS = {"attention": ATTENTION, "layernorm": LAYERNORM, "matmul": MATMUL}
