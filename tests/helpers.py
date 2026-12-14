"""Shared test helpers: every non-reference backend of an op is checked against the reference."""

import pytest
import torch

from kernel_lab.bench.ops_spec import SPECS
from kernel_lab.config import get_device
from kernel_lab.ops.common import REFERENCE, tolerance_for
from kernel_lab.registry import get_backend, list_backends

DEVICE = get_device()


def _dtypes():
    # fp32 everywhere; half precision only where GPUs make it meaningful.
    return [torch.float32] + ([torch.float16, torch.bfloat16] if DEVICE.type == "cuda" else [])


def cases(op):
    """pytest parameters: one per (non-reference backend, test shape, dtype)."""
    out = []
    for name in sorted(n for n in list_backends(op) if n != REFERENCE):
        for dims in SPECS[op].test_shapes:
            for dtype in _dtypes():
                label = f"{name}-{'x'.join(str(v) for v in dims.values())}-{str(dtype).split('.')[-1]}"
                out.append(pytest.param(name, dims, dtype, id=label))
    return out


def grad_cases():
    """pytest parameters for gradient checks: every trainable (tier 2) non-reference backend."""
    out = []
    for op in SPECS:
        for name, info in sorted(list_backends(op).items()):
            if name != REFERENCE and info["tier"] >= 2:
                for dims in SPECS[op].test_shapes[:2]:
                    label = f"{op}-{name}-{'x'.join(str(v) for v in dims.values())}"
                    out.append(pytest.param(op, name, dims, id=label))
    return out


def check_gradients(op, name, dims):
    """The backend's gradients for every input must match the reference's (autograd) gradients."""
    base = SPECS[op].make_inputs(dims, torch.float32, DEVICE, seed=0)

    def grads(backend):
        inputs = [t.detach().clone().requires_grad_() for t in base]
        out = get_backend(op, backend)(*inputs)
        g = torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(DEVICE)
        (out * g).sum().backward()
        return [t.grad for t in inputs]

    for got, want in zip(grads(name), grads(REFERENCE)):
        err = (got - want).abs().max().item()
        assert torch.allclose(got, want, atol=1e-3, rtol=1e-3), f"gradient max abs error {err:.3e}"


def check_backend(op, name, dims, dtype):
    inputs = SPECS[op].make_inputs(dims, dtype, DEVICE, seed=0)
    ref = get_backend(op, REFERENCE)(*inputs)
    out = get_backend(op, name)(*inputs)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    atol, rtol = tolerance_for(dtype)
    err = (out.float() - ref.float()).abs().max().item()
    assert torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol), f"max abs error {err:.3e}"
