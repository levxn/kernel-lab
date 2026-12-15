"""Importing this package imports every backend module, which registers them.

Triton backends are only imported when Triton is installed AND a GPU is present, and a failure to
import one never breaks the project: it just disables that backend with a warning.
"""

import warnings

from kernel_lab.ops.attention import naive_pytorch as _attention_naive  # noqa: F401
from kernel_lab.ops.attention import sdpa_pytorch as _attention_sdpa  # noqa: F401
from kernel_lab.ops.layernorm import naive_pytorch as _layernorm_naive  # noqa: F401
from kernel_lab.ops.matmul import naive_pytorch as _matmul_naive  # noqa: F401


def _triton_usable():
    try:
        import triton  # noqa: F401
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()  # NVIDIA and AMD ROCm both report as "cuda"


def _load_triton_backend(module_name):
    import importlib

    try:
        importlib.import_module(module_name)
    except Exception as e:  # keep the rest of the project working
        warnings.warn(f"Triton backend '{module_name}' disabled: {type(e).__name__}: {e}")


if _triton_usable():
    _load_triton_backend("kernel_lab.ops.layernorm.triton_kernel")
    _load_triton_backend("kernel_lab.ops.layernorm.triton_3pass")
    _load_triton_backend("kernel_lab.ops.layernorm.triton_2pass")
    _load_triton_backend("kernel_lab.ops.layernorm.triton_row")
    _load_triton_backend("kernel_lab.ops.layernorm.triton_tuned")
    _load_triton_backend("kernel_lab.ops.matmul.triton_kernel")
    _load_triton_backend("kernel_lab.ops.matmul.triton_tiles")
    _load_triton_backend("kernel_lab.ops.attention.triton_kernel")
    _load_triton_backend("kernel_lab.ops.attention.triton_flash")
    _load_triton_backend("kernel_lab.ops.attention.triton_two_pass")
    _load_triton_backend("kernel_lab.ops.attention.triton_flash_noskip")
