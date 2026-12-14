"""Helpers shared by all ops."""

import torch

# How close a backend must be to the naive reference: (atol, rtol) per dtype.
# These are starting values; adjust once real runs show what is realistic.
TOLERANCES = {
    torch.float32: (1e-4, 1e-4),
    torch.float16: (2e-2, 2e-2),
    torch.bfloat16: (5e-2, 5e-2),
}


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# The backend every other backend is compared against (same name for every op).
REFERENCE = "naive_pytorch"


def tolerance_for(dtype):
    return TOLERANCES[dtype]
