"""Contract for LayerNorm backends.

Signature:   layernorm(x, weight, bias, eps=1e-5) -> y

Shapes:      x and y are (..., dim); weight and bias are (dim,)
Dtypes:      float32, float16 or bfloat16; y has the same dtype as x
Semantics:   normalize over the last dimension, then scale and shift:
             y = (x - mean) / sqrt(var + eps) * weight + bias    (var is the biased variance)
Reference:   "naive_pytorch" (naive_pytorch.py). Every other backend is checked against it.
Tolerance:   see kernel_lab/ops/common.py (TOLERANCES), chosen by dtype.
Tier:        tier=1 -> forward only (benchmark-only). tier=2 -> has a backward pass (trainable).
"""

OP = "layernorm"
REFERENCE = "naive_pytorch"
