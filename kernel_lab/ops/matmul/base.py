"""Contract for matmul backends.

Signature:   matmul(a, b) -> c

Shapes:      a is (M, K), b is (K, N), c is (M, N). b may be a transposed view (non-contiguous).
Dtypes:      float32, float16 or bfloat16; c has the same dtype as a
Semantics:   c = a @ b. Bias is NOT part of this op; the model adds it afterwards.
Reference:   "naive_pytorch" (naive_pytorch.py). Every other backend is checked against it.
Tolerance:   see kernel_lab/ops/common.py (TOLERANCES), chosen by dtype.
Tier:        tier=1 -> forward only (benchmark-only). tier=2 -> has a backward pass (trainable).
"""

OP = "matmul"
REFERENCE = "naive_pytorch"
