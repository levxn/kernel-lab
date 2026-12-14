"""Contract for attention backends.

Signature:   attention(q, k, v) -> out

Shapes:      q, k, v and out are all (batch, n_head, seq_len, head_dim)
Dtypes:      float32, float16 or bfloat16; out has the same dtype as q
Semantics:   causal self-attention. Position i may only attend to positions <= i.
             out = softmax(q @ k^T / sqrt(head_dim), with future positions masked) @ v
Reference:   "naive_pytorch" (naive_pytorch.py). Every other backend is checked against it.
Tolerance:   see kernel_lab/ops/common.py (TOLERANCES), chosen by dtype.
Tier:        tier=1 -> forward only (benchmark-only). tier=2 -> has a backward pass (trainable).
"""

OP = "attention"
REFERENCE = "naive_pytorch"
