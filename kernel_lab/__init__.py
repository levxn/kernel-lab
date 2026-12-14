"""kernel_lab: a tiny GPT (SwapGPT) with swappable attention / LayerNorm / matmul backends.

Importing this package is deliberately cheap: it does not import torch or triton.
Backends are loaded lazily the first time `get_backend` / `list_backends` is called.
"""

__version__ = "0.1.0"
