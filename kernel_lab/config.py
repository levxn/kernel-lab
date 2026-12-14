"""Configuration: which backend each op uses, model size presets, and device selection."""

import os
from dataclasses import dataclass, replace

import torch


@dataclass
class BackendConfig:
    """Which registered backend each op should use."""

    attn: str = "naive_pytorch"
    layernorm: str = "naive_pytorch"
    matmul: str = "naive_pytorch"


@dataclass
class ModelConfig:
    n_layer: int = 4
    n_embd: int = 256
    n_head: int = 4
    block_size: int = 256  # maximum context length
    vocab_size: int = 65  # overwritten from the dataset
    dropout: float = 0.0


# "default" trains in a couple of minutes on a modest GPU.
# "tiny" is for CPUs, laptops and GPUs with 4-8 GB of memory.
PRESETS = {
    "default": ModelConfig(n_layer=4, n_embd=256, n_head=4, block_size=256),
    "tiny": ModelConfig(n_layer=2, n_embd=128, n_head=4, block_size=128),
}


def get_preset(name, **overrides):
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {', '.join(PRESETS)}")
    return replace(PRESETS[name], **overrides)


def get_device(name=None):
    """Pick a torch device.

    Order: explicit `name`, then the KERNEL_LAB_DEVICE env var, then cuda (NVIDIA *and* AMD ROCm
    both show up as "cuda" in torch), then Apple mps, then cpu.
    """
    name = name or os.environ.get("KERNEL_LAB_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    """Wait for all queued GPU work on `device` (needed for correct timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
