"""The backend registry: how an op implementation announces itself.

    from kernel_lab.registry import register_backend

    @register_backend("layernorm", "my_kernel", description="what makes it different")
    def my_layernorm(x, weight, bias, eps=1e-5):
        ...

Anything registered can then be selected by name in the model, the benchmark and the trainer.
"""

_REGISTRY = {}  # {op: {name: {"fn": callable, "tier": int, "description": str}}}
_loaded = False


def register_backend(op, name, tier=1, description="", gpu_only=False, level=None):
    """Decorator that registers `fn` as backend `name` of operation `op`.

    tier=1: forward only (benchmark-only). tier=2: has a backward pass, usable for training.
    gpu_only=True: the backend cannot run on CPU tensors (benchmarks and the training gate skip it there).
    level: position on the op's optimization ladder (0 = the reference, higher = more optimized).
    Leave it as None for backends that are comparison points rather than steps (e.g. a vendor kernel).
    """

    def decorator(fn):
        _REGISTRY.setdefault(op, {})[name] = {"fn": fn, "tier": tier, "description": description, "gpu_only": gpu_only, "level": level}
        return fn

    return decorator


def _ensure_loaded():
    # Import every backend module once. Done lazily so `import kernel_lab` stays light and
    # `check_env` can give a friendly message if torch is missing.
    global _loaded
    if not _loaded:
        _loaded = True
        import kernel_lab.ops  # noqa: F401  (importing registers the backends)


def get_backend(op, name):
    """Return the function for backend `name` of `op`, or raise a helpful error."""
    _ensure_loaded()
    backends = _REGISTRY.get(op, {})
    if name not in backends:
        available = ", ".join(sorted(backends)) or "(none)"
        raise KeyError(f"No backend '{name}' for op '{op}'. Available: {available}")
    return backends[name]["fn"]


def list_backends(op=None):
    """Return {name: info} for one op, or {op: {name: info}} for all ops."""
    _ensure_loaded()
    if op is not None:
        return dict(_REGISTRY.get(op, {}))
    return {o: dict(b) for o, b in _REGISTRY.items()}


def get_ladder(op):
    """The optimization ladder of `op`: [(level, name, info)] sorted from level 0 upwards.
    Backends registered without a level are not part of the ladder."""
    _ensure_loaded()
    entries = [(info["level"], name, info) for name, info in _REGISTRY.get(op, {}).items() if info.get("level") is not None]
    return sorted(entries, key=lambda e: e[0])
