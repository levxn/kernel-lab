"""Report what hardware and libraries this project can use.

    python -m kernel_lab.check_env
"""

import sys


def main():
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed (or failed to import).")
        print("Install it for your hardware by following SETUP.md, then run this again.")
        return 1

    # Which kind of machine is this?
    if torch.cuda.is_available():
        backend = "rocm (AMD GPU)" if torch.version.hip else "cuda (NVIDIA GPU)"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        backend = "mps (Apple GPU)"
    else:
        backend = "cpu-only"

    print(f"backend      : {backend}")
    print(f"torch        : {torch.__version__}")
    if torch.version.hip:
        print(f"hip (ROCm)   : {torch.version.hip}")
    if torch.version.cuda:
        print(f"cuda         : {torch.version.cuda}")

    # List every GPU so it is obvious which one will be used.
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        arch = getattr(p, "gcnArchName", f"sm_{p.major}{p.minor}")
        mark = "  <- used by default" if i == 0 else ""
        print(f"device {i}     : {p.name} [{arch}] {p.total_memory / 2**30:.1f} GiB{mark}")
    if n > 1:
        print("note         : several GPUs found. If device 0 is not the one you want (e.g. an")
        print("               integrated GPU), set HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES.")
    if n == 0 and backend.startswith("mps"):
        print("device       : Apple GPU (mps)")

    # Triton is optional.
    try:
        import triton

        print(f"triton       : {triton.__version__}")
        triton_ok = n > 0
        if not triton_ok:
            print("               (no NVIDIA/AMD GPU found, so Triton kernels cannot run here)")
    except ImportError:
        triton_ok = False
        print("triton       : not installed -> Triton backends will be skipped (everything else works)")

    from kernel_lab.config import get_device

    print(f"default device for this project: {get_device()}")
    print(f"Triton backends usable: {'yes' if triton_ok else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
