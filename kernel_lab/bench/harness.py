"""Benchmark harness: for one op, check every registered backend against the naive reference
and time the ones that pass.

Hard rule: a backend that fails the correctness check (or crashes) is NOT timed. It is kept in the
results with its status so the report can flag it, instead of being silently dropped.
"""

import datetime
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from kernel_lab.bench.ops_spec import SPECS
from kernel_lab.config import synchronize
from kernel_lab.ops.common import DTYPES, REFERENCE, tolerance_for
from kernel_lab.registry import get_backend, list_backends


def is_oom(e):
    oom_type = getattr(torch.cuda, "OutOfMemoryError", ())
    return isinstance(e, oom_type) or "out of memory" in str(e).lower()


def _free(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def time_fn(fn, device, warmup, iters, scratch=None):
    """Median time of fn() in milliseconds, with warmup and proper device synchronization.
    A `scratch` buffer, if given, is overwritten before every timed call to clear the GPU caches
    (cold-memory numbers)."""
    for _ in range(warmup):
        fn()
    synchronize(device)
    if device.type == "cuda":
        # GPU events measure time on the GPU itself, not just kernel-launch time.
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for s, e in zip(starts, ends):
            if scratch is not None:
                scratch.zero_()  # evicts the caches so the timed call must read from memory
            s.record()
            fn()
            e.record()
        synchronize(device)
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    else:
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            synchronize(device)
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def _measure(fn, inputs, device, warmup, iters, flush=False):
    """Latency (ms) and, on CUDA/ROCm, the extra memory the call needs (MiB)."""
    base = None
    scratch = torch.empty(2**28, dtype=torch.uint8, device=device) if flush and device.type == "cuda" else None
    if device.type == "cuda":
        synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    ms = time_fn(lambda: fn(*inputs), device, warmup, iters, scratch)
    peak = None
    if base is not None:
        peak = (torch.cuda.max_memory_allocated(device) - base) / 2**20
    return {"latency_ms": ms, "peak_mem_mib": peak}


def _compare(out, ref, atol, rtol):
    if out.shape != ref.shape or out.dtype != ref.dtype:
        return False, float("nan")
    if not torch.isfinite(out).all():
        return False, float("inf")
    err = (out.float() - ref.float()).abs().max().item()
    return torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol), err


def _add_ladder_speedups(shape_rows):
    """Adds `speedup_vs_prev_level` to each timed ladder backend: how much faster it is than the nearest
    lower-level backend that passed its check. Backends without a level are left alone."""
    timed = sorted((r for r in shape_rows if r.get("level") is not None and r.get("latency_ms")), key=lambda r: r["level"])
    for lower, higher in zip(timed, timed[1:]):
        higher["speedup_vs_prev_level"] = lower["latency_ms"] / higher["latency_ms"]


def gate_backend(op, name, device, dtypes):
    """Quick correctness check of one backend against the reference on the op's small test shapes.
    Returns (ok, message). Used by train.py so a broken backend can never be trained with."""
    if name == REFERENCE:
        return True, "reference"
    if list_backends(op)[name].get("gpu_only") and device.type != "cuda":
        return False, f"needs an NVIDIA/AMD GPU, but the device is {device}"
    ref_fn, fn = get_backend(op, REFERENCE), get_backend(op, name)
    for dtype in dtypes:
        atol, rtol = tolerance_for(dtype)
        for dims in SPECS[op].test_shapes:
            inputs = SPECS[op].make_inputs(dims, dtype, device, seed=0)
            try:
                with torch.no_grad():
                    out, ref = fn(*inputs), ref_fn(*inputs)
                synchronize(device)
            except Exception as e:
                return False, f"crashed on {dims} ({dtype}): {type(e).__name__}: {str(e)[:150]}"
            ok, err = _compare(out, ref, atol, rtol)
            if not ok:
                return False, f"wrong result on {dims} ({dtype}): max abs error {err:.2e}"
    return True, "passed"


def run_op(op, device, dtype, include_large=True, warmup=10, iters=30, flush_cache=False):
    """Run every backend of `op` on every shape. Returns a list of result rows (dicts)."""
    spec = SPECS[op]
    backends = list_backends(op)
    atol, rtol = tolerance_for(dtype)
    itemsize = torch.empty(0, dtype=dtype).element_size()
    order = [REFERENCE] + sorted(n for n in backends if n != REFERENCE)
    rows = []

    for shape in spec.shapes:
        if shape["large"] and not include_large:
            continue
        dims = shape["dims"]
        base = {"op": op, "shape": shape["name"], "dims": dims}
        flops, nbytes = spec.flops(dims), spec.nbytes(dims, itemsize)

        try:
            inputs = spec.make_inputs(dims, dtype, device, seed=0)
            ref_out = backends[REFERENCE]["fn"](*inputs)
            synchronize(device)
        except Exception as e:
            if not is_oom(e):
                raise  # a broken reference must be loud
            rows.append({**base, "backend": "(all)", "status": "skipped_oom", "message": "out of memory"})
            print(f"  [{op}/{shape['name']}] skipped: out of memory (try --skip-large or a smaller shape)")
            _free(device)
            continue

        ref_ms = None
        first_row = len(rows)
        for name in order:
            if backends[name].get("gpu_only") and device.type != "cuda":
                print(f"  [{op}/{shape['name']}] {name:<16} skipped (needs an NVIDIA/AMD GPU)")
                continue
            row = {**base, "backend": name, "tier": backends[name]["tier"], "level": backends[name].get("level"),
                   "flops": flops, "bytes": nbytes}
            try:
                out = backends[name]["fn"](*inputs)
                synchronize(device)
                if name == REFERENCE:
                    row.update(status="reference", max_abs_err=0.0)
                else:
                    ok, err = _compare(out, ref_out, atol, rtol)
                    row.update(status="ok" if ok else "failed_correctness", max_abs_err=err)
                if row["status"] in ("reference", "ok"):
                    row.update(_measure(backends[name]["fn"], inputs, device, warmup, iters, flush_cache))
                    ms = row["latency_ms"]
                    if name == REFERENCE:
                        ref_ms = ms
                    row["speedup_vs_naive"] = ref_ms / ms if ref_ms else None
                    row["tflops"] = flops / (ms * 1e-3) / 1e12
                    row["gbps"] = nbytes / (ms * 1e-3) / 1e9
            except Exception as e:
                row["status"] = "skipped_oom" if is_oom(e) else "error"
                row["message"] = f"{type(e).__name__}: {str(e)[:200]}"
            rows.append(row)
            print(f"  [{op}/{shape['name']}] {name:<16} {row['status']:<18}"
                  + (f" {row['latency_ms']:.3f} ms" if "latency_ms" in row else ""))
        _add_ladder_speedups(rows[first_row:])
        _free(device)
    return rows


def measure_peaks(device, dtype):
    """Measure what this device can actually achieve (not spec-sheet numbers):
    copy bandwidth in GB/s and large-matmul throughput in TFLOP/s. Used as the roofline."""
    peaks = {"method": "measured", "gbps": None, "tflops": None}
    try:
        n = 2**26 if device.type != "cpu" else 2**24
        x = torch.empty(n, dtype=torch.float32, device=device)
        y = torch.empty_like(x)
        ms = time_fn(lambda: y.copy_(x), device, 3, 10)
        peaks["gbps"] = 2 * x.numel() * 4 / (ms * 1e-3) / 1e9  # read + write
        del x, y
        m = 4096 if device.type == "cuda" else 1024
        a = torch.randn(m, m, device=device, dtype=dtype)
        ms = time_fn(lambda: a @ a, device, 3, 10)
        peaks["tflops"] = 2 * m**3 / (ms * 1e-3) / 1e12
    except Exception as e:  # peaks are a nice-to-have; never fail a benchmark over them
        print(f"  (could not measure device peaks: {type(e).__name__})")
    _free(device)
    return peaks


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:  # Linux
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:  # macOS
        import subprocess

        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or platform.machine() or "cpu"


def collect_meta(device, dtype):
    dtype_name = next(k for k, v in DTYPES.items() if v == dtype)
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        name = "Apple GPU (mps)"
    else:
        name = _cpu_name()
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    return {
        "device": str(device),
        "device_name": name,
        "dtype": dtype_name,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "triton": triton_version,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def save_results(op, meta, rows, out_dir="results"):
    path = Path(out_dir) / f"bench_{op}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"op": op, "meta": meta, "rows": rows}, indent=2))
    return path
