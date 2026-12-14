"""Benchmark command line.

    python -m kernel_lab.bench.cli bench --op attention      # one op
    python -m kernel_lab.bench.cli bench --op all            # everything
    python -m kernel_lab.bench.cli report --all              # redraw charts from saved results
"""

import argparse

import torch

from kernel_lab.bench import harness, report
from kernel_lab.bench.ops_spec import SPECS
from kernel_lab.config import get_device
from kernel_lab.ops.common import DTYPES


def cmd_bench(args):
    device = get_device(args.device)
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "fp16" if device.type == "cuda" else "fp32"
    dtype = DTYPES[dtype_name]
    if device.type == "cpu" and dtype == torch.float16:
        raise SystemExit("fp16 is not supported on CPU. Use --dtype fp32 (or bf16).")

    include_large = not args.skip_large
    if device.type == "cpu" and include_large:
        print("CPU detected: skipping the 'large' shapes (they would take very long).")
        include_large = False

    ops = list(SPECS) if args.op == "all" else [args.op]
    print(f"device={device} dtype={dtype_name}; measuring this device's achievable peaks ...")
    peaks = harness.measure_peaks(device, dtype)
    meta = harness.collect_meta(device, dtype)
    meta["peaks"] = peaks
    meta["flush_cache"] = args.flush_cache
    for op in ops:
        print(f"\n== {op} ==")
        rows = harness.run_op(op, device, dtype, include_large, warmup=args.warmup, iters=args.iters,
                              flush_cache=args.flush_cache)
        path = harness.save_results(op, meta, rows)
        print(f"saved {path}\n")
        report.generate_report(op, peak_tflops=args.peak_tflops, peak_gbps=args.peak_gbps)


def cmd_report(args):
    ops = list(SPECS) if args.all or not args.op else [args.op]
    for op in ops:
        report.generate_report(op, peak_tflops=args.peak_tflops, peak_gbps=args.peak_gbps)


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmark swappable op backends.")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("bench", help="check correctness and time every backend")
    b.add_argument("--op", required=True, choices=[*SPECS, "all"])
    b.add_argument("--device", default=None, help="e.g. cuda, cuda:0, mps, cpu (default: auto)")
    b.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"],
                   help="auto = fp16 on GPU, fp32 otherwise")
    b.add_argument("--skip-large", action="store_true", help="skip the large shapes (small GPUs)")
    b.add_argument("--flush-cache", action="store_true",
                   help="clear GPU caches before each timed call (cold-memory, memory-bound numbers)")
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--iters", type=int, default=30)
    b.add_argument("--peak-tflops", type=float, default=None, help="override the measured compute peak")
    b.add_argument("--peak-gbps", type=float, default=None, help="override the measured bandwidth peak")
    b.set_defaults(func=cmd_bench)

    r = sub.add_parser("report", help="redraw tables and charts from saved results")
    r.add_argument("--all", action="store_true")
    r.add_argument("--op", choices=list(SPECS), default=None)
    r.add_argument("--peak-tflops", type=float, default=None)
    r.add_argument("--peak-gbps", type=float, default=None)
    r.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
