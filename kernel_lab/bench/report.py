"""Turn saved benchmark results (results/bench_<op>.json) into a markdown table and PNG charts.
Charts can be regenerated at any time without re-running the benchmarks."""

import json
import os
from pathlib import Path

from kernel_lab.bench.ops_spec import SPECS

EXCLUDED = ("failed_correctness", "error", "skipped_oom")


def load(op, results_dir="results"):
    path = Path(results_dir) / f"bench_{op}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _label(op, backend):
    """Chart label. The matmul reference is torch.matmul = the vendor BLAS library, i.e. the ceiling."""
    if op == "matmul" and backend == "naive_pytorch":
        return "naive_pytorch (vendor BLAS, ceiling)"
    return backend


def _stamp(meta):
    triton = meta.get("triton") or "none"
    cache = " | cold cache" if meta.get("flush_cache") else ""
    name, torch_version = meta["device_name"], meta["torch"]
    if os.environ.get("KERNEL_LAB_HIDE_DEVICE") == "1":  # for sharing charts without hardware details
        name = "GPU" if str(meta.get("device", "")).startswith(("cuda", "mps")) else "CPU"
        torch_version = torch_version.split("+")[0]
    return f"{name} | {meta['dtype']} | torch {torch_version} | triton {triton}{cache} | {meta['timestamp']}"


def _excluded_note(rows):
    bad = [f"{r['backend']} on {r['shape']}: {r['status']}" for r in rows if r["status"] in EXCLUDED]
    return "Excluded from charts: " + "; ".join(bad) if bad else ""


def markdown_table(data):
    lines = [
        f"### {data['op']}  ({_stamp(data['meta'])})",
        "",
        "| shape | backend | status | latency ms | speedup vs naive | TFLOP/s | GB/s | extra mem MiB | max abs err |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def f(r, key, fmt):
        v = r.get(key)
        return "-" if v is None else format(v, fmt)

    for r in data["rows"]:
        lines.append(
            f"| {r['shape']} | {r['backend']} | {r['status']} | {f(r, 'latency_ms', '.3f')} | "
            f"{f(r, 'speedup_vs_naive', '.2f')}x | {f(r, 'tflops', '.2f')} | {f(r, 'gbps', '.1f')} | "
            f"{f(r, 'peak_mem_mib', '.1f')} | {f(r, 'max_abs_err', '.2e')} |"
        )
    return "\n".join(lines)


def _plt():
    import matplotlib

    matplotlib.use("Agg")  # works without a display (SSH, containers)
    import matplotlib.pyplot as plt

    return plt


def plot_bench(data, path):
    """Grouped bars: latency and throughput for every backend that passed, per shape."""
    import numpy as np

    plt = _plt()
    rows = [r for r in data["rows"] if r.get("latency_ms")]
    if not rows:
        print(f"  no timed results for {data['op']}; skipping bench chart")
        return None
    shapes = list(dict.fromkeys(r["shape"] for r in rows))
    backends = list(dict.fromkeys(r["backend"] for r in rows))
    key = SPECS[data["op"]].primary
    unit = {"tflops": "TFLOP/s", "gbps": "GB/s"}[key]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.8 / len(backends)
    for ax, metric, title in ((axes[0], "latency_ms", "Latency (lower is better)"),
                              (axes[1], key, f"Throughput, {unit} (higher is better)")):
        for i, b in enumerate(backends):
            vals = []
            for s in shapes:
                match = [r for r in rows if r["backend"] == b and r["shape"] == s]
                vals.append(match[0][metric] if match else float("nan"))
            bars = ax.bar(np.arange(len(shapes)) + i * width, vals, width, label=_label(data["op"], b))
            ax.bar_label(bars, labels=[f"{v:.3g}" if v == v else "" for v in vals], fontsize=7, padding=2)
        ax.set_xticks(np.arange(len(shapes)) + width * (len(backends) - 1) / 2)
        ax.set_xticklabels(shapes)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("ms")
    axes[1].set_ylabel(unit)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{data['op']}: backend comparison")
    fig.text(0.5, 0.01, _stamp(data["meta"]) + ("\n" + _excluded_note(data["rows"]) if _excluded_note(data["rows"]) else ""),
             ha="center", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roofline(data, path, peak_tflops=None, peak_gbps=None):
    """Arithmetic intensity (FLOP/byte) vs achieved TFLOP/s, with the device's measured roofline."""
    import numpy as np

    plt = _plt()
    rows = [r for r in data["rows"] if r.get("tflops")]
    if not rows:
        return None
    peaks = data["meta"].get("peaks") or {}
    peak_tflops = peak_tflops or peaks.get("tflops")
    peak_gbps = peak_gbps or peaks.get("gbps")

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    backends = list(dict.fromkeys(r["backend"] for r in rows))
    markers = ["o", "s", "^", "D", "v"]
    shapes = list(dict.fromkeys(r["shape"] for r in rows))
    for bi, b in enumerate(backends):
        for r in (x for x in rows if x["backend"] == b):
            ax.scatter(r["flops"] / r["bytes"], r["tflops"], color=f"C{bi}",
                       marker=markers[shapes.index(r["shape"]) % len(markers)], s=60,
                       label=_label(data["op"], b) if r is next(x for x in rows if x["backend"] == b) else None)
    for si, s in enumerate(shapes):  # legend entries explaining the marker shapes
        ax.scatter([], [], color="gray", marker=markers[si % len(markers)], s=40, label=f"shape: {s}")
    ai = np.logspace(-1, 4, 100)
    if peak_gbps:
        ax.plot(ai, np.minimum(ai * peak_gbps / 1000, peak_tflops or np.inf), "k--", alpha=0.5, label="roofline")
    elif peak_tflops:
        ax.axhline(peak_tflops, color="k", ls="--", alpha=0.5, label="peak compute")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte, ideal traffic)")
    ax.set_ylabel("achieved TFLOP/s")
    ax.set_title(f"{data['op']}: roofline", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    note = _stamp(data["meta"])
    if peak_gbps or peak_tflops:
        note += f"\nroof: {peak_gbps and round(peak_gbps)} GB/s, {peak_tflops and round(peak_tflops, 1)} TFLOP/s (measured on this device unless overridden)"
    else:
        note += "\npeaks unknown: pass --peak-tflops and --peak-gbps to draw the roofline"
    fig.text(0.5, 0.005, note, ha="center", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_report(op, results_dir="results", vis_dir="visualizations", peak_tflops=None, peak_gbps=None):
    data = load(op, results_dir)
    if data is None:
        print(f"No saved results for '{op}' in {results_dir}/ (run: python -m kernel_lab.bench.cli bench --op {op})")
        return
    table = markdown_table(data)
    (Path(results_dir) / f"bench_{op}.md").write_text(table + "\n")
    print(table)
    try:
        for p in (plot_bench(data, Path(vis_dir) / f"bench_{op}.png"),
                  plot_roofline(data, Path(vis_dir) / f"roofline_{op}.png", peak_tflops, peak_gbps)):
            if p:
                print(f"saved {p}")
    except ImportError:
        print("matplotlib is not installed, so charts were skipped (see SETUP.md). The table above is still valid.")
