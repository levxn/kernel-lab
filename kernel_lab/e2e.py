"""End-to-end comparison: the same training run with different backend mixes.

    python -m kernel_lab.e2e --steps 1000
    python -m kernel_lab.e2e --steps 1000 --extra "attn=triton_flash,layernorm=triton"
    python -m kernel_lab.e2e --ladder attention --steps 300    # one training run per level of one op

A fast kernel in a micro-benchmark does not always make training faster (the other layers, the backward
pass and launch overhead all matter), so this runs real training with the same seed, data and steps
and compares tokens/second, step time, peak memory and the loss curve.

Runs compared:
    naive-all    every op uses naive_pytorch (the baseline)
    bench-best   per op, the fastest trainable backend in results/bench_<op>.json (run `bench` first)
    native-mix   PyTorch's own fused attention + Triton LayerNorm + vendor-BLAS matmul (if available)
    any --extra  mixes you ask for, e.g. --extra "attn=triton_flash"
"""

import argparse
import json
import textwrap
from pathlib import Path

import torch

from kernel_lab import train
from kernel_lab.bench import harness, report
from kernel_lab.bench.ops_spec import SPECS
from kernel_lab.config import get_device
from kernel_lab.ops.common import DTYPES, REFERENCE
from kernel_lab.registry import get_ladder, list_backends

OPS = {"attn": "attention", "layernorm": "layernorm", "matmul": "matmul"}


def pick_best(op, results_dir="results"):
    """Fastest trainable (tier 2), currently registered backend for `op` from saved benchmark results.
    Latencies are summed over the op's non-large shapes. Returns (backend_name, note)."""
    data = report.load(op, results_dir)
    if data is None:
        return REFERENCE, f"no results/bench_{op}.json (run the bench command first), using {REFERENCE}"
    shapes = [s["name"] for s in SPECS[op].shapes if not s["large"]]
    registered = list_backends(op)
    totals = {}
    for row in data["rows"]:
        if row["shape"] in shapes and row["status"] in ("ok", "reference") and row.get("latency_ms"):
            name = row["backend"]
            if name in registered and registered[name]["tier"] >= 2:
                lat, count = totals.get(name, (0.0, 0))
                totals[name] = (lat + row["latency_ms"], count + 1)
    complete = {n: lat for n, (lat, count) in totals.items() if count == len(shapes)}
    if not complete:
        return REFERENCE, f"no usable benchmark rows, using {REFERENCE}"
    best = min(complete, key=complete.get)
    return best, f"fastest in the {data['meta']['dtype']} benchmark"


def parse_mix(text):
    """'attn=triton_flash,layernorm=triton' -> {'attn': 'triton_flash', 'layernorm': 'triton'}"""
    mix = {}
    for part in text.split(","):
        key, _, value = part.partition("=")
        if key.strip() not in OPS or not value:
            raise SystemExit(f"Bad --extra '{text}'. Use e.g. attn=triton_flash,layernorm=triton (keys: {', '.join(OPS)})")
        mix[key.strip()] = value.strip()
    return mix


def build_configs(extras, results_dir="results"):
    """Ordered {name: {attn, layernorm, matmul}} with duplicates removed."""
    naive = {k: REFERENCE for k in OPS}
    configs = {"naive-all": naive}

    best, notes = {}, []
    for key, op in OPS.items():
        best[key], note = pick_best(op, results_dir)
        notes.append(f"  {op}: {best[key]} ({note})")
    print("bench-best choice:\n" + "\n".join(notes))
    configs["bench-best"] = best

    native = dict(naive)
    if "sdpa_pytorch" in list_backends("attention"):
        native["attn"] = "sdpa_pytorch"
    if "triton" in list_backends("layernorm"):
        native["layernorm"] = "triton"
    configs["native-mix"] = native

    for text in extras:
        configs["extra:" + text] = {**naive, **parse_mix(text)}

    unique, seen = {}, set()
    for name, mix in configs.items():
        signature = tuple(mix[k] for k in OPS)
        if signature in seen:
            print(f"(skipping '{name}': identical to an earlier configuration)")
            continue
        seen.add(signature)
        unique[name] = mix
    return unique


def build_ladder_configs(op, on_gpu):
    """For one op: the reference, every trainable level of its ladder, and any trainable comparison backends
    (those without a level), each swapped into an otherwise all-naive model. Keys look like 'L3_triton_flash'."""
    key = next(k for k, v in OPS.items() if v == op)
    naive = {k: REFERENCE for k in OPS}

    def usable(info):
        return info["tier"] >= 2 and not (info.get("gpu_only") and not on_gpu)

    configs = {}
    for level, name, info in get_ladder(op):
        if usable(info):
            configs[f"L{level}_{name}"] = {**naive, key: name}
    for name, info in sorted(list_backends(op).items()):
        if info.get("level") is None and usable(info):
            configs[f"ref_{name}"] = {**naive, key: name}
    return configs


def load_saved_runs(results_dir="results", ladder_op=None):
    """Finished runs from results/train_e2e_*.json, reference first. Used by --replot (no training).
    With ladder_op, only that op's ladder runs are returned; otherwise the ladder runs are left out."""
    prefix = f"e2e_ladder_{ladder_op}_"
    runs = {}
    for path in sorted(Path(results_dir).glob("train_e2e_*.json")):
        record = json.loads(path.read_text())
        tag = record["tag"]
        if ladder_op:
            if tag.startswith(prefix):
                runs[tag[len(prefix):]] = record
        elif not tag.startswith("e2e_ladder_"):
            runs[tag[len("e2e_"):]] = record
    first = f"L0_{REFERENCE}" if ladder_op else "naive_all"
    return dict(sorted(runs.items(), key=lambda kv: (kv[0] != first, kv[0])))


def plot_summary(results, meta, steps, path, title="End-to-end training comparison"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    colors = [f"C{i}" for i in range(len(names))]
    base = results[names[0]]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    panels = [("tok_s", "Throughput (tokens / second), higher is better", "{:,.0f}"),
              ("ms_per_step", "Step time (ms), lower is better", "{:.1f}"),
              ("peak_mem_mib", "Peak GPU memory (MiB), lower is better", "{:,.0f}")]
    for ax, (key, panel_title, f) in zip(axes.flat, panels):
        values = [results[n][key] or 0 for n in names]
        bars = ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)))
        many = len(names) > 4
        wrapped = ["\n".join(textwrap.wrap(n.replace("_", " "), 14 if many else 18)) for n in names]  # long names wrap
        ax.set_xticklabels(wrapped, rotation=30 if many else 0, ha="right" if many else "center", fontsize=7 if many else 8)
        ax.set_title(panel_title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        for bar, n, v in zip(bars, names, values):
            label = f.format(v) if v else "n/a"
            if n != names[0] and v and base[key]:
                label += f"\n({v / base[key]:.2f}x)"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label, ha="center", va="bottom", fontsize=8)
        ax.margins(y=0.18)

    ax = axes[1][1]
    for n, c in zip(names, colors):
        ax.plot(results[n]["steps"], results[n]["train_loss"], color=c, label=n, linewidth=max(1.2, 3.5 - 0.7 * names.index(n)))
    ax.set_title("Training loss (curves should overlap)", fontsize=10)
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    worst = max((abs(results[n]["val_loss"] - base["val_loss"]) for n in names[1:]), default=0.0)
    fig.suptitle(title + f"\nlargest validation-loss difference vs {names[0]}: {worst:.4f}", fontsize=12)
    fig.text(0.5, 0.005, f"{report._stamp(meta)} | {steps} steps", ha="center", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def markdown_table(results):
    names = list(results)
    base = results[names[0]]
    lines = ["| run | attention / layernorm / matmul | ms/step | tokens/s | vs naive | peak MiB | final train loss | val loss |",
             "|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = results[n]
        a = r["args"]
        lines.append(f"| {n} | {a['attn']} / {a['layernorm']} / {a['matmul']} | {r['ms_per_step']:.1f} | {r['tok_s']:,.0f} | "
                     f"{r['tok_s'] / base['tok_s']:.2f}x | {r['peak_mem_mib'] if r['peak_mem_mib'] is None else round(r['peak_mem_mib'])} | "
                     f"{r['train_loss'][-1]:.4f} | {r['val_loss']:.4f} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare real training runs with different backend mixes.")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--preset", default="default")
    p.add_argument("--dtype", default="fp32", choices=list(DTYPES))
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--ladder", choices=["attention", "layernorm", "matmul"], default=None,
                   help="train once per level of this op (everything else naive) to see what each level does in real training")
    p.add_argument("--replot", action="store_true", help="only rebuild the table and chart from saved runs (trains nothing)")
    p.add_argument("--extra", action="append", default=[], metavar="MIX", help='e.g. "attn=triton_flash,layernorm=triton"')
    args = p.parse_args(argv)

    out_path = f"visualizations/e2e_ladder_{args.ladder}.png" if args.ladder else "visualizations/e2e_summary.png"
    title = f"Training with each {args.ladder} level (all other ops naive)" if args.ladder else "End-to-end training comparison"
    if args.replot:
        results = load_saved_runs(ladder_op=args.ladder)
        if len(results) < 2:
            raise SystemExit("Need at least two saved runs (results/train_e2e_*.json). Run e2e without --replot first.")
        bench = report.load("attention")
        meta = dict(bench["meta"]) if bench else harness.collect_meta(torch.device("cpu"), torch.float32)
        print(markdown_table(results))
        first = next(iter(results.values()))["args"]
        steps = first["steps"]
        meta["dtype"] = first["dtype"]  # the training dtype, not the benchmark file's
        meta["flush_cache"] = False
        meta["timestamp"] = "redrawn from saved runs"
        try:
            plot_summary(results, meta, steps, out_path, title)
        except ImportError:
            print("matplotlib is not installed, so the chart was skipped (see SETUP.md).")
        return

    if args.ladder:
        configs = build_ladder_configs(args.ladder, get_device(args.device).type == "cuda")
    else:
        configs = build_configs(args.extra)
    if len(configs) < 2:
        raise SystemExit("Only one distinct configuration, nothing to compare. Run the bench command first "
                         "(python -m kernel_lab.bench.cli bench --op all) or pass --extra.")

    results = {}
    for name, mix in configs.items():
        print(f"\n===== {name}: attn={mix['attn']} layernorm={mix['layernorm']} matmul={mix['matmul']} =====")
        tag = "e2e_" + (f"ladder_{args.ladder}_" if args.ladder else "") + "".join(c if c.isalnum() else "_" for c in name)
        run_args = ["--attn", mix["attn"], "--layernorm", mix["layernorm"], "--matmul", mix["matmul"],
                    "--steps", str(args.steps), "--batch-size", str(args.batch_size), "--preset", args.preset,
                    "--dtype", args.dtype, "--seed", str(args.seed), "--tag", tag]
        if args.device:
            run_args += ["--device", args.device]
        results[name] = train.main(run_args)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = get_device(args.device)
    meta = harness.collect_meta(device, DTYPES[args.dtype])
    print("\n" + markdown_table(results))
    Path("results").mkdir(exist_ok=True)
    Path("results/e2e_ladder_%s.json" % args.ladder if args.ladder else "results/e2e.json").write_text(json.dumps({"meta": meta, "steps": args.steps, "runs": {
        n: {k: v for k, v in r.items() if k != "args"} | {"args": {k: r["args"][k] for k in ("attn", "layernorm", "matmul")}}
        for n, r in results.items()}}, indent=2))
    try:
        plot_summary(results, meta, args.steps, out_path, title)
    except ImportError:
        print("matplotlib is not installed, so the chart was skipped (see SETUP.md). The table above is still valid.")


if __name__ == "__main__":
    main()
