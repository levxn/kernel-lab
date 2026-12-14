"""Train SwapGPT on tinyshakespeare with any combination of backends.

    python -m kernel_lab.train --steps 300
    python -m kernel_lab.train --attn naive_pytorch --layernorm naive_pytorch --matmul naive_pytorch
    python -m kernel_lab.train --preset tiny --device cpu --steps 200      # no GPU needed

Writes visualizations/loss_curve.png and results/train_<tag>.json (and a checkpoint).
"""

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from kernel_lab.bench.harness import gate_backend
from kernel_lab.config import BackendConfig, get_device, get_preset, synchronize
from kernel_lab.data import CharData
from kernel_lab.model import SwapGPT
from kernel_lab.registry import list_backends


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attn", default="naive_pytorch")
    p.add_argument("--layernorm", default="naive_pytorch")
    p.add_argument("--matmul", default="naive_pytorch")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=None, help="context length (default: from preset)")
    p.add_argument("--preset", default="default", help="model size: default or tiny")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--device", default=None, help="e.g. cuda, cuda:0, mps, cpu (default: auto)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--tag", default=None, help="name used for the results files (default: device + backends)")
    p.add_argument("--no-live", action="store_true", help="do not write the live log used by the dashboard")
    return p.parse_args(argv)


class LiveLog:
    """Appends one JSON line per event to results/live_<tag>.jsonl so the dashboard can show the run live."""

    def __init__(self, path, enabled=True):
        self.path, self.enabled = Path(path), enabled
        if enabled:
            self.path.parent.mkdir(exist_ok=True)
            self.path.write_text("")  # start fresh

    def write(self, **record):
        if self.enabled:
            with open(self.path, "a") as f:
                f.write(json.dumps(record) + "\n")


def check_backends(backends):
    """Fail early, with a friendly message, if a requested backend does not exist."""
    for op, name in (("attention", backends.attn), ("layernorm", backends.layernorm), ("matmul", backends.matmul)):
        available = list_backends(op)
        if name not in available:
            raise SystemExit(f"No backend '{name}' for {op}. Available: {', '.join(sorted(available))}")


def gate_backends(backends, device, amp_dtype):
    """Refuse to train with a backend that has no backward pass or fails its correctness check."""
    dtypes = [torch.float32] + ([amp_dtype] if amp_dtype else [])
    for op, name in (("attention", backends.attn), ("layernorm", backends.layernorm), ("matmul", backends.matmul)):
        if list_backends(op)[name]["tier"] < 2:
            raise SystemExit(
                f"Backend '{name}' ({op}) is forward-only (tier 1), so it cannot be used for training. "
                f"You can still benchmark it: python -m kernel_lab.bench.cli bench --op {op}"
            )
        ok, msg = gate_backend(op, name, device, dtypes)
        if not ok:
            raise SystemExit(f"Refusing to train: backend '{name}' ({op}) failed its correctness check: {msg}")
        print(f"correctness gate: {op}/{name}: {msg}")


@torch.no_grad()
def estimate_val_loss(model, data, args, device, amp_ctx, n_batches=20):
    model.eval()
    gen = torch.Generator().manual_seed(0)  # same validation batches for every run
    losses = []
    for _ in range(n_batches):
        x, y = data.get_batch("val", args.batch_size, model.cfg.block_size, gen)
        with amp_ctx():
            _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save_loss_curve(steps, losses, title, path):
    try:
        import matplotlib

        matplotlib.use("Agg")  # no display needed
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the loss curve image (see SETUP.md).")
        return
    plt.figure(figsize=(7, 4))
    plt.plot(steps, losses)
    plt.xlabel("step")
    plt.ylabel("training loss")
    plt.title(title, fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


def main(argv=None):
    args = parse_args(argv)
    backends = BackendConfig(attn=args.attn, layernorm=args.layernorm, matmul=args.matmul)
    check_backends(backends)

    device = get_device(args.device)
    if device.type == "cpu" and args.dtype == "fp16":
        raise SystemExit("fp16 is not supported on CPU. Use --dtype fp32 (or bf16).")

    torch.manual_seed(args.seed)
    data = CharData()
    overrides = {"vocab_size": data.vocab_size}
    if args.block_size:
        overrides["block_size"] = args.block_size
    cfg = get_preset(args.preset, **overrides)
    model = SwapGPT(cfg, backends).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  dtype={args.dtype}  preset={args.preset}  params={n_params / 1e6:.2f}M")
    print(f"backends: attn={args.attn} layernorm={args.layernorm} matmul={args.matmul}")

    # Mixed precision: fp16 needs a gradient scaler, bf16 does not.
    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    amp_ctx = (lambda: torch.autocast(device.type, dtype=amp_dtype)) if amp_dtype else nullcontext
    scaler = torch.amp.GradScaler(device.type, enabled=(args.dtype == "fp16" and device.type == "cuda"))

    gate_backends(backends, device, amp_dtype)

    tag = args.tag or f"{device.type}_{args.attn}-{args.layernorm}-{args.matmul}"
    live = LiveLog(Path("results") / f"live_{tag}.jsonl", enabled=not args.no_live)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    live.write(type="start", tag=tag, device=str(device), device_name=device_name, dtype=args.dtype,
               preset=args.preset, attn=args.attn, layernorm=args.layernorm, matmul=args.matmul,
               params=n_params, steps=args.steps, batch_size=args.batch_size, block_size=cfg.block_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)  # same batches for the same seed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    steps_logged, losses_logged = [], []
    ms_logged, mem_last = [], None
    window_loss, window_time, window_n = 0.0, 0.0, 0
    tokens_per_step = args.batch_size * cfg.block_size

    for step in range(1, args.steps + 1):
        x, y = data.get_batch("train", args.batch_size, cfg.block_size, gen)
        x, y = x.to(device), y.to(device)

        synchronize(device)
        t0 = time.perf_counter()
        with amp_ctx():
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        synchronize(device)
        dt = time.perf_counter() - t0
        if step == 1 and device.type == "cuda":
            # Step 1 includes kernel compilation/autotuning, which temporarily allocates scratch memory.
            # Forget that peak so "peak mem" reflects steady-state training.
            torch.cuda.reset_peak_memory_stats(device)

        window_loss += loss.item()
        window_time += dt
        window_n += 1
        if step % args.log_every == 0 or step == args.steps:
            avg_loss, avg_dt = window_loss / window_n, window_time / window_n
            mem_mib = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
            mem = f"{mem_mib:.0f} MiB" if mem_mib is not None else "n/a"
            ms_logged.append(avg_dt * 1000)
            mem_last = mem_mib
            print(
                f"step {step:5d} | loss {avg_loss:.4f} | {avg_dt * 1000:7.1f} ms/step | "
                f"{tokens_per_step / avg_dt:10.0f} tok/s | peak mem {mem}"
            )
            live.write(type="step", step=step, loss=avg_loss, ms=avg_dt * 1000, tok_s=tokens_per_step / avg_dt, mem_mib=mem_mib)
            steps_logged.append(step)
            losses_logged.append(avg_loss)
            window_loss, window_time, window_n = 0.0, 0.0, 0

    val_loss = estimate_val_loss(model, data, args, device, amp_ctx)
    print(f"validation loss: {val_loss:.4f}")
    live.write(type="end", val_loss=val_loss)

    # Sample a little text: after training it should look vaguely like Shakespeare, not noise.
    start = torch.zeros((1, 1), dtype=torch.int64, device=device)
    sample = data.decode(model.generate(start, 200)[0].tolist())
    print("--- sample ---\n" + sample + "\n--------------")

    title = f"{tag}  ({device}, {args.dtype})"
    save_loss_curve(steps_logged, losses_logged, title, Path("visualizations") / "loss_curve.png")

    Path("results").mkdir(exist_ok=True)
    steady = ms_logged[1:] or ms_logged  # skip the first window: it includes compilation / autotuning
    ms_per_step = statistics.median(steady)
    record = {
        "tag": tag,
        "args": vars(args),
        "device": str(device),
        "params": n_params,
        "steps": steps_logged,
        "train_loss": losses_logged,
        "val_loss": val_loss,
        "ms_per_step": ms_per_step,
        "tok_s": tokens_per_step / (ms_per_step / 1000),
        "peak_mem_mib": mem_last,
    }
    out = Path("results") / f"train_{tag}.json"
    out.write_text(json.dumps(record, indent=2))
    torch.save({"model": model.state_dict(), "cfg": cfg, "backends": backends}, Path("results") / f"checkpoint_{tag}.pt")
    print(f"saved {out}")

    try:  # a drawing problem must never fail a finished training run
        from kernel_lab.viz import save_attention_heatmap

        save_attention_heatmap(model, data, device, Path("visualizations") / "attention_heatmap.png", title=title)
    except Exception as e:
        print(f"(skipped attention heatmap: {type(e).__name__}: {e})")
    return record


if __name__ == "__main__":
    main()
