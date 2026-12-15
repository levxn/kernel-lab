"""A one-command tour that works on any machine (no GPU, no Triton needed).

    python -m kernel_lab.demo

It (1) trains a tiny GPT for a short while, (2) benchmarks naive vs PyTorch's fused attention on small
shapes, checking that both give the same answer, and (3) saves charts. Takes a few minutes on a CPU
(well under a minute of that on a GPU).
"""

import torch

from kernel_lab import train
from kernel_lab.bench import harness, report
from kernel_lab.config import get_device


def main():
    device = get_device()
    print(f"Using device: {device}\n")

    print("== Step 1/2: train a tiny GPT on Shakespeare ==")
    steps = "100" if device.type == "cpu" else "300"
    train.main(["--preset", "tiny", "--steps", steps, "--batch-size", "16", "--log-every", "25",
                "--tag", "demo", "--no-live"])

    print("\n== Step 2/2: benchmark attention backends (each is checked against the naive reference first) ==")
    dtype = torch.float32
    rows = harness.run_op("attention", device, dtype, include_large=False, warmup=2, iters=5)
    meta = harness.collect_meta(device, dtype)
    meta["peaks"] = harness.measure_peaks(device, dtype)
    harness.save_results("attention", meta, rows)
    report.generate_report("attention")

    print("\nDone. Look at:")
    print("  visualizations/loss_curve.png         how the model learned")
    print("  visualizations/attention_heatmap.png  what each attention head looks at")
    print("  visualizations/bench_attention.png    naive vs fused attention")
    print("Next: SETUP.md explains how to enable the Triton GPU kernels; README.md explains how to add your own backend.")


if __name__ == "__main__":
    main()
