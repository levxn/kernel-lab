# Setup

Pick the section that matches your machine. Everything runs from the repository root.
You do **not** need a GPU, and you do **not** need Triton, to use most of this project.

| Your machine | What you can run |
|---|---|
| Any computer, CPU only | model, training (use `--preset tiny`), naive + PyTorch backends, benchmarks, charts |
| Mac (Apple silicon or Intel) | same as CPU; Apple GPU is used automatically for training (`mps`) |
| NVIDIA GPU | everything, including the Triton kernels |
| AMD GPU (ROCm, Linux) | everything, including the Triton kernels |

Triton only exists for NVIDIA and AMD GPUs on Linux. If it is missing, the Triton backends are
skipped with a message and everything else keeps working.

## 1. Python 3.12 environment (no root needed)

Use Python 3.10-3.12. The newest Python versions often have no torch/triton wheels yet, so the
easiest way to get a good one is [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # then restart your shell
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate                            # Windows: .venv\Scripts\activate
```

(If you already have Python 3.10-3.12, `python3 -m venv .venv` works too; then use `pip`
instead of `uv pip` below.)

## 2. Install PyTorch (choose ONE)

**CPU only, or Mac**
```bash
uv pip install torch
```

**NVIDIA GPU** (check https://pytorch.org/get-started/locally/ for the current CUDA tag)
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install triton
```

**AMD GPU (ROCm, Linux)**

The PyTorch ROCm wheel brings its own ROCm libraries and a matching Triton. Pick the wheel index
that matches your GPU architecture:
1. Find your architecture: `rocminfo | grep gfx` (it prints something like `gfxNNNN`).
2. Browse https://rocm.nightlies.amd.com/v2/ and choose the folder that covers that architecture.
3. Install from it:
```bash
uv pip install --pre torch triton --index-url https://rocm.nightlies.amd.com/v2/<folder-for-your-gpu>/
```
Alternatively use the ROCm wheels listed at https://pytorch.org/get-started/locally/.

Container note: the container needs access to the GPU (`/dev/kfd` and `/dev/dri`).

## 3. Install the project

```bash
uv pip install numpy matplotlib pytest
uv pip install -e .
```

## 4. Check it works

```bash
python -m kernel_lab.check_env
```
It tells you which backend it found (cuda, rocm, mps or cpu-only), every GPU, and whether Triton
is usable.

Then try a short training run:
```bash
python -m kernel_lab.train --steps 200                 # GPU
python -m kernel_lab.train --preset tiny --device cpu --steps 200    # any laptop
```
The loss should go down (from about 4.2 towards 2.5 or lower), and `visualizations/loss_curve.png`
is written.

## Sharing charts without your hardware details

Benchmark and comparison charts stamp the GPU name and the torch build (which can contain `+rocm...`
or `+cu...`) in their footer. To hide both, set `KERNEL_LAB_HIDE_DEVICE=1` when drawing:
```bash
KERNEL_LAB_HIDE_DEVICE=1 python -m kernel_lab.bench.cli report --all   # redraw from saved results
KERNEL_LAB_HIDE_DEVICE=1 python -m kernel_lab.e2e --steps 1000         # the comparison chart
```

## Troubleshooting

- **Two GPUs, wrong one used** (for example an integrated GPU as well as a discrete one): run
  `export HIP_VISIBLE_DEVICES=0` (AMD) or `export CUDA_VISIBLE_DEVICES=0` (NVIDIA) with the
  index shown by `check_env`, or pass `--device cuda:0`.
- **Triton needs a C compiler** (`gcc`). Install it with your package manager
  (e.g. `dnf install gcc gcc-c++` or `apt install build-essential`).
- A `_POSIX_C_SOURCE redefined` warning the first time a Triton kernel compiles is harmless.
- Triton kernels must be in real `.py` files; they cannot be defined in a `python -` heredoc.
- **Out of GPU memory**: use `--preset tiny` and/or a smaller `--batch-size`.
- **Dataset download fails**: the error message tells you which file to download by hand.
