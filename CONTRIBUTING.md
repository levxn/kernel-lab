# Contributing a level to the kernel ladder

Every operation (attention, LayerNorm, matmul) has a **ladder**: a list of implementations of increasing
sophistication. A new **level** is one file with one decorator. You do not need to touch the model, the trainer
or any other operation, and the tests and benchmark pick your level up automatically.

Existing levels and their write-ups: [docs/ladder/layernorm.md](docs/ladder/layernorm.md),
[matmul.md](docs/ladder/matmul.md), [attention.md](docs/ladder/attention.md).

## What a level is

- **`level`** is the position on the ladder: `0` is the reference (`naive_pytorch`), higher means "more optimized
  than the level below". Each op has exactly one backend per level number.
- **`tier`** is something different: `1` = forward only (benchmark-only), `2` = also has a backward pass, so it
  can be used for training. A level may stay tier 1 (a complete contribution). To make one trainable, run its
  forward function through a shared helper: `HybridAttention` (`ops/attention/triton_kernel.py`),
  `HybridLayerNorm` (`ops/layernorm/_hybrid.py`), or, for matmul, a small `torch.autograd.Function` as in
  `ops/matmul/triton_tiles.py`. The gradient tests then check it automatically.
- A backend with no `level` (for example PyTorch's own fused attention) is not a step of the ladder; it is drawn
  as a dashed reference line.
- A higher level is **not guaranteed to be faster**. If your idea does not help on your hardware, that is a
  useful result: write it up honestly.

## Steps

1. **Pick the op and the level number.** See what exists:
   ```bash
   python -c "from kernel_lab.registry import get_ladder; print([(l, n) for l, n, _ in get_ladder('layernorm')])"
   ```
   Use an unused number. If your level belongs between two existing ones, open an issue first so the numbers
   can be reordered.
2. **Read the contract** at the top of `kernel_lab/ops/<op>/base.py` (shapes, dtypes, tolerances).
3. **Write the backend**, for example `kernel_lab/ops/layernorm/my_level.py`:
   ```python
   from kernel_lab.registry import register_backend

   @register_backend("layernorm", "my_level", tier=1, level=5, gpu_only=True,
                     description="one line: what is different")
   def layernorm(x, weight, bias, eps=1e-5):
       ...
   ```
   Start the file with a docstring that explains **what changed from the level below and why it should be
   faster**, and what you expect the effect to be. That text becomes part of the write-up. Use `gpu_only=True`
   for Triton kernels (they are skipped automatically on machines without a GPU).
4. **Register the import** with one line in `kernel_lab/ops/__init__.py` (inside the guarded Triton block for
   GPU-only files).
5. **Run the tests.** Your backend is compared with the reference at several shapes and dtypes with no extra
   code:
   ```bash
   pytest tests/ -q
   ```
   `tests/test_ladder.py` also checks that your level number is unique and the reference stays at level 0.
   If your backend is tier 2, `tests/test_gradients.py` compares its gradients with the reference too.
   The first run compiles the Triton kernels, which can take several minutes; later runs reuse them.
6. **Benchmark it** and look at the ladder chart:
   ```bash
   python -m kernel_lab.bench.cli bench --op layernorm
   ```
   If your level is tier 2, also try it in real training: `python -m kernel_lab.e2e --ladder layernorm --steps 300`.
   Run it two or three times. Small kernels can vary from run to run (we have seen the same code measure up to
   1.8x apart in separate runs), so compare runs before drawing conclusions.
7. **Write it up** in a few paragraphs in `docs/ladder/<op>.md`: what changed, what you expected, what you
   measured (paste the table row), and an honest note if it did not help.
8. **Open a pull request** and fill in the checklist.

## Rules

- **Correctness first.** A backend that does not match the reference within the tolerance is marked failed and
  is never timed or trained with. Fix correctness before looking at speed.
- **Keep it readable.** This repository is for learning. Prefer a clear kernel with comments over a clever one.
- **Honest numbers.** Say which GPU class, dtype and library versions your numbers come from, and whether the
  caches were warm (the default) or cleared (`--flush-cache`).
- **Triton only.** No CUDA or HIP source files.
- **Keep personal and hardware details out of committed files** (host names, machine specs). Charts can hide the
  device name with `KERNEL_LAB_HIDE_DEVICE=1`.

## Running without a GPU

Everything except the Triton kernels works on a CPU. `pytest tests/ -q` skips Triton backends automatically
when no supported GPU is present, and CI runs exactly that. Because CI has no GPU, GPU results rely on the
benchmark output you paste into the pull request.

## Level ideas that are well scoped

- **LayerNorm:** fuse a residual add into the kernel; a variant that keeps the statistics in a wider type.
- **Matmul:** different `BLOCK_K` or software-pipelining depth (`num_stages`); split-K for tall-skinny shapes;
  a persistent kernel that keeps programs resident and loops over tiles.
- **Attention:** a block-size choice per head size; a fused Triton backward kernel (every level currently trains through a shared hybrid backward);
  grouped-query attention.
- **Any op:** a level that works on shapes the current ones reject (for example head sizes that are not a power
  of two).
