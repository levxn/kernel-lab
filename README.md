# kernel-lab: SwapGPT

A small GPT-style language model where the three expensive operations (**attention**, **LayerNorm** and the
**MLP matrix multiply**) can each be swapped between several implementations: plain PyTorch, PyTorch's own
fused kernel, and hand-written [Triton](https://triton-lang.org) GPU kernels. Every implementation is
**checked against a reference for correctness**, **benchmarked**, and can be **dropped into a real training run**
so you can see what a faster kernel actually does to training.

It is built for learning. You can read the naive version of an operation next to its GPU kernel, run both,
see that they give the same answer, and see how much faster (or not) the kernel is.

![attention backends compared](docs/images/bench_attention.png)

## What you get

- A decoder-only Transformer trained on a tiny public dataset (tinyshakespeare, character level).
- A **backend registry**: an operation's implementation is picked by name, e.g. `--attn triton_flash`.
- A **correctness gate**: a backend that does not match the naive reference is never benchmarked or trained with.
- A **benchmark CLI** with bar charts and roofline charts.
- An **end-to-end comparison** that trains the same model with different backend mixes.
- A **live browser dashboard** to watch runs and compare them side by side.
- **Attention heatmaps** showing what each head of the trained model looks at.
- Works without a GPU or Triton: those parts are skipped with a clear message.

## Try it in a few minutes (any machine, no GPU needed)

```bash
# one-time setup: see SETUP.md (Python 3.10-3.12, PyTorch, then `pip install -e .`)
python -m kernel_lab.check_env      # what hardware and libraries were found
python -m kernel_lab.demo           # short training run + attention benchmark + charts
```

The demo writes three images to `visualizations/`: the loss curve, an attention heatmap, and a benchmark chart.
Full install instructions for CPU, Mac, NVIDIA and AMD are in **[SETUP.md](SETUP.md)**.

## Common commands

```bash
python -m kernel_lab.train --steps 1000                                  # train with all-naive backends
python -m kernel_lab.train --layernorm triton --matmul triton            # swap in the Triton kernels (GPU)
python -m kernel_lab.train --preset tiny --device cpu --steps 200        # small model, CPU only

python -m kernel_lab.bench.cli bench --op attention                      # correctness check + timing, one op
python -m kernel_lab.bench.cli bench --op all --flush-cache              # all ops, cold-cache timing
python -m kernel_lab.bench.cli report --all                              # redraw charts from saved results

python -m kernel_lab.e2e --steps 500                                     # same training, different backend mixes
python -m kernel_lab.dashboard                                           # live view at http://localhost:8000
python -m kernel_lab.viz --checkpoint results/checkpoint_<tag>.pt        # attention heatmap
pytest tests/ -q                                                         # every backend vs the reference
```

Useful settings: `--device`, `--dtype fp32|fp16|bf16`, `--preset default|tiny`, `--batch-size`.
Environment variables: `KERNEL_LAB_DEVICE` (force a device), `KERNEL_LAB_DATA` (dataset folder),
`KERNEL_LAB_HIDE_DEVICE=1` (leave the GPU name out of chart footers when you want to share them).

## The backends

Each op has a **ladder**: a numbered list of implementations of increasing sophistication (`level` 0 is the
reference). See [The kernel ladder](#the-kernel-ladder) below.

| op | backend | level | what it is | trainable |
|---|---|---|---|---|
| attention | `naive_pytorch` | 0 | the reference: scores, mask, softmax, weighted sum, all as separate PyTorch ops | yes |
| attention | `triton` | 1 | three Triton steps (batched matmul, causal softmax, batched matmul); builds the full T x T score matrix | yes (hybrid) |
| attention | `triton_two_pass` | 2 | one fused kernel, two passes over the keys; no T x T matrix in memory | no |
| attention | `triton_flash_noskip` | 3 | online softmax, visits every key block | no |
| attention | `triton_flash` | 4 | online softmax plus causal block skipping | yes (hybrid) |
| attention | `sdpa_pytorch` | reference | PyTorch's built-in fused `scaled_dot_product_attention` | yes |
| layernorm | `naive_pytorch` | 0 | the reference | yes |
| layernorm | `triton_3pass` | 1 | one fused kernel, three passes over each row | no |
| layernorm | `triton_2pass` | 2 | one statistics pass (chunk-merged mean/variance) plus a normalize pass | no |
| layernorm | `triton_row` | 3 | whole row held in registers, one read, one write | no |
| layernorm | `triton_tuned` | 4 | several rows per program, autotuned | no |
| layernorm | `triton` | reference | the trainable kernel: row in registers, own backward kernel | yes |
| matmul | `naive_pytorch` | 0 | `torch.matmul`, which is the vendor BLAS library (the ceiling, not a slow baseline) | yes |
| matmul | `triton_tile32` | 1 | tiled GEMM with small fixed 32x32 tiles | no |
| matmul | `triton_tile128` | 2 | fixed 128x128 tiles | no |
| matmul | `triton_grouped` | 3 | 128x128 tiles in grouped launch order for cache reuse | no |
| matmul | `triton` | 4 | autotuned tile shapes, own backward kernel | yes |

"Hybrid" means the forward pass is the Triton kernel and the backward pass is recomputed with plain PyTorch.
Backends that need a GPU (all `triton*`) are skipped automatically on machines without one. Backends without a
`level` (`sdpa_pytorch`, LayerNorm `triton`) are comparison lines, not steps of the ladder.

## The kernel ladder

For each op, `python -m kernel_lab.bench.cli bench --op <op>` also draws `visualizations/ladder_<op>.png`: latency
at each level, and how much each level gained over the one below it. Higher levels are **not guaranteed to be
faster**, and the charts show it when they are not.

![attention ladder](docs/images/ladder_attention.png)

Per-level write-ups with measured numbers and honest notes: [LayerNorm](docs/ladder/layernorm.md),
[matmul](docs/ladder/matmul.md), [attention](docs/ladder/attention.md). To add a level of your own, see
**[CONTRIBUTING.md](CONTRIBUTING.md)**: it is one file, one decorator, and the tests and benchmark pick it up
automatically.

## Results

All numbers below were measured on one GPU with a pre-release PyTorch/Triton build. **Treat them as one data
point, not a verdict**: other GPUs, drivers and library versions will give different numbers. See the caveats
below the tables. The benchmark uses fp16 and reports the median of 30 runs after warmup; every backend
listed passed the correctness check first.

### Attention

| backend | "model" shape | vs naive | "long" shape | vs naive | extra memory (model / long) |
|---|---|---|---|---|---|
| `naive_pytorch` | 0.225 ms | 1.00x | 1.329 ms | 1.00x | 36 / 133 MiB |
| `sdpa_pytorch` | 0.171 ms | 1.31x | 0.389 ms | 3.42x | 4 / 4 MiB |
| `triton` (3 steps) | 0.101 ms | 2.22x | 0.517 ms | 2.57x | 36 / 132 MiB |
| `triton_flash` | **0.051 ms** | **4.38x** | **0.125 ms** | **10.59x** | 4 / 4 MiB |

"model" is the size the default model uses (batch 32, 4 heads, 256 tokens, head size 64); "long" is 8 x 4 heads x
1024 tokens. The flash-style kernel is fastest and, like SDPA, uses almost no extra memory because it never
writes the T x T score matrix. The three-step Triton version is faster than naive but still pays for that matrix.

### LayerNorm and matmul

| op / shape | naive | Triton | Triton vs naive |
|---|---|---|---|
| LayerNorm, 8192 x 256 | 0.134 ms | 0.033 ms | 4.11x |
| LayerNorm, 8192 x 2048 | 0.532 ms | 0.059 ms | 8.99x |
| matmul, MLP up-projection (8192x256x1024) | 0.061 ms | 0.061 ms | 1.00x |
| matmul, MLP down-projection (8192x1024x256) | 0.053 ms | 0.066 ms | 0.80x |
| matmul, 2048 x 2048 x 2048 | 0.176 ms | 0.213 ms | 0.83x |

LayerNorm is a clear win: the Triton kernel reads each row once instead of making several passes. The matmul
reference is already a heavily tuned vendor library, so a hand-written kernel landing at 0.8x to 1.0x of it is a
good result, not a failure.

![LayerNorm and matmul](docs/images/bench_layernorm.png)
![matmul](docs/images/bench_matmul.png)

### Does a faster kernel make training faster?

Same model, data and seed, 500 steps in fp32. All four runs train the same model (validation loss 2.0510 to 2.0511).

| run | attention / layernorm / matmul | ms/step | vs naive | peak memory |
|---|---|---|---|---|
| naive-all | naive / naive / naive | 33.3 | 1.00x | 1016 MiB |
| bench-best | triton_flash / triton / naive | 34.4 | 0.97x | 794 MiB |
| native-mix | sdpa / triton / naive | 35.1 | 0.95x | 753 MiB |
| all-Triton | triton_flash / triton / triton | 36.2 | 0.92x | 794 MiB |

![end-to-end comparison](docs/images/e2e_summary.png)

**The honest takeaway:** the kernels that win in the benchmark (up to 10x for attention, 9x for LayerNorm) do
not make this model's training faster here; the fused mixes are slightly slower per step, but they use 22% to
26% less memory. We did not profile this, but a training step also includes the backward pass and many other
operations, and some of the fast kernels only speed up the forward pass (the attention backward is recomputed
in PyTorch). A microbenchmark and a training run answer different questions, which is exactly why this
project measures both.

### What the model learns

![attention heatmap](docs/images/attention_heatmap.png)

Each panel is one attention head of the last layer on the text "To be, or not to be, that is the question:". Rows
are the current character, columns are the characters it attends to. Nothing is above the diagonal because a
character cannot look at the future. Some heads follow the diagonal (they mostly look at the previous
characters); some spread their attention more widely.

### Caveats

- **Single runs.** Each number is one measurement (the median of 30 timed repetitions), with no spread across
  separate runs. In 2 of 6 repeated runs the naive attention at the small
  shape came out about 1.8x slower than in the others, so treat small differences (a few percent) as noise.
- **Different precisions.** Benchmarks run in fp16, the end-to-end comparison in fp32. The ranking could change
  in fp16 or bf16 training; that was not measured.
- **Warm caches.** Benchmarks keep data in the GPU's caches by default, so some "GB/s" figures can exceed the
  device's real memory bandwidth. `--flush-cache` clears the caches before each timed call for cold-memory numbers.
- **Attention TFLOP/s** counts the full T x T work, but the flash kernel skips about half of it (the masked
  half), so its real efficiency is lower than the number shown. The speedups are the reliable column.
- Built against pre-release library versions, so some results (for example how SDPA performs) may be specific
  to this software stack.

## How it works

```
  model.py ──asks the registry for──▶  "attention"/"triton_flash"   "layernorm"/"triton"   "matmul"/"naive_pytorch"
                                                    │                       │                        │
  kernel_lab/ops/<op>/*.py   each file registers a function with @register_backend(op, name, tier, ...)
                                                    │
  bench/harness.py  runs every registered backend, checks it against `naive_pytorch`, then times it
  train.py          builds the model with the backends you name, after the same correctness check
  tests/            run every registered backend through the same checks automatically
```

The contract for each op (shapes, dtypes, tolerance, what "tier" means) is written at the top of
`kernel_lab/ops/<op>/base.py`. **Tier 1** means forward only (benchmark-only), **tier 2** means it also has a
backward pass and can be used for training.

## Add your own backend

1. Read the contract in `kernel_lab/ops/<op>/base.py` (for example `layernorm`).
2. Create a file, for example `kernel_lab/ops/layernorm/my_kernel.py`:
   ```python
   from kernel_lab.registry import register_backend

   @register_backend("layernorm", "my_kernel", tier=1, description="what is different about it")  # add level=N to put it on the ladder
   def layernorm(x, weight, bias, eps=1e-5):
       ...  # same signature and shapes as the reference
   ```
   Use `gpu_only=True` if it cannot run on CPU tensors.
3. Make sure it gets imported: add a line to `kernel_lab/ops/__init__.py` (GPU-only Triton files go in the
   guarded `_load_triton_backend(...)` block there).
4. Run `pytest tests/ -q`. Your backend is picked up automatically and compared with the reference.
5. Run `python -m kernel_lab.bench.cli bench --op layernorm` to see where it lands.
6. To train with it, give it a backward pass (`tier=2`, for example through `torch.autograd.Function`) and run
   `python -m kernel_lab.train --layernorm my_kernel`.

A backend that fails its correctness check is listed as failed and is never timed or trained with.

## Repository map

```
kernel_lab/
  registry.py  config.py  model.py  data.py  train.py  check_env.py
  ops/{attention,layernorm,matmul}/     one file per backend, plus base.py (the contract)
  bench/{harness,report,cli,ops_spec}.py   correctness gate, timing, charts, shapes
  dashboard.py  viz.py  e2e.py  demo.py
tests/                  correctness, gradient, registry, dashboard and helper tests
docs/images/            charts used in the docs
SETUP.md  WALKTHROUGH.md  CONTRIBUTING.md
.github/                CI workflow (CPU-only) and the pull request template
docs/ladder/            per-level write-ups
```

## Limitations

- Triton kernels need an NVIDIA or AMD GPU on Linux. Without one, everything else still works.
- Developed and tested on Linux, on a GPU and in CPU-only mode. The Apple-silicon (`mps`) and NVIDIA paths are
  written to work but have not been tested by the author.
- The model is tiny on purpose; the point is the kernels and the measurements, not language-model quality.
- Backward passes are written for LayerNorm and matmul; attention trains through a hybrid backward.

## Learn more

**[WALKTHROUGH.md](WALKTHROUGH.md)** explains the ideas in plain language: what a kernel is, why LayerNorm
speeds up so much, why a hand-written matmul lands near the vendor library, and what "flash attention" changes.

## License

See [LICENSE](LICENSE).
