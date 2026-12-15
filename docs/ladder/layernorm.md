# LayerNorm ladder

![LayerNorm ladder](../images/ladder_layernorm.png)

All numbers: fp16, median of 30 runs after warmup, warm caches, one GPU, a pre-release PyTorch/Triton build.
Shapes (rows x row length): **model** 8192 x 256, **wide** 8192 x 2048, **narrow** 65536 x 128, **xwide** 2048 x 16384.
Every level passed the correctness check against level 0 before it was timed.

| level | backend | model | wide | narrow | xwide |
|---|---|---|---|---|---|
| 0 | `naive_pytorch` | 0.133 ms | 0.523 ms | 0.354 ms | 1.204 ms |
| 1 | `triton_3pass` | 0.025 | 0.057 | 0.047 | 0.261 |
| 2 | `triton_2pass` | 0.025 | 0.064 | 0.050 | 0.246 |
| 3 | `triton_row` | 0.025 | 0.059 | 0.038 | 0.233 |
| 4 | `triton_tuned` | 0.025 | 0.048 | 0.045 | 0.253 |
| reference | `triton` (also trainable) | 0.030 | 0.060 | 0.039 | 0.233 |

## What each level changes

**Level 0, `naive_pytorch`.** Written as separate PyTorch steps (mean, subtract, variance, divide, scale, shift).
Every step reads the whole table from memory and writes a new one.

**Level 1, `triton_3pass`.** One Triton program per row, doing everything in one kernel. The row is processed in
chunks and read three times: for the mean, for the variance, and to normalize. This level is where almost all of
the gain happens: 4.6x to 9.2x faster than level 0, because the many separate steps and their temporary tables
disappear. It also works for any row length.

**Level 2, `triton_2pass`.** Computes mean and variance in one pass by merging per-chunk statistics (the
parallel form of Welford's method), so each element is read twice instead of three times. *Measured:* about the
same as level 1 on small rows and slightly slower on `wide` (0.89x) and `narrow` (0.93x), slightly faster on
`xwide` (1.06x). The extra arithmetic per chunk offsets much of the saved read.

**Level 3, `triton_row`.** Loads the whole row into registers and reads memory once. *Measured:* best level on
`narrow` (1.32x over level 2) and a small gain elsewhere (about 1.06x to 1.09x on `wide` and `xwide`).

**Level 4, `triton_tuned`.** Several rows per program, with the number of rows and warps picked by the
autotuner. *Measured:* helps on `wide` (1.22x over level 3, the best result for that shape) but is slower than
level 3 on `narrow` (0.85x) and `xwide` (0.92x), so the best configuration is not always found.

**Reference line, `triton`.** The trainable kernel (it also saves the statistics needed for the backward pass and
runs through an autograd wrapper). It is about 0.005 ms slower than `triton_row` at the small shape, which is
the cost of supporting training there.

## What to take from it

- Fusing into one kernel is the big win (level 1); the later levels move the numbers by single-digit percentages
  to about 30%, and not always in the expected direction.
- Extra passes over a row are cheap when the row stays in the GPU's cache, as these rows do. We did not profile
  this, but it is the likely reason that "read less" (levels 2 and 3) gains so little here. Rows that do not fit
  in cache would show a bigger difference.
- The "model" size is so small that every Triton level lands at about the same time (launch-bound).
- Tuning is not magic: the tuned level wins on one shape and loses on two.

## In real training

`python -m kernel_lab.e2e --ladder layernorm --steps 300` trains the model once per level (everything else naive,
fp32, 300 steps). All runs learn the identical model (train loss 2.2831, validation loss 2.3169). Every level uses a
shared backward pass (the row statistics are recomputed and a Triton backward kernel is used), so only the forward
differs.

| level | backend | ms/step | vs naive | peak memory |
|---|---|---|---|---|
| 0 | `naive_pytorch` | 34.4 | 1.00x | 1016 MiB |
| 1 | `triton_3pass` | 32.1 | 1.07x | 880 MiB |
| 2 | `triton_2pass` | 32.1 | 1.07x | 880 MiB |
| 3 | `triton_row` | 32.0 | 1.07x | 880 MiB |
| 4 | `triton_tuned` | 32.0 | 1.07x | 880 MiB |
| reference | `triton` | 31.6 | 1.09x | 880 MiB |

![LayerNorm levels in training](../images/e2e_ladder_layernorm.png)

- Any Triton level makes training about 7% faster and saves about 13% memory, and the levels are indistinguishable
  from each other: the forward differences (microseconds) are tiny next to a whole training step.
- The dedicated `triton` kernel (with its own saved statistics) is slightly ahead at 1.09x.
