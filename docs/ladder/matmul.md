# Matmul ladder

![matmul ladder](../images/ladder_matmul.png)

All numbers: fp16, median of 30 runs after warmup, warm caches, one GPU, a pre-release PyTorch/Triton build.
Shapes (M x K x N): **mlp_fc1** 8192 x 256 x 1024, **mlp_fc2** 8192 x 1024 x 256, **square_2048** 2048 x 2048 x 2048.
Every level passed the correctness check against level 0 before it was timed.

Level 0 is `torch.matmul`, which is the vendor's heavily tuned BLAS library. It is the **ceiling** to approach,
not a slow baseline, so the interesting question for the Triton levels is how close they get to it.

| level | backend | mlp_fc1 | mlp_fc2 | square_2048 |
|---|---|---|---|---|
| 0 | `naive_pytorch` (vendor library) | 0.061 ms | 0.053 ms | 0.176 ms |
| 1 | `triton_tile32` | 0.121 (0.50x of vendor) | 0.143 (0.37x) | 0.461 (0.38x) |
| 2 | `triton_tile128` | 0.059 (1.04x) | 0.053 (1.00x) | 0.255 (0.69x) |
| 3 | `triton_grouped` | 0.059 (1.04x) | 0.054 (0.97x) | 0.212 (0.83x) |
| 4 | `triton` (autotuned) | 0.063 (0.97x) | 0.064 (0.82x) | 0.182 (0.97x) |

## What each level changes

All of levels 1 to 3 run the same kernel (`kernel_lab/ops/matmul/triton_tiles.py`), cut into tiles: one program
computes one tile of the output by walking along the shared dimension, multiplying pieces with the GPU's matrix
units and adding the results in fp32. Only the launch configuration differs.

**Level 1, `triton_tile32`.** 32 x 32 tiles. Each value loaded is used only 32 times, so the kernel mostly waits
for memory. Result: 2x to 2.7x slower than the vendor library.

**Level 2, `triton_tile128`.** 128 x 128 tiles: four times more reuse per load and much more arithmetic per
program. *Measured:* 2.06x, 2.70x and 1.81x faster than level 1, and equal to the vendor library on the two MLP
shapes (1.04x, 1.00x). On the large square shape it is still 0.69x of the vendor.

**Level 3, `triton_grouped`.** The same tiles, launched in "grouped" order so that programs running at about
the same time work on neighbouring tiles and share data through the cache. *Measured:* no change on the small
MLP shapes (they fit in cache anyway) and a 1.20x gain on the large square shape (0.83x of the vendor).

**Level 4, `triton` (autotuned).** Tries several tile shapes and warp counts and keeps the fastest for each size.
*Measured:* a further 1.16x on the large shape (0.97x of the vendor, the closest of any hand-written level) but
slightly slower than level 3 on the small MLP shapes (0.93x and 0.84x of level 3), where the tuner's candidate
list apparently does not contain the best configuration.

## What to take from it

- Tile size is the dominant factor: going from 32 to 128 is worth about 2x to 2.7x.
- Ordering and tuning matter for large matrices and do little for small ones.
- Matching a vendor library on every shape is not the goal; the best hand-written level lands at 0.82x to 1.04x
  of it here, and understanding the remaining gap is the useful part.

## In real training

`python -m kernel_lab.e2e --ladder matmul --steps 300` trains the model once per level (everything else naive,
fp32, 300 steps). All runs learn the identical model (train loss 2.2831, validation loss 2.3169). Each level also
runs its two backward matmuls with its own kernel and settings.

| level | backend | ms/step | vs vendor library | peak memory |
|---|---|---|---|---|
| 0 | `naive_pytorch` (vendor library) | 34.4 | 1.00x | 1016 MiB |
| 1 | `triton_tile32` | 47.5 | 0.72x | 1016 MiB |
| 2 | `triton_tile128` | 38.0 | 0.90x | 1016 MiB |
| 3 | `triton_grouped` | 38.0 | 0.90x | 1016 MiB |
| 4 | `triton` (autotuned) | 35.3 | 0.97x | 1016 MiB |

![matmul levels in training](../images/e2e_ladder_matmul.png)

- Unlike LayerNorm and attention, matmul climbs cleanly in real training, because the same kernel runs in the
  forward pass and in both backward matmuls of every MLP layer.
- The training runs use exact fp32 arithmetic, which is a harder case for these kernels than the fp16 benchmark
  above, so the ratios differ from the benchmark ratios.
