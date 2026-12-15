# Attention ladder

![attention ladder](../images/ladder_attention.png)

All numbers: fp16, median of 30 runs after warmup, warm caches, one GPU, a pre-release PyTorch/Triton build.
Shapes (batch x heads x sequence length x head size): **model** 32 x 4 x 256 x 64, **long** 8 x 4 x 1024 x 64,
**longer** 2 x 4 x 2048 x 64. Every level passed the correctness check against level 0 before it was timed.

| level | backend | model | long | longer | extra memory (model / long / longer) |
|---|---|---|---|---|---|
| 0 | `naive_pytorch` | 0.233 ms | 1.329 ms | 1.326 ms | 36 / 133 / 134 MiB |
| 1 | `triton` | 0.100 | 0.520 | 0.541 | 36 / 132 / 130 MiB |
| 2 | `triton_two_pass` | 0.084 | 0.271 | 0.286 | 4 / 4 / 2 MiB |
| 3 | `triton_flash_noskip` | 0.057 | 0.170 | 0.177 | 4 / 4 / 2 MiB |
| 4 | `triton_flash` | 0.051 | 0.124 | 0.171 | 4 / 4 / 2 MiB |
| reference | `sdpa_pytorch` (PyTorch's fused attention) | 0.160 | 0.389 | 0.378 | 4 / 4 / 2 MiB |

## What each level changes

Attention compares every token with every earlier one, which produces a T x T table of scores. The levels differ
in what happens to that table.

**Level 0, `naive_pytorch`.** Separate steps, and the full T x T table is written to memory and read back several
times. Memory use and time grow with the square of the sequence length.

**Level 1, `triton`.** Three Triton kernels: a batched matmul for the scores, a kernel that applies the mask and
the softmax row by row, and a batched matmul with the values. Each kernel is faster than its PyTorch counterpart
(2.3x to 2.6x faster overall), but the T x T table is still written to memory, so the extra memory is the same as
level 0.

**Level 2, `triton_two_pass`.** One fused kernel that never stores the T x T table. It walks over all key blocks
twice: first only to find each row's maximum and sum, then again to compute the final probabilities and the
output, so the scores are computed twice. *Measured:* 1.20x to 1.92x faster than level 1, and the extra memory
drops from 130+ MiB to 2 to 4 MiB.

**Level 3, `triton_flash_noskip`.** Online softmax: the output is accumulated while walking over the keys once,
with the running maximum and sum used to rescale what has been accumulated so far. This removes level 2's second
computation of the scores. *Measured:* 1.46x to 1.61x faster than level 2.

**Level 4, `triton_flash`.** The same kernel, but key blocks that lie entirely in the masked (future) half of the
matrix are not visited at all. *Measured:* a further 1.11x (model), 1.37x (long) and 1.04x (longer) over level 3.
This is the fastest implementation at every shape here and 3.1x faster than PyTorch's fused attention at the
"long" shape on this software stack.

## What to take from it

- The biggest steps come from not writing the T x T table to memory (level 2) and from computing the scores once
  (level 3); skipping the masked half (level 4) is a smaller but real gain, largest at the "long" shape.
- Levels 2 to 4 use almost no extra memory; level 1 uses as much as the naive version.
- The "longer" shape has the same total work as "long" but fewer independent programs (2 x 4 sequences), so the
  skipping gain at level 4 is much smaller there (1.04x). Parallelism matters as well as the arithmetic.
- PyTorch's own fused kernel is slower than our levels 3 and 4 here. That result is specific to this GPU and
  software build, so it should not be read as a general statement.
- Only levels 1 and 4 can be used for training (with a hybrid backward that recomputes with plain PyTorch).
  Levels 2 and 3 are forward-only learning steps.
- Small kernels can vary between separate benchmark runs. The naive attention at the "model" shape occasionally
  measured about 1.8x slower than usual, so single numbers at that shape should be treated with caution.
