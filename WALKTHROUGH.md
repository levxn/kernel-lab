# Walkthrough: what this project does, in plain language

You don't need to know anything about GPUs to follow this. If a word is new, check the glossary at the end.

## 1. The idea in one paragraph

A language model is mostly a long chain of arithmetic done on big tables of numbers. A GPU can do that
arithmetic quickly, but *how* the arithmetic is organised on the GPU matters a lot. This project builds a small
language model and lets you swap the code behind its three heaviest steps: a plain, easy-to-read version, a
version written by PyTorch's engineers, and a hand-written GPU version. Then it checks that every version gives
the same answers and measures which one is fastest. You learn what a faster implementation actually changes.

## 2. What the model is

The model reads text one character at a time and learns to guess the next character. It is a small
**Transformer**, the same family of design as the large chat models, just very small. Each layer does three kinds
of work:

- **LayerNorm**: tidy up the numbers so they have a consistent scale (subtract the average, divide by the spread).
- **Attention**: let each character look back at earlier characters and decide which ones matter for the next guess.
- **MLP matmul**: a pair of large "multiply two tables of numbers" steps that give the layer most of its capacity.

Those three steps use most of the time, so they are the ones this project lets you swap.

## 3. What a "kernel" is

A **kernel** is the small program that actually runs on the GPU for one operation. When you write
`a @ b` in PyTorch, PyTorch calls a kernel behind the scenes. A GPU runs thousands of copies of a kernel at once,
each on a different piece of the data.

**Triton** is a language for writing those kernels in Python. You describe what one copy of the program does for
one tile of the data, and Triton turns it into GPU code. This project is "Triton only": no low-level
vendor-specific code.

## 4. Why speed depends on memory, not just arithmetic

A GPU has two limits: how fast it can do arithmetic, and how fast it can move data in and out of memory. Many
operations are limited by the second one. Moving data is slow compared with computing on it, so the best trick
is **fusion**: do several steps while the data is still close to the processor, instead of writing the result of
each step back to memory and reading it again.

Think of cooking. If each step of a recipe sends you to the far-away storeroom to fetch the ingredient and put it
back, you spend all your time walking. Do all the steps at the counter and you save the trips.

## 5. The three operations and what we found

### LayerNorm: a big, easy win (4x to 9x faster)

The plain version is written as several separate steps (compute the average, subtract, compute the spread,
divide, scale, shift). Each step reads the whole table from memory and writes a new one. The Triton version
gives one program to each row: it reads the row once, does all the steps, and writes the result once. Less
travel, so much faster. It also needs less temporary memory.

### Matmul: the vendor library is hard to beat (0.8x to 1.0x)

Multiplying two tables of numbers is the most studied problem in GPU computing. Splitting the output into small
**tiles** and giving each tile to one program means every number loaded is used many times before it is thrown
away. Our Triton kernel does this and lands just under the vendor's library, in one case matching it. That
library is the product of years of expert tuning, so matching it with a short readable kernel is the good
outcome here. The "naive" matmul in this project *is* that library, which is why it is labelled "ceiling".

### Attention: where fusion matters most

For a sequence of T characters, attention compares every character with every earlier one. That produces a
T x T table of scores, which is then turned into weights and used to blend the earlier characters. The versions
differ in how they handle that table:

- **Naive**: separate steps, and the full T x T table is written to memory and read back several times. The
  table grows with the square of the length, so memory and time grow fast (the longer test shows this).
- **Three-step Triton**: faster pieces, but it still writes the T x T table. It is faster than naive and still
  needs the same extra memory.
- **Flash-style Triton**: one fused kernel that never writes the table. It processes the keys a block at a time
  and keeps a running summary (this trick is called *online softmax*). It also skips blocks that the "no peeking
  at the future" rule would throw away anyway. Result: the fastest version, and almost no extra memory.
- **PyTorch's fused attention**: another fused version; on the software stack we measured it was slower than
  our flash-style kernel, though results depend on the hardware and library versions.

## 6. How we know the fast versions are right

Speed means nothing if the answer is wrong. Before any backend is timed or used for training, it runs on
inputs of several sizes (including awkward ones like 50 or 257, which are not nice round numbers) and its output
is compared with the plain reference. If it differs by more than a small tolerance, it is marked failed and is
never benchmarked or trained with. The same check also covers the gradients, which training depends on.

## 7. Reading the charts

- **Bar charts** show time (shorter is better) and throughput (taller is better) for each backend, on a log
  scale because the differences are large.
- **Roofline chart**: each dot is one measurement. The horizontal axis is "how much arithmetic per byte moved"
  and the vertical axis is how fast it ran. The slanted line is the limit set by memory speed and the flat line is
  the limit set by arithmetic speed. A dot far below the line has room to improve. Both limits are measured on the
  device you run it on, so the chart adapts to your hardware.
- **Heatmaps**: rows are the current character, columns are earlier characters, and brightness is how much
  attention is paid. The empty upper triangle is the rule "no peeking at the future".

## 8. The surprise: a faster kernel did not make training faster

The flash-style attention is 4x to 10x faster than naive in the benchmark, yet when the whole model is trained
with it, a training step is not faster; it is slightly slower. We did not profile this, so this is what is
likely: a training step has a forward pass *and* a backward pass, plus many other operations. Our attention
kernels speed up only the forward pass (the backward pass is recomputed with ordinary PyTorch), and the other
pieces of the step still take their usual time. The fast kernels did cut memory use by 22% to 26%, which is
valuable when a model barely fits.

The lesson: always measure the whole job, not just the piece you optimised. That is why this project has both a
benchmark tool and an end-to-end comparison.

## 9. The kernel ladder: climbing one idea at a time

Instead of jumping from the plain version straight to the fastest one, the project arranges each operation as a
**ladder** of levels. Level 0 is the reference, and every higher level adds one idea:

- **LayerNorm:** fuse everything into one kernel, then read each row fewer times, then keep the row on chip,
  then let several rows share a program and tune the launch.
- **Matmul:** small tiles, then bigger tiles (more reuse per load), then a launch order that helps the cache,
  then automatic tuning.
- **Attention:** three kernels that still store the big table, then one kernel that never stores it, then
  online softmax (compute the scores once), then skipping the part of the table that is thrown away anyway.

Each level is checked against the reference and timed against the one below it, so you can see what each
idea is actually worth. The surprise is how uneven the gains are: for LayerNorm nearly all of the gain comes from
the first step (fusion) and later ideas move the numbers only a little, while for matmul the tile size alone is
worth about 2x. And a higher level is not guaranteed to be faster, which the charts show honestly.

Because every level can also be used for training, `python -m kernel_lab.e2e --ladder <op>` trains the model once per
level and shows what each idea is worth in a real run. For matmul the ladder climbs there too; for LayerNorm every
level gives the same small speedup; and for attention the levels keep their order but none beats the plain version,
because the backward pass is not fused. The same model is learned every time. The write-ups in
`docs/ladder/` explain each step, and CONTRIBUTING.md explains how to add your own level.

## 10. Things to try

1. Run `python -m kernel_lab.demo` and open the three images it writes.
2. Run the benchmark for one op, then open `visualizations/bench_<op>.png`.
3. Start the dashboard with two training runs and watch them side by side.
4. Write a new LayerNorm (even a slow one) and register it; the tests and the benchmark will pick it up. See
   "Add your own backend" in the README.
5. Change the model size with `--preset tiny` and see which results change.

## Glossary

- **Backend**: one implementation of an operation, selected by name.
- **Kernel**: the small program a GPU runs for one operation.
- **Triton**: a Python-based language for writing GPU kernels.
- **Tile**: a small block of a big table handled by one program.
- **Fusion**: doing several steps in one pass over the data to avoid extra memory trips.
- **Online softmax**: computing a softmax a block at a time with a running summary, so the full table is never stored.
- **Tier 1 / tier 2**: forward only / also has a backward pass (can be used for training).
- **Forward / backward pass**: computing the model's output / computing how to adjust it to improve.
- **Roofline**: a chart comparing measured speed with the hardware's memory and arithmetic limits.
- **fp32 / fp16 / bf16**: number formats of different precision; smaller formats are faster but less exact.
- **Vendor library**: the GPU maker's own heavily tuned maths library (for matrix multiplies, for example).
