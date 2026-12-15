## What this adds

<!-- One or two sentences: which op, which level, what idea. -->

## Checklist

- [ ] New backend registered with a unique `level` for its op (`get_ladder(<op>)` shows it in the right place)
- [ ] `gpu_only=True` set if it needs a GPU; `tier` is correct (1 = forward only, 2 = has a backward pass)
- [ ] `pytest tests/ -q` passes (and the new backend appears in the test output)
- [ ] The file starts with a docstring: what changed, why it should be faster, what to expect
- [ ] Write-up added to `docs/ladder/<op>.md`
- [ ] No hostnames, machine specs or other personal details in any file

## Benchmark output

<!-- Paste the table from `python -m kernel_lab.bench.cli bench --op <op>` (CI has no GPU). Say the GPU class,
dtype, library versions, and whether you used --flush-cache. Run it 2-3 times and mention any run-to-run spread. -->

```
```

## Notes

<!-- Anything surprising, including levels that were not faster than the one below. -->
