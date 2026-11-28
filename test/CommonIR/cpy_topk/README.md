# CPY vocabulary top-k (gfx1151)

- `cpy_topk.py`: sorted descending top-k over the last dim, fp32/bf16/fp16, C-layout descriptor (`TopkArgs32/16`).
  Stage 1, grid (chunks of 2048, rows): order-preserving integer keys in registers, exact radix select with an LDS
  histogram (LDS atomics) per 8-bit digit, local top-K placed by prefix sums. Stage 2, grid (rows,): the same radix
  select over the chunk candidates, survivors placed in LDS, one sort of K_PAD packed (key, ~idx).
- `test_cpy_topk.py`: values == torch.topk exactly, indices distinct and consistent; ties, negatives, huge values.
- `bench_topk.py`: single-op microbenchmark vs torch.topk (PyTorch HIP C++) and FlagGems Triton topk; HIP-graph
  device time.

    FLAGTREE_COMMON_IR=1 python bench_topk.py --impls torch,gems,cpy --json out.json
