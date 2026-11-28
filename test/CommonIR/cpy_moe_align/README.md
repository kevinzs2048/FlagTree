# CPY moe_align_block_size (gfx1151)

- `cpy_moe_align.py`: kernels + host dispatch. Args arrive in a C-layout `MoeAlignArgs` struct (persistent device descriptor).
  numel < 2048: one fused workgroup (LDS histogram, scan, LDS-cursor scatter). numel >= 2048: hist kernel (per-WG LDS
  histogram + numel fill) then scatter kernel (scan from the hist table, LDS-cursor scatter). No global atomics.
- `test_cpy_moe_align.py`: exactness vs an independent CPU reference, both paths, E=256/top8 and E=64/top6.
- `bench.py` + `impls.py`: single-op microbenchmark vs the vLLM v0.11.0 HIP kernels (`moe_align_hip.hip`) and FlagGems
  plain Triton / TLE. Graph (device) time is the comparison; eager time includes each launcher's host cost.

Build the HIP reference code object (any ROCm SDK with hipcub):

    hipcc --genco --offload-arch=gfx1151 -O3 -mcode-object-version=5 moe_align_hip.hip -o moe_align_hip.hsaco

Run (FlagGems on PYTHONPATH for the triton/tle rows):

    FLAGTREE_COMMON_IR=1 python bench.py --impls hip,triton,tle,cpy --json out.json && python table.py
