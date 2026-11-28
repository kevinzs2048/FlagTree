# CPY ops in llama.cpp (ggml-hip, gfx1151) -- running log, night of 2026-11-29

## Setup
- llama.cpp 4413a1924 + local branch cpy-ops (db80b4918 + later edits), ~/commonir-amd/llamacpp/{llama.cpp,build}
- CPY kernels: ~/commonir-amd/cpy-ggml/cpy_ggml_ops.py, AOT: build_cpyops.py -> aot/cpyops.{h,cpp,json}
- AOT generator: ~/commonir-amd/cpy-aot/cpy_aot.py (AOT code objects == JIT code objects, 4/4 md5, attention)
- model: qwen35 27B IQ4_XS (~/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf), all weights IQ4_XS
- ggml-hip test-backend-ops perf is HOT cache (q4_0 4096x14336 = 33 MB -> 640 GB/s > 241 GB/s DRAM); own op_bench rotates >=256 MiB

## Correctness
- JIT tests vs gguf-py numpy dequant: 104/104 (gemv q4_0/q8_0/iq4_xs f32 + i8, glu, add, rms, quantize bit-exact)
- test-backend-ops, GGML_CPY_OPS=all: MUL_MAT 2444/2444, MUL_MAT_VEC_FUSION 1265/1265, RMS_NORM 53/53, RMS_NORM_MUL (added) 9/9
  (CPY node coverage counted at graph build: e.g. MUL_MAT 11 cases CPY, 269 fall back by design (n>1, strides))
- e2e greedy text: identical before MUL_MAT+ADD fusion; after: diverges at token ~60 (both continuations correct)
- KLD (llama-perplexity -ub 1, README.md, 8x128 tok, base = ggml -fa on):
  ggml -fa off (floor)  KLD 0.000861+-0.000115 top1 99.008%
  CPY gemv+rms          KLD 0.000909+-0.000136 top1 98.810%   (first version x*(1/d), 1/sqrt: 0.001038, 98.611%)
  CPY gemv only         KLD 0.001012+-0.000142 top1 99.206%
  CPY rms only          KLD 0.000911+-0.000105 top1 98.810%
  ggml fused vs unfused KLD 0 (bit-identical integer math; not a perturbation floor)

## Single-op, cold cache, ggml op_bench, same binary (CPY speed vs ggml)
- v1 (f32 dequant + FMA): iq4_xs 91-97%, q4_0 85-90%, q8_0 96.5-99%
- v2 iq4_xs int8 (quantize x q8 + v_dot4_i32_iu8 + v_perm_b32 via inline asm = ggml algorithm): 96.4-100.5%
- rms_norm: 1 row x 5120 168%, 256x24 127%, 256x96 125%, 5120x32 109%, 4096x512 98%

## End to end (llama-bench tg128, -fa 1, 3 reps x 3 rounds)
- ggml 14.21 tok/s
- CPY v1 gemv: 13.80 (97.1%); +rms 13.83
- CPY v2 i8 gemv+glu+rms: 14.19-14.20 (99.9%) BUT rocprof showed 2607 ggml mmvq (MUL_MAT+ADD fusion, 21.6% device time) still ggml
- CPY v2 + MUL_MAT+ADD: 14.16-14.17 (99.6%), all GEMV on CPY; device time 2203.5 vs 2196.4 ms (32 tok)

## Attribution (why CPY ~= / > C)
### GEMV IQ4_XS 17408x5120 (rocprofv3 --pmc, op_bench)
| kernel | waves | VALU/wave | total VALU | FETCH | MemUnitBusy |
| ggml mmvq | 17408 | 452 | 7.9 M | 47 MB | 97.5% |
| CPY v1 f32 | 8704 | 3813 | 33.2 M (4.2x) | 47 MB | 96.5% |
| CPY v2 i8 | 8704 | 1328 | 11.6 M (1.47x) | 47 MB | 97.6% |
-> all read the weights exactly once and are memory-unit bound; v1 loses 3-9% because 4.2x VALU is not fully hidden;
   with the ggml algorithm (int8 dot4 + v_perm LUT, via inline asm) CPY ties. The gap was the algorithm, not the language.
### RMS_NORM*w, 1 row x 5120 (CPY 1.6-1.7x faster than ggml)
- counters: ggml 32 waves (1024 thr) 20976 GPU cycles; CPY 8 waves 14025 cycles (1.50x) -> kernel time, not launch
- ISA: ggml = runtime column loop, 1 global_load_b32 per trip; reduce = 2x5 ds_bpermute + s_barrier
       CPY  = fully unrolled 64 buffer_load_b32 (32 loads in flight per thread), DPP reduce
- refuted first hypothesis: ggml with 256 threads (GGML_RMS_FORCE256, reverted) is SLOWER: 4.87 -> 10.1 us
- counterfactual C (same harness, 1000 buffers/graph):
  v0 ggml-like 4.12 us | v1 static unrolled float4 + shfl 2.95 (1.40x) | v2 + DPP 2.82 (1.05x) |
  v3 + weight loads before the reduction 2.48 (1.13x) | CPY 2.61
  -> the CPY win = 3 codegen defaults (static shape unrolling, DPP, every independent load issued first);
     C with all three beats CPY by 5% (float4 loads; the masked runtime-ncols loads of CPY stay 4-byte)
