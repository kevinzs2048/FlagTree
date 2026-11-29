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

## FLASH_ATTN_EXT decode (one query token, f16 KV), op_bench cold cache, same binary
qwen35 shape H=24 Hkv=4 (G=6) D=256, and H=32 Hkv=8 D=128. ggml = fattn vec kernel.
| step | n_kv 512 | 2048 | 8192 | 32768 (qwen35, CPY speed vs ggml) |
| v1 in-kernel merge, 16-row partials (JIT, torch harness) | 59% | 66% | 84% | 88% |
| v1 + partials/merge only next_pow2(G)=8 rows (JIT) | 88% | 93% | 97% | 96% |
| ablation: v1 without merge (wrong result, timing only) | 15.5 us vs 22.0 full: merge = 30% at 512; 32 us at 32 splits |
| v2 split kernel + parallel combine kernel (JIT, torch harness) | 103% | 110% | 102% | 97.5% |
| v2 through ggml (AOT), first build | 57% | 46% | 40% | 37% |
|   cause 1: AOT lacked integer divisibility hints -> K/V loads 144 x buffer_load_u16 instead of 16 x b128 (JIT) |
| + AOT "i32:16" hints (C side checks strides % 16) | 92% | 89% | 80% | 75% |
|   cause 2: HIP multiProcessorCount on RDNA = WGPs (20), not CUs (40) -> half the intended splits |
| + 2 x nsm on RDNA (final) | 102.4% | 110.7% | 104.0% | 99.2% |
| final, H=32 Hkv=8 D=128 | - | 112.6% | 103.8% | 102.7% |
test-backend-ops FLASH_ATTN_EXT 3993/3993 (32 cases on CPY: n_batch 1, f16 KV, D 128/256, G in {1,2,4,6,8}; rest ggml)
JIT FA tests vs float64 reference: 108 (G 6/8/2, D 128/256, n_kv 1..5000, masked tails, 1 / many splits)
Lessons: (1) an AOT path must reproduce the JIT's integer specialization or it silently loses vectorization;
(2) device "SM count" means WGPs on RDNA; (3) the CPY kernel loop was never the problem, the merge design was.

## Prefill GEMM (compute bound): the case where C wins
IQ4_XS x activations, 17408x5120, M = 512 tokens (op_bench for ggml, torch graph harness for CPY, weights rotated)
| implementation | time | rate |
| ggml mmq (int8 WMMA, LDS int8 tiles, per-32 rescale), op_bench | 3779 us | 24.2 TOPS |
| CPY v1: int8 WMMA per 32-value sub-block + per-32 rescale (ggml structure, written naively) | 53654 us | 1.7 TOPS |
| CPY v2: whole block dequantized to f16, f16 WMMA, no rescale | 9902 us | 9.2 TOPS |
| CPY v3: v2 + v_perm table lookup | 9681 us | 9.4 TOPS |
| ceiling: plain Triton f16 GEMM (W already f16, best of 8 tilings) | 5686 us | 16.1 TFLOPS |
| ceiling: hipBLAS f16 (torch.matmul) | 2769 us | 33.0 TFLOPS |
v1 ISA: 256 VGPR + join/reshape layout conversions + byte-gathered X; v2 ISA: 256 VGPR, 672 B scratch (202 spill ops),
~15 VALU per weight for dequant (751 shift/and + 344 cndmask per block per wave), 64 WMMA per block per wave.
Attribution: (1) Triton codegen for RDNA WMMA reaches 49% of hipBLAS even without dequant -> compiler ceiling;
(2) dequant + register pressure cost another ~40% on top; ggml mmq (hand-written int8 WMMA) = 2.5x CPY.
Decision: prefill stays on ggml mmq (CPY would slow pp ~2x). CPY covers the memory-bound decode ops.
This is the counterexample to "CPY ~= C": parity holds where both hit the DRAM ceiling, not where codegen quality matters.

## GEMV Q4_0 / Q8_0 int8 path (same algorithm as ggml mmvq: q8 x, v_dot4, u16-pair word assembly)
through ggml, op_bench, same binary: Q4_0 98.0-98.9% (f32 v1 was 85-90%), Q8_0 97.9-99.5% (v1 96.5-99%)
-> with the ggml algorithm all three formats are within 1-2% (remaining: x quantization kernel ~2.4 us + pool alloc)

## GATED_DELTA_NET decode (qwen35 core recurrent op; one token, scalar gate, K = 1)
- CPY kernel: program = (v head, seq, 32 state columns), [32, 128] f32 state tile, kv / delta / update / out in one pass
- ggml hook at ggml_cuda_op_gated_delta_net_impl entry -> covers the plain path and the state->cache fused path (K == 1)
- JIT tests 8/8 (float64 reference, q/k head broadcast, 3 sequences); test-backend-ops GATED_DELTA_NET 36/36 (2 on CPY)
- op_bench cold (state rotated): Hk16/Hv48/S128 ggml 37.67 us, CPY 32.31 (116.6%); Hv32 120.2%; S64 small 100.2%
- in model (rocprof, state hot in MALL after get_rows): ggml 14.46 us, CPY 8.25 us (1.75x)
- ISA: ggml 51 x global_load_b32 + 53 s_waitcnt (one column segment per lane); CPY 8 x buffer_load_b128 + 10 b32,
  10 s_waitcnt, DPP reductions -> same mechanism as RMS (vector width + loads issued up front)
- KLD gdn only 0.001026 (floor 0.000861)

## FLASH_ATTN_EXT in the model: masked-tile skipping
- rocprof in model (tg32, n_kv padded to 256, ~32 valid cells): ggml flash_attn_tile 8.50 + combine 2.13 us;
  CPY split 13.72 + combine 2.14 us (1.5x slower) although op_bench (mask all zero) showed parity
- refuted hypothesis: too many splits (min split sweep: fewer splits is slower everywhere on cold cache)
- cause: ggml computes KV_max from the mask and skips fully masked tiles; CPY processed all 256 cells
- fix: load the mask row of a tile first, skip K/V loads and math when the whole tile is -inf
  -> in model CPY split 6.28 + combine 2.08 us (1.27x faster than ggml); op_bench 256: 102.4%, 2048: 117.9%, 32K: 103.6%
- whole-model device time (32 tok profile): ggml 2196.4 ms, CPY gemv+rms 2203.5, CPY gemv+rms+fa+gdn 2196.2

## CORRECTION: prefill GEMM -- the "compiler ceiling" attribution was wrong
- plain Triton f16 GEMM written properly (incremental pointers, 408 configs: grouped grid, BK, stages,
  waves_per_eu): 30.4 TFLOPS = 93% of hipBLAS (32.6). The earlier 16.1 TFLOPS / 49% came from my naive kernel
  recomputing int64 addresses every iteration (same 128x64x64 tile: 10.7 TFLOPS).
- CPY IQ4_XS GEMM v4 (fused, incremental pointers, X pre-permuted into IQ4 nibble order so the W tile needs no
  permute, grouped grid): 15.7 TOPS (v3 was 9.6) = 65% of ggml mmq; limit: W re-dequantized per token tile
- CPY two-pass (dequant IQ4_XS -> f16 once, 183 GB/s after tuning; + f16 GEMM 128x64x64): bit-identical to v4
  op_bench through ggml, same binary: M=512 80%; M=2048 121% (12130 vs 14704 us) and 106% (14651 vs 15486 us)
- llama.cpp prefill, GGML_CPY_OPS=gemm (M >= 1024, f16 W copy < 2 GiB, else ggml):
  ggml best (ub 512) pp2048 421.7/414.8, pp4096 403.2/400.3; ggml ub 2048 396.6/395.0, 397.2/395.5
  CPY ub 2048 pp2048 445.9/446.1 (+6-8%), pp4096 444.3/442.8 (+10-11%); 2958 GEMM nodes on CPY, 0 fallback
- prefill KLD (ub 1024, 4 x 1024 tok, base ggml -fa on): ggml -fa off (floor) 0.002241; CPY gemm 0.001717;
  PPL 3.4156 vs 3.4119 (+-0.28); ggml ub512 vs ub1024 = 0 (exact integer mmq, not a perturbation floor)
- test-backend-ops MUL_MAT 2444/2444 with GGML_CPY_GEMM_MIN_M=2 (17 cases on CPY gemm)
