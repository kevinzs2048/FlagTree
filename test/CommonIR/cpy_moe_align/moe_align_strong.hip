// Strong HIP C baseline for moe_align_block_size on gfx1151: the same
// algorithm as the CPY version (cpy_moe_align.py), written by hand in HIP C++.
//   small inputs: one fused workgroup (LDS histogram, block scan, LDS cursor)
//   large inputs: hist kernel (per-WG LDS histogram + numel fill) and
//                 scatter kernel (scan from the hist table, LDS cursor)
// No global atomics. int32 topk_ids, num_experts <= 256.
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <stdint.h>

#define CEILDIV(x, y) (((x) + (y) - 1) / (y))

extern "C" __global__ void __launch_bounds__(1024)
strong_fused(const int32_t* __restrict__ topk, int32_t* __restrict__ sorted_ids, int32_t* __restrict__ expert_ids,
             int32_t* __restrict__ post_pad, int32_t numel, int32_t num_experts, int32_t block_size,
             int32_t max_padded, int32_t num_expert_blocks) {
  __shared__ int32_t counts[256];
  using Scan = hipcub::BlockScan<int32_t, 1024>;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ int32_t s_total;
  const int tid = threadIdx.x;
  if (tid < 256) counts[tid] = 0;
  __syncthreads();
  for (int i = tid; i < numel; i += blockDim.x) {
    int e = topk[i];
    if (e < num_experts) atomicAdd(&counts[e], 1);
  }
  __syncthreads();
  int cnt = tid < num_experts ? counts[tid] : 0;
  int aligned = CEILDIV(cnt, block_size) * block_size;
  int start, total;
  Scan(scan_tmp).ExclusiveSum(aligned, start, total);
  if (tid == 0) { *post_pad = total; s_total = total; }
  if (tid < num_experts) {
    for (int b = 0; b < aligned / block_size; ++b) expert_ids[start / block_size + b] = tid;
    for (int j = start + cnt; j < start + aligned; ++j) sorted_ids[j] = numel;  // padding slots only
  }
  __syncthreads();  // counts[] is about to become the cursor
  if (tid < 256) counts[tid] = start;
  total = s_total;
  for (int i = total / block_size + tid; i < num_expert_blocks; i += blockDim.x) expert_ids[i] = 0;
  for (int i = total + tid; i < max_padded; i += blockDim.x) sorted_ids[i] = numel;
  __syncthreads();
  for (int i = tid; i < numel; i += blockDim.x) {
    int e = topk[i];
    if (e < num_experts) sorted_ids[atomicAdd(&counts[e], 1)] = i;
  }
}

extern "C" __global__ void __launch_bounds__(256)
strong_hist(const int32_t* __restrict__ topk, int32_t* __restrict__ sorted_ids, int32_t* __restrict__ hist,
            int32_t numel, int32_t num_experts, int32_t max_padded, int32_t chunk) {
  __shared__ int32_t counts[256];
  const int tid = threadIdx.x, w = blockIdx.x;
  counts[tid] = 0;
  __syncthreads();
  const int lo = w * chunk, hi = min(lo + chunk, numel);
  for (int i = lo + tid; i < hi; i += blockDim.x) {
    int e = topk[i];
    if (e < num_experts) atomicAdd(&counts[e], 1);
  }
  __syncthreads();
  hist[w * 256 + tid] = counts[tid];
  for (int i = w * blockDim.x + tid; i < max_padded; i += gridDim.x * blockDim.x) sorted_ids[i] = numel;
}

extern "C" __global__ void __launch_bounds__(256)
strong_scatter(const int32_t* __restrict__ topk, int32_t* __restrict__ sorted_ids, int32_t* __restrict__ expert_ids,
               int32_t* __restrict__ post_pad, const int32_t* __restrict__ hist, int32_t numel, int32_t num_experts,
               int32_t block_size, int32_t num_expert_blocks, int32_t chunk) {
  __shared__ int32_t cursor[256];
  using Scan = hipcub::BlockScan<int32_t, 256>;
  __shared__ typename Scan::TempStorage scan_tmp;
  const int tid = threadIdx.x, w = blockIdx.x, nwg = gridDim.x;
  int cnt = 0, before = 0;
  if (tid < num_experts) {
    for (int v = 0; v < nwg; ++v) {
      int h = hist[v * 256 + tid];
      cnt += h;
      before += v < w ? h : 0;
    }
  }
  int aligned = CEILDIV(cnt, block_size) * block_size;
  int start, total;
  Scan(scan_tmp).ExclusiveSum(aligned, start, total);
  if (w == 0 && tid == 0) *post_pad = total;
  if (tid < num_experts && tid % nwg == w)
    for (int b = 0; b < aligned / block_size; ++b) expert_ids[start / block_size + b] = tid;
  for (int i = total / block_size + w * blockDim.x + tid; i < num_expert_blocks; i += nwg * blockDim.x)
    expert_ids[i] = 0;
  cursor[tid] = start + before;
  __syncthreads();
  const int lo = w * chunk, hi = min(lo + chunk, numel);
  for (int i = lo + tid; i < hi; i += blockDim.x) {
    int e = topk[i];
    if (e < num_experts) sorted_ids[atomicAdd(&cursor[e], 1)] = i;
  }
}

// ---------------------------------------------------------------------------
// v2: hand optimizations the Triton compiler applied on its own
//   * int4 (4 x int32) vector loads of topk_ids, vector stores for fills
//   * padding slots spread over all threads as (expert, slot) pairs
// ---------------------------------------------------------------------------
__device__ __forceinline__ void count4(int32_t* counts, int4 v, int num_experts) {
  if (v.x < num_experts) atomicAdd(&counts[v.x], 1);
  if (v.y < num_experts) atomicAdd(&counts[v.y], 1);
  if (v.z < num_experts) atomicAdd(&counts[v.z], 1);
  if (v.w < num_experts) atomicAdd(&counts[v.w], 1);
}

__device__ __forceinline__ void scatter4(int32_t* cursor, int32_t* sorted_ids, int4 v, int i, int num_experts) {
  if (v.x < num_experts) sorted_ids[atomicAdd(&cursor[v.x], 1)] = i;
  if (v.y < num_experts) sorted_ids[atomicAdd(&cursor[v.y], 1)] = i + 1;
  if (v.z < num_experts) sorted_ids[atomicAdd(&cursor[v.z], 1)] = i + 2;
  if (v.w < num_experts) sorted_ids[atomicAdd(&cursor[v.w], 1)] = i + 3;
}

// range [lo, hi): vector body (lo, hi multiples of 4 except the numel tail) + scalar tail
#define FOR_IDS(lo, hi, BODY4, BODY1)                                              \
  {                                                                                \
    const int vhi = (hi) & ~3;                                                     \
    for (int i = (lo) + 4 * tid; i < vhi; i += 4 * blockDim.x) {                   \
      int4 v = *reinterpret_cast<const int4*>(topk + i);                           \
      BODY4;                                                                       \
    }                                                                              \
    for (int i = vhi + tid; i < (hi); i += blockDim.x) {                           \
      int e = topk[i];                                                             \
      BODY1;                                                                       \
    }                                                                              \
  }

extern "C" __global__ void __launch_bounds__(1024)
strong2_fused(const int32_t* __restrict__ topk, int32_t* __restrict__ sorted_ids, int32_t* __restrict__ expert_ids,
              int32_t* __restrict__ post_pad, int32_t numel, int32_t num_experts, int32_t block_size,
              int32_t max_padded, int32_t num_expert_blocks) {
  __shared__ int32_t counts[256], s_cnt[256], s_start[256];
  using Scan = hipcub::BlockScan<int32_t, 1024>;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ int32_t s_total;
  const int tid = threadIdx.x;
  if (tid < 256) counts[tid] = 0;
  __syncthreads();
  FOR_IDS(0, numel, count4(counts, v, num_experts), if (e < num_experts) atomicAdd(&counts[e], 1));
  __syncthreads();
  int cnt = tid < num_experts ? counts[tid] : 0;
  int aligned = CEILDIV(cnt, block_size) * block_size;
  int start, total;
  Scan(scan_tmp).ExclusiveSum(aligned, start, total);
  if (tid < 256) { s_cnt[tid] = cnt; s_start[tid] = start; }
  if (tid == 0) { *post_pad = total; s_total = total; }
  if (tid < num_experts)
    for (int b = 0; b < aligned / block_size; ++b) expert_ids[start / block_size + b] = tid;
  __syncthreads();
  if (tid < 256) counts[tid] = start;
  total = s_total;
  // padding: all (expert, slot) pairs over all threads
  for (int p = tid; p < num_experts * block_size; p += blockDim.x) {
    int e = p / block_size, k = p - e * block_size;
    int c = s_cnt[e];
    if (k < CEILDIV(c, block_size) * block_size - c) sorted_ids[s_start[e] + c + k] = numel;
  }
  for (int i = total / block_size + tid; i < num_expert_blocks; i += blockDim.x) expert_ids[i] = 0;
  for (int i = total + tid; i < max_padded; i += blockDim.x) sorted_ids[i] = numel;
  __syncthreads();
  FOR_IDS(0, numel, scatter4(counts, sorted_ids, v, i, num_experts),
          if (e < num_experts) sorted_ids[atomicAdd(&counts[e], 1)] = i);
}

extern "C" __global__ void __launch_bounds__(256)
strong2_hist(const int32_t* __restrict__ topk, int32_t* __restrict__ sorted_ids, int32_t* __restrict__ hist,
             int32_t numel, int32_t num_experts, int32_t max_padded, int32_t chunk) {
  __shared__ int32_t counts[256];
  const int tid = threadIdx.x, w = blockIdx.x;
  counts[tid] = 0;
  __syncthreads();
  const int lo = w * chunk, hi = min(lo + chunk, numel);
  FOR_IDS(lo, hi, count4(counts, v, num_experts), if (e < num_experts) atomicAdd(&counts[e], 1));
  __syncthreads();
  hist[w * 256 + tid] = counts[tid];
  const int4 fill = make_int4(numel, numel, numel, numel);
  const int vmax = max_padded & ~3;
  for (int i = 4 * (w * blockDim.x + tid); i < vmax; i += 4 * gridDim.x * blockDim.x)
    *reinterpret_cast<int4*>(sorted_ids + i) = fill;
  if (w == 0 && tid < max_padded - vmax) sorted_ids[vmax + tid] = numel;
}

extern "C" __global__ void __launch_bounds__(256)
strong2_scatter(const int32_t* __restrict__ topk, int32_t* __restrict__ sorted_ids, int32_t* __restrict__ expert_ids,
                int32_t* __restrict__ post_pad, const int32_t* __restrict__ hist, int32_t numel, int32_t num_experts,
                int32_t block_size, int32_t num_expert_blocks, int32_t chunk) {
  __shared__ int32_t cursor[256];
  using Scan = hipcub::BlockScan<int32_t, 256>;
  __shared__ typename Scan::TempStorage scan_tmp;
  const int tid = threadIdx.x, w = blockIdx.x, nwg = gridDim.x;
  int cnt = 0, before = 0;
  if (tid < num_experts) {
    // issue the whole column of the hist table before consuming it (the Triton
    // version loads the [NWG, E] tile in one go; a serial loop stalls per load)
    int h[64];
#pragma unroll
    for (int v = 0; v < 64; ++v) h[v] = v < nwg ? hist[v * 256 + tid] : 0;
#pragma unroll
    for (int v = 0; v < 64; ++v) {
      cnt += h[v];
      before += v < w ? h[v] : 0;
    }
  }
  int aligned = CEILDIV(cnt, block_size) * block_size;
  int start, total;
  Scan(scan_tmp).ExclusiveSum(aligned, start, total);
  if (w == 0 && tid == 0) *post_pad = total;
  if (tid < num_experts && tid % nwg == w)
    for (int b = 0; b < aligned / block_size; ++b) expert_ids[start / block_size + b] = tid;
  for (int i = total / block_size + w * blockDim.x + tid; i < num_expert_blocks; i += nwg * blockDim.x)
    expert_ids[i] = 0;
  cursor[tid] = start + before;
  __syncthreads();
  const int lo = w * chunk, hi = min(lo + chunk, numel);
  FOR_IDS(lo, hi, scatter4(cursor, sorted_ids, v, i, num_experts),
          if (e < num_experts) sorted_ids[atomicAdd(&cursor[e], 1)] = i);
}
