// Strong HIP C baseline for vocabulary top-k on gfx1151 (wave32): the same
// two-stage radix select as cpy_topk.py, written by hand with C-only tools:
// keys in a per-thread register array, LDS histogram, wave32 __shfl_up scan
// to locate the k-th digit, LDS counters for output slots, rank sort of the
// final K survivors. Keys: uint32 (fp32) or uint16 (bf16/fp16) bit patterns.
#include <hip/hip_runtime.h>
#include <stdint.h>

template <typename U>
__device__ __forceinline__ U to_key(U b, U inf) {  // every NaN -> largest key (torch.topk order)
  const U top = U(U(1) << (sizeof(U) * 8 - 1));
  if (U(b & U(~top)) > inf) return U(~U(0));
  return U(b ^ ((b & top) ? U(~U(0)) : top));
}
template <typename U>
__device__ __forceinline__ U from_key(U k) {
  const U top = U(U(1) << (sizeof(U) * 8 - 1));
  return U(k ^ ((k & top) ? top : U(~U(0))));
}

// Exact radix select over NT*PER keys held as key[PER] per thread.
// Returns the K-th largest key and how many elements equal to it are needed.
template <typename U, int NT, int PER>
__device__ __forceinline__ void radix_select(const U (&key)[PER], int K, U& thr, int& k_rem_out, int* hist,
                                             int* ctl) {
  U desired = 0, dmask = 0;
  int k_rem = K;
  const int tid = threadIdx.x;
#pragma unroll
  for (int pos = int(sizeof(U)) * 8 - 8; pos >= 0; pos -= 8) {
    for (int b = tid; b < 256; b += NT) hist[b] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PER; ++j)
      if (U(key[j] & dmask) == desired) atomicAdd(&hist[(key[j] >> pos) & 255], 1);
    __syncthreads();
    if (tid < 32) {  // one wave: lane l owns bins 255-8l .. 248-8l (high digits first)
      const int lane = tid, base = 255 - 8 * lane;
      int c[8], s = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) { c[q] = hist[base - q]; s += c[q]; }
      int inc = s;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up(inc, o, 32);
        if (lane >= o) inc += v;
      }
      const int exc = inc - s;
      if (exc < k_rem && inc >= k_rem) {
        int acc = exc;
        for (int q = 0; q < 8; ++q) {
          if (acc + c[q] >= k_rem) { ctl[0] = base - q; ctl[1] = k_rem - acc; break; }
          acc += c[q];
        }
      }
    }
    __syncthreads();
    const int d = ctl[0];
    k_rem = ctl[1];
    desired = U(desired | U(U(d) << pos));
    dmask = U(dmask | U(U(255) << pos));
    __syncthreads();
  }
  thr = desired;
  k_rem_out = k_rem;
}

template <typename U, int NT = 64, int PER = 32>
__device__ __forceinline__ void stage1(const U* __restrict__ x, U* __restrict__ cand_key, int* __restrict__ cand_idx,
                                       int n_cols, int stride, int K, int n_chunks, U inf) {
  constexpr int CHUNK = NT * PER;
  __shared__ int hist[256];
  __shared__ int ctl[4];
  const int tid = threadIdx.x, c = blockIdx.x, row = blockIdx.y;
  const U* xr = x + (size_t)row * stride;
  U key[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int o = c * CHUNK + j * NT + tid;
    key[j] = o < n_cols ? to_key(xr[o], inf) : U(0);
  }
  U thr;
  int k_rem;
  radix_select<U, NT, PER>(key, K, thr, k_rem, hist, ctl);
  if (tid == 0) { ctl[2] = 0; ctl[3] = 0; }
  __syncthreads();
  const int n_gt = K - k_rem;
  const size_t base = ((size_t)row * n_chunks + c) * K;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const U k = key[j];
    int slot = -1;
    if (k > thr) slot = atomicAdd(&ctl[2], 1);
    else if (k == thr) { int r = atomicAdd(&ctl[3], 1); if (r < k_rem) slot = n_gt + r; }
    if (slot >= 0) { cand_key[base + slot] = k; cand_idx[base + slot] = c * CHUNK + j * NT + tid; }
  }
}

template <typename U>
__device__ __forceinline__ void stage2(const U* __restrict__ cand_key, const int* __restrict__ cand_idx,
                                       U* __restrict__ out_v, long long* __restrict__ out_i, int K, int n_chunks) {
  constexpr int NT = 256, PER = 24;  // up to 6144 candidates
  __shared__ int hist[256];
  __shared__ int ctl[4];
  __shared__ unsigned long long sel[64];
  const int tid = threadIdx.x, row = blockIdx.x, n = n_chunks * K;
  U key[PER];
  int idx[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int o = j * NT + tid;
    const bool m = o < n;
    key[j] = m ? cand_key[(size_t)row * n + o] : U(0);
    idx[j] = m ? cand_idx[(size_t)row * n + o] : 0;
  }
  U thr;
  int k_rem;
  radix_select<U, NT, PER>(key, K, thr, k_rem, hist, ctl);
  if (tid < 64) sel[tid] = 0;
  if (tid == 0) { ctl[2] = 0; ctl[3] = 0; }
  __syncthreads();
  const int n_gt = K - k_rem;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const U k = key[j];
    int slot = -1;
    if (k > thr) slot = atomicAdd(&ctl[2], 1);
    else if (k == thr) { int r = atomicAdd(&ctl[3], 1); if (r < k_rem) slot = n_gt + r; }
    if (slot >= 0)
      sel[slot] = ((unsigned long long)k << 32) | (0xFFFFFFFFull - (unsigned)idx[j]);
  }
  __syncthreads();
  if (tid < K) {  // rank sort of K distinct packed values
    const unsigned long long me = sel[tid];
    int rank = 0;
    for (int q = 0; q < K; ++q) rank += sel[q] > me;
    out_v[(size_t)row * K + rank] = from_key(U(me >> 32));
    out_i[(size_t)row * K + rank] = (long long)(0xFFFFFFFFull - (me & 0xFFFFFFFFull));
  }
}

extern "C" __global__ void __launch_bounds__(64) topk_s1_u32(const uint32_t* x, uint32_t* ck, int* ci, int n, int s,
                                                              int K, int nc, uint32_t inf) { stage1<uint32_t>(x, ck, ci, n, s, K, nc, inf); }
extern "C" __global__ void __launch_bounds__(64) topk_s1_u16(const uint16_t* x, uint16_t* ck, int* ci, int n, int s,
                                                              int K, int nc, uint16_t inf) { stage1<uint16_t>(x, ck, ci, n, s, K, nc, inf); }
extern "C" __global__ void __launch_bounds__(256) topk_s2_u32(const uint32_t* ck, const int* ci, uint32_t* ov,
                                                               long long* oi, int K, int nc) {
  stage2<uint32_t>(ck, ci, ov, oi, K, nc);
}
extern "C" __global__ void __launch_bounds__(256) topk_s2_u16(const uint16_t* ck, const int* ci, uint16_t* ov,
                                                               long long* oi, int K, int nc) {
  stage2<uint16_t>(ck, ci, ov, oi, K, nc);
}

// 256-thread variant (8 keys per thread) for launches with few workgroups
extern "C" __global__ void __launch_bounds__(256) topk_s1w_u32(const uint32_t* x, uint32_t* ck, int* ci, int n, int s,
                                                                int K, int nc, uint32_t inf) {
  stage1<uint32_t, 256, 8>(x, ck, ci, n, s, K, nc, inf);
}
extern "C" __global__ void __launch_bounds__(256) topk_s1w_u16(const uint16_t* x, uint16_t* ck, int* ci, int n, int s,
                                                                int K, int nc, uint16_t inf) {
  stage1<uint16_t, 256, 8>(x, ck, ci, n, s, K, nc, inf);
}
