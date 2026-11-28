// Counterfactual C kernels for "why is CPY's single-row RMS_NORM*w faster than ggml's":
//   v0  ggml-like: 1024 threads, runtime column loop (one 4-byte load per trip), __shfl_xor + LDS reduce
//   v1  ncols known at compile time: loads fully unrolled, float4, 256 threads; __shfl_xor reduce
//   v2  v1 + DPP / permlanex16 wave reduction (what Triton's AMD backend emits)
#include <hip/hip_runtime.h>

template <int M>
__device__ __forceinline__ float xor_lane(float v) {
  int i = __float_as_int(v);
  if constexpr (M == 16) i = __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false);
  else i = __builtin_amdgcn_mov_dpp(i, 0x160 + M, 0xf, 0xf, false);
  return __int_as_float(i);
}
__device__ __forceinline__ float wave_sum_shfl(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m, 32);
  return v;
}
__device__ __forceinline__ float wave_sum_dpp(float v) {
  v += xor_lane<1>(v); v += xor_lane<2>(v); v += xor_lane<4>(v); v += xor_lane<8>(v); v += xor_lane<16>(v);
  return v;
}
template <int NT, bool DPP>
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float red[NT / 32];
  v = DPP ? wave_sum_dpp(v) : wave_sum_shfl(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = l < NT / 32 ? red[l] : 0.f;
  return DPP ? wave_sum_dpp(t) : wave_sum_shfl(t);
}

extern "C" __global__ void __launch_bounds__(1024) rms_v0(const float* x, const float* wt, float* y, int ncols, float eps) {
  const float* xr = x + (size_t) blockIdx.x * ncols;
  float* yr = y + (size_t) blockIdx.x * ncols;
  float s = 0.f;
  for (int c = threadIdx.x; c < ncols; c += 1024) { const float v = xr[c]; s += v * v; }
  s = block_sum<1024, false>(s);
  const float sc = rsqrtf(s / ncols + eps);
  for (int c = threadIdx.x; c < ncols; c += 1024) yr[c] = sc * xr[c] * wt[c];
}

template <int NCOLS, int NT, bool DPP>
__device__ __forceinline__ void rms_static(const float* x, const float* wt, float* y, float eps) {
  constexpr int V = NCOLS / (4 * NT);  // float4 per thread
  static_assert(NCOLS % (4 * NT) == 0, "");
  const float4* xr = (const float4*) (x + (size_t) blockIdx.x * NCOLS);
  float4* yr = (float4*) (y + (size_t) blockIdx.x * NCOLS);
  const float4* w4 = (const float4*) wt;
  float4 v[V];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < V; ++i) v[i] = xr[i * NT + threadIdx.x];
#pragma unroll
  for (int i = 0; i < V; ++i) s += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
  s = block_sum<NT, DPP>(s);
  const float sc = rsqrtf(s / NCOLS + eps);
#pragma unroll
  for (int i = 0; i < V; ++i) {
    const float4 w = w4[i * NT + threadIdx.x];
    yr[i * NT + threadIdx.x] = make_float4(sc * v[i].x * w.x, sc * v[i].y * w.y, sc * v[i].z * w.z, sc * v[i].w * w.w);
  }
}
// v3: v2 + weight loads issued before the reduction (Triton issues every independent load up front)
template <int NCOLS, int NT>
__device__ __forceinline__ void rms_static_wfirst(const float* x, const float* wt, float* y, float eps) {
  constexpr int V = NCOLS / (4 * NT);
  const float4* xr = (const float4*) (x + (size_t) blockIdx.x * NCOLS);
  float4* yr = (float4*) (y + (size_t) blockIdx.x * NCOLS);
  const float4* w4 = (const float4*) wt;
  float4 v[V], w[V];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < V; ++i) v[i] = xr[i * NT + threadIdx.x];
#pragma unroll
  for (int i = 0; i < V; ++i) w[i] = w4[i * NT + threadIdx.x];
#pragma unroll
  for (int i = 0; i < V; ++i) s += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
  s = block_sum<NT, true>(s);
  const float sc = rsqrtf(s / NCOLS + eps);
#pragma unroll
  for (int i = 0; i < V; ++i)
    yr[i * NT + threadIdx.x] = make_float4(sc * v[i].x * w[i].x, sc * v[i].y * w[i].y, sc * v[i].z * w[i].z, sc * v[i].w * w[i].w);
}
extern "C" __global__ void __launch_bounds__(256) rms_v3_5120(const float* x, const float* wt, float* y, int, float eps) {
  rms_static_wfirst<5120, 256>(x, wt, y, eps);
}
extern "C" __global__ void __launch_bounds__(256) rms_v1_5120(const float* x, const float* wt, float* y, int, float eps) {
  rms_static<5120, 256, false>(x, wt, y, eps);
}
extern "C" __global__ void __launch_bounds__(256) rms_v2_5120(const float* x, const float* wt, float* y, int, float eps) {
  rms_static<5120, 256, true>(x, wt, y, eps);
}
