// Strong HIP C inclusive cumsum over rows (fp32), the same two-kernel scheme as
// cpy_cumsum.py: chunk partial sums, then per-chunk scan + offset from the
// partials of earlier chunks. 256 threads x 16 elements (4 x float4) per chunk.
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <stdint.h>

constexpr int NT = 256, PER = 16, CHUNK = NT * PER;

__device__ __forceinline__ void load16(const float* xr, int64_t o0, int64_t n, float (&v)[PER]) {
  if (o0 + PER <= n && ((reinterpret_cast<uintptr_t>(xr + o0) & 15) == 0)) {
#pragma unroll
    for (int q = 0; q < PER / 4; ++q) {
      float4 t = *reinterpret_cast<const float4*>(xr + o0 + 4 * q);
      v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
  } else {
#pragma unroll
    for (int q = 0; q < PER; ++q) v[q] = o0 + q < n ? xr[o0 + q] : 0.f;
  }
}

extern "C" __global__ void __launch_bounds__(NT) scan_partials(const float* x, float* partial, int64_t n,
                                                               int64_t stride, int nc) {
  using Reduce = hipcub::BlockReduce<float, NT>;
  __shared__ typename Reduce::TempStorage tmp;
  const int c = blockIdx.x, row = blockIdx.y;
  float v[PER];
  load16(x + row * stride, (int64_t)c * CHUNK + threadIdx.x * PER, n, v);
  float s = 0.f;
#pragma unroll
  for (int q = 0; q < PER; ++q) s += v[q];
  s = Reduce(tmp).Sum(s);
  if (threadIdx.x == 0) partial[row * nc + c] = s;
}

extern "C" __global__ void __launch_bounds__(NT) scan_final(const float* x, float* y, const float* partial, int64_t n,
                                                            int64_t stride, int nc) {
  using Scan = hipcub::BlockScan<float, NT>;
  using Reduce = hipcub::BlockReduce<float, NT>;
  __shared__ typename Scan::TempStorage stmp;
  __shared__ typename Reduce::TempStorage rtmp;
  __shared__ float s_off;
  const int c = blockIdx.x, row = blockIdx.y;
  float p = 0.f;
  for (int i = threadIdx.x; i < c; i += NT) p += partial[row * nc + i];
  p = Reduce(rtmp).Sum(p);
  if (threadIdx.x == 0) s_off = p;
  const int64_t o0 = (int64_t)c * CHUNK + threadIdx.x * PER;
  const float* xr = x + row * stride;
  float v[PER];
  load16(xr, o0, n, v);
#pragma unroll
  for (int q = 1; q < PER; ++q) v[q] += v[q - 1];
  float excl;
  Scan(stmp).ExclusiveSum(v[PER - 1], excl);
  __syncthreads();
  excl += s_off;
  float* yr = y + row * stride;
  if (o0 + PER <= n && ((reinterpret_cast<uintptr_t>(yr + o0) & 15) == 0)) {
#pragma unroll
    for (int q = 0; q < PER / 4; ++q)
      *reinterpret_cast<float4*>(yr + o0 + 4 * q) =
          make_float4(v[4 * q] + excl, v[4 * q + 1] + excl, v[4 * q + 2] + excl, v[4 * q + 3] + excl);
  } else {
#pragma unroll
    for (int q = 0; q < PER; ++q)
      if (o0 + q < n) yr[o0 + q] = v[q] + excl;
  }
}
