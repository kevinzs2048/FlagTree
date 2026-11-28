// vLLM v0.11.0 csrc/moe/topk_softmax_kernels.cu, topkGatingSoftmax, ported
// standalone for gfx1151 (wave32): kernel body unchanged except
// VLLM_SHFL_XOR_SYNC_WIDTH -> __shfl_xor and the AlignedArray helper; launched
// with the same template parameters vLLM picks on ROCm wave32
// (WARPS_PER_TB = 4, BYTES_PER_LDG = 16), int32 indices.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

template <typename T, int N, int Alignment = sizeof(T) * N>
class alignas(Alignment) AlignedArray {
  float data[N];
};

template <int VPT, int NUM_EXPERTS, int WARPS_PER_CTA, int BYTES_PER_LDG, int WARP_SIZE_PARAM, typename IndType>
__device__ __forceinline__ void topkGatingSoftmax(const float* input, const bool* finished, float* output,
                                                  const int num_rows, IndType* indices, int* source_rows, const int k,
                                                  const int start_expert, const int end_expert) {
  static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(float);
  static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
  static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
  static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;
  static_assert(VPT % ELTS_PER_LDG == 0, "");
  static_assert(WARP_SIZE_PARAM % THREADS_PER_ROW == 0, "");
  static constexpr int ELTS_PER_WARP = WARP_SIZE_PARAM * VPT;
  static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
  static constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP;

  const int cta_base_row = blockIdx.x * ROWS_PER_CTA;
  const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;
  const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
  const int thread_row = warp_base_row + thread_row_in_warp;
  if (thread_row >= num_rows) return;
  const bool row_is_active = finished ? !finished[thread_row] : true;
  const float* thread_row_ptr = input + thread_row * ELTS_PER_ROW;
  const int thread_group_idx = threadIdx.x % THREADS_PER_ROW;
  const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
  const float* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;
  using AccessType = AlignedArray<float, ELTS_PER_LDG>;
  float row_chunk[VPT];
  AccessType* row_chunk_vec_ptr = reinterpret_cast<AccessType*>(&row_chunk);
  const AccessType* vec_thread_read_ptr = reinterpret_cast<const AccessType*>(thread_read_ptr);
#pragma unroll
  for (int ii = 0; ii < LDG_PER_THREAD; ++ii) row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * THREADS_PER_ROW];

  float thread_max = row_chunk[0];
#pragma unroll
  for (int ii = 1; ii < VPT; ++ii) thread_max = max(thread_max, row_chunk[ii]);
#pragma unroll
  for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
    thread_max = max(thread_max, __shfl_xor(thread_max, mask, THREADS_PER_ROW));
  float row_sum = 0;
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) {
    row_chunk[ii] = expf(row_chunk[ii] - thread_max);
    row_sum += row_chunk[ii];
  }
#pragma unroll
  for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) row_sum += __shfl_xor(row_sum, mask, THREADS_PER_ROW);
  const float reciprocal_row_sum = 1.f / row_sum;
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) row_chunk[ii] = row_chunk[ii] * reciprocal_row_sum;

  int start_col = first_elt_read_by_thread;
  static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;
  for (int k_idx = 0; k_idx < k; ++k_idx) {
    float max_val = row_chunk[0];
    int expert = start_col;
#pragma unroll
    for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
      for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
        float val = row_chunk[ldg * ELTS_PER_LDG + ii];
        if (val > max_val) { max_val = val; expert = col + ii; }
      }
    }
#pragma unroll
    for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      float other_max = __shfl_xor(max_val, mask, THREADS_PER_ROW);
      int other_expert = __shfl_xor(expert, mask, THREADS_PER_ROW);
      if (other_max > max_val || (other_max == max_val && other_expert < expert)) {
        max_val = other_max;
        expert = other_expert;
      }
    }
    if (thread_group_idx == 0) {
      const bool node_uses_expert = expert >= start_expert && expert < end_expert;
      const bool should_process_row = row_is_active && node_uses_expert;
      const int idx = k * thread_row + k_idx;
      output[idx] = max_val;
      indices[idx] = should_process_row ? (expert - start_expert) : NUM_EXPERTS;
      source_rows[idx] = k_idx * num_rows + thread_row;
    }
    if (k_idx + 1 < k) {
      const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
      const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
      if (thread_group_idx == thread_to_clear_in_group) {
        const int offset_for_expert = expert % ELTS_PER_LDG;
        row_chunk[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = -10000.f;
      }
    }
  }
}

// TopkConstants for wave32, BYTES_PER_LDG = min(16, 4*E):
//   E=256: VPT=8 (THREADS_PER_ROW 32, 1 row/warp); E=128: VPT=4 (32, 1); E=64: VPT=4 (16, 2 rows/warp)
#define INST(E, VPT, W)                                                                                           \
  extern "C" __global__ void __launch_bounds__(32 * W)                                                             \
      vllm_topk_softmax_e##E##_w##W(const float* in, float* out, int* ind, int* src, int rows, int k) {             \
    topkGatingSoftmax<VPT, E, W, 16, 32, int>(in, nullptr, out, rows, ind, src, k, 0, E);                          \
  }
// W = WARPS_PER_TB: 4 is what vLLM launches; 1 and 2 are the RDNA-tuned strong-C variants
INST(64, 4, 4) INST(128, 4, 4) INST(256, 8, 4)
INST(64, 4, 2) INST(128, 4, 2) INST(256, 8, 2)
INST(64, 4, 1) INST(128, 4, 1) INST(256, 8, 1)

// ---------------------------------------------------------------------------
// Strong C v2 for RDNA (wave32): same algorithm (one wave per row, butterfly
// reductions, k argmax steps), but cross-lane exchange through DPP row_xmask
// (xor 1..8 inside a 16-lane row) and v_permlanex16 (xor 16) instead of
// __shfl_xor (which lowers to ds_bpermute through LDS on gfx11), and k as a
// template parameter so the selection loop is fully unrolled.
// ---------------------------------------------------------------------------
template <int M>
__device__ __forceinline__ int xor_lane(int v) {
  if constexpr (M == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false);
  else return __builtin_amdgcn_mov_dpp(v, 0x160 + M, 0xf, 0xf, false);  // DPP row_xmask:M
}
template <int M>
__device__ __forceinline__ float xor_lane(float v) {
  return __int_as_float(xor_lane<M>(__float_as_int(v)));
}
#define BFLY(OP) OP(16) OP(8) OP(4) OP(2) OP(1)

template <int E, int K>
__device__ __forceinline__ void topk_softmax_dpp(const float* __restrict__ in, float* __restrict__ out,
                                                 int* __restrict__ ind, int* __restrict__ src, int rows) {
  constexpr int VPT = E / 32;  // values per lane, lane l holds columns [l*4 + 128*j .. +3] like vLLM
  constexpr int LDG = VPT / 4;
  const int lane = threadIdx.x;
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= rows) return;
  float v[VPT];
#pragma unroll
  for (int j = 0; j < LDG; ++j) {
    float4 t = *reinterpret_cast<const float4*>(in + (size_t)row * E + j * 128 + lane * 4);
    v[4 * j] = t.x; v[4 * j + 1] = t.y; v[4 * j + 2] = t.z; v[4 * j + 3] = t.w;
  }
  float mx = v[0];
#pragma unroll
  for (int i = 1; i < VPT; ++i) mx = fmaxf(mx, v[i]);
#define MXS(M) mx = fmaxf(mx, xor_lane<M>(mx));
  BFLY(MXS)
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < VPT; ++i) { v[i] = __expf(v[i] - mx); s += v[i]; }
#define SMS(M) s += xor_lane<M>(s);
  BFLY(SMS)
  const float inv = 1.f / s;
#pragma unroll
  for (int i = 0; i < VPT; ++i) v[i] *= inv;
#pragma unroll
  for (int kk = 0; kk < K; ++kk) {
    float bv = v[0];
    int bi = lane * 4;
#pragma unroll
    for (int j = 0; j < LDG; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float t = v[4 * j + q];
        if (t > bv) { bv = t; bi = j * 128 + lane * 4 + q; }
      }
#define AMS(M)                                                  \
  {                                                               \
    const float ov = xor_lane<M>(bv);                             \
    const int oi = xor_lane<M>(bi);                               \
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }   \
  }
    BFLY(AMS)
    if (lane == 0) {
      out[row * K + kk] = bv;
      ind[row * K + kk] = bi;
      src[row * K + kk] = kk * rows + row;
    }
    if ((bi >> 2) % 32 == lane) v[(bi / 128) * 4 + (bi & 3)] = -10000.f;
  }
}

#define INST2(E, K)                                                                                               \
  extern "C" __global__ void __launch_bounds__(32) strong_dpp_e##E##_k##K(const float* in, float* out, int* ind, \
                                                                            int* src, int rows) {               \
    topk_softmax_dpp<E, K>(in, out, ind, src, rows);                                                            \
  }
INST2(128, 8)
INST2(256, 8)
