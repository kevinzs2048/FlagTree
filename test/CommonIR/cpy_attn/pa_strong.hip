// Strong HIP C baseline: paged decode attention (one query token per sequence) for gfx1151 (wave32).
// KV layout [num_blocks, 16, Hkv, D] (flash / vLLM V1), D = 128, GQA group G query heads per KV head.
//
// grid (kv_head, split, seq), 256 threads = 8 waves. Each workgroup owns SPLIT_PAGES pages of one
// (seq, kv_head) and all G query heads that share it (KV read once for the group).
//   K pass: lane = (token parity, 8-dim chunk); 16-byte loads, 8 per page per lane; G dot products
//           per token reduced over the 16-lane row with DPP row_xmask; logits -> LDS.
//   softmax over the split's logits in LDS (exact max, no online rescaling).
//   V pass: same lane mapping; acc[G][8] += p * v; halves combined with permlanex16, waves via LDS.
// Splits: if one split, write the normalized output directly. Otherwise write (O, m, l) partials,
// take a ticket (agent-scope release/acquire); the last workgroup of the (seq, kv_head) merges all
// partials and resets the ticket -> one launch, no reduce kernel.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

#define D 128
#define NT 256
#define NW (NT / 32)

template <int M>
__device__ __forceinline__ float xor_lane(float v) {
  int i = __float_as_int(v);
  if constexpr (M == 16) i = __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false);
  else i = __builtin_amdgcn_mov_dpp(i, 0x160 + M, 0xf, 0xf, false);
  return __int_as_float(i);
}

template <bool BF16>
__device__ __forceinline__ void cvt8(const uint4 w, float (&f)[8]) {
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if constexpr (BF16) {
      f[2 * i] = __uint_as_float(u[i] << 16);
      f[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
    } else {
      typedef _Float16 h2 __attribute__((ext_vector_type(2)));
      h2 h = __builtin_bit_cast(h2, u[i]);
      f[2 * i] = (float)h.x;
      f[2 * i + 1] = (float)h.y;
    }
  }
}

template <bool BF16>
__device__ __forceinline__ uint16_t to16(float x) {
  if constexpr (BF16) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fff + ((u >> 16) & 1);  // RNE (inputs finite)
    return (uint16_t)(u >> 16);
  } else {
    _Float16 h = (_Float16)x;
    return __builtin_bit_cast(uint16_t, h);
  }
}

// Block-wide reduction of G values per thread (max or sum); result in st[0..G) after the call.
template <int G, bool MAX>
__device__ __forceinline__ void block_reduce(float (&v)[G], float (*red)[G], float* st, int w, int lane, int tid) {
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float x = v[g];
    x = MAX ? fmaxf(x, xor_lane<1>(x)) : x + xor_lane<1>(x);
    x = MAX ? fmaxf(x, xor_lane<2>(x)) : x + xor_lane<2>(x);
    x = MAX ? fmaxf(x, xor_lane<4>(x)) : x + xor_lane<4>(x);
    x = MAX ? fmaxf(x, xor_lane<8>(x)) : x + xor_lane<8>(x);
    x = MAX ? fmaxf(x, xor_lane<16>(x)) : x + xor_lane<16>(x);
    v[g] = x;
  }
  __syncthreads();  // red may still be read by a previous reduction
  if (lane < G) {
    float x = v[0];
#pragma unroll
    for (int g = 1; g < G; ++g) x = (lane == g) ? v[g] : x;
    red[w][lane] = x;
  }
  __syncthreads();
  if (tid < G) {
    float x = red[0][tid];
#pragma unroll
    for (int i = 1; i < NW; ++i) x = MAX ? fmaxf(x, red[i][tid]) : x + red[i][tid];
    st[tid] = x;
  }
  __syncthreads();
}

template <bool BF16, int G, int SP>
__device__ __forceinline__ void pa_body(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                        const uint16_t* __restrict__ vc, const int* __restrict__ bt,
                                        const int* __restrict__ seq_lens, uint16_t* __restrict__ out,
                                        float* __restrict__ part_o, float* __restrict__ part_ml,
                                        int* __restrict__ counters, int bt_stride, int Hkv, int split_pages,
                                        int max_splits, float scale_log2) {
  constexpr int LOGITS = SP * 16 * G;
  constexpr int COMB = NW * G * D;
  constexpr int SMEM = LOGITS > COMB ? LOGITS : COMB;
  __shared__ float sm[SMEM];
  __shared__ float red[NW][G];
  __shared__ float stat[2][G];
  __shared__ int last_flag;

  const int h = blockIdx.x, s = blockIdx.y, b = blockIdx.z;  // heads fastest: the Hkv rows of a token share DRAM rows
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, half = lane >> 4, c = lane & 15;
  const int L = seq_lens[b];
  const int npages = (L + 15) >> 4;
  const int nsplit = (npages + split_pages - 1) / split_pages;
  if (s >= nsplit) return;
  const int p0 = s * split_pages, p1 = min(p0 + split_pages, npages);
  const int t0 = p0 * 16, ntok = min(p1 * 16, L) - t0;
  const int Hq = Hkv * G;
  const size_t tok_stride = (size_t)Hkv * D;

  // q chunk for this lane, pre-scaled by scale*log2(e)
  float qf[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(q + ((size_t)b * Hq + h * G + g) * D + c * 8);
    cvt8<BF16>(w4, qf[g]);
#pragma unroll
    for (int e = 0; e < 8; ++e) qf[g][e] *= scale_log2;
  }
  const int* btb = bt + (size_t)b * bt_stride;

  // ---- K pass ----
  for (int p = p0 + w; p < p1; p += NW) {
    const size_t base = ((size_t)btb[p] * 16 * Hkv + h) * D + c * 8;
    uint4 kw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) kw[i] = *reinterpret_cast<const uint4*>(kc + base + (2 * i + half) * tok_stride);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float kf[8];
      cvt8<BF16>(kw[i], kf);
      float d[G];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) a = fmaf(qf[g][e], kf[e], a);
        d[g] = a;
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        d[g] += xor_lane<1>(d[g]);
        d[g] += xor_lane<2>(d[g]);
        d[g] += xor_lane<4>(d[g]);
        d[g] += xor_lane<8>(d[g]);
      }
      const int tl = (p - p0) * 16 + 2 * i + half;
      float mine = d[0];
#pragma unroll
      for (int g = 1; g < G; ++g) mine = (c == g) ? d[g] : mine;
      if (c < G) sm[tl * G + c] = (t0 + tl < L) ? mine : -INFINITY;
    }
  }
  __syncthreads();

  // ---- softmax over the split (base-2 logits) ----
  float mx[G], sum[G];
#pragma unroll
  for (int g = 0; g < G; ++g) mx[g] = -INFINITY;
  for (int t = tid; t < ntok; t += NT)
#pragma unroll
    for (int g = 0; g < G; ++g) mx[g] = fmaxf(mx[g], sm[t * G + g]);
#pragma unroll
  for (int g = 0; g < G; ++g) {
    mx[g] = fmaxf(mx[g], xor_lane<1>(mx[g]));
    mx[g] = fmaxf(mx[g], xor_lane<2>(mx[g]));
    mx[g] = fmaxf(mx[g], xor_lane<4>(mx[g]));
    mx[g] = fmaxf(mx[g], xor_lane<8>(mx[g]));
    mx[g] = fmaxf(mx[g], xor_lane<16>(mx[g]));
  }
  if (lane < G) {
    float v = mx[0];
#pragma unroll
    for (int g = 1; g < G; ++g) v = (lane == g) ? mx[g] : v;
    red[w][lane] = v;
  }
  __syncthreads();
  if (tid < G) {
    float v = red[0][tid];
#pragma unroll
    for (int i = 1; i < NW; ++i) v = fmaxf(v, red[i][tid]);
    stat[0][tid] = v;
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) { mx[g] = stat[0][g]; sum[g] = 0.f; }
  for (int t = tid; t < ntok; t += NT)
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float e = exp2f(sm[t * G + g] - mx[g]);
      sm[t * G + g] = e;
      sum[g] += e;
    }
  // tokens past L inside the last page: p = 0
  for (int t = ntok + tid; t < ((ntok + 15) & ~15); t += NT)
#pragma unroll
    for (int g = 0; g < G; ++g) sm[t * G + g] = 0.f;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    sum[g] += xor_lane<1>(sum[g]);
    sum[g] += xor_lane<2>(sum[g]);
    sum[g] += xor_lane<4>(sum[g]);
    sum[g] += xor_lane<8>(sum[g]);
    sum[g] += xor_lane<16>(sum[g]);
  }
  __syncthreads();  // red reuse
  if (lane < G) {
    float v = sum[0];
#pragma unroll
    for (int g = 1; g < G; ++g) v = (lane == g) ? sum[g] : v;
    red[w][lane] = v;
  }
  __syncthreads();
  if (tid < G) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) v += red[i][tid];
    stat[1][tid] = v;
  }

  // ---- V pass ----
  float acc[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
  for (int p = p0 + w; p < p1; p += NW) {
    const size_t base = ((size_t)btb[p] * 16 * Hkv + h) * D + c * 8;
    uint4 vw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) vw[i] = *reinterpret_cast<const uint4*>(vc + base + (2 * i + half) * tok_stride);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float vf[8];
      cvt8<BF16>(vw[i], vf);
      const int tl = (p - p0) * 16 + 2 * i + half;
      float pg[G];
#pragma unroll
      for (int g = 0; g < G; ++g) pg[g] = sm[tl * G + g];
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = fmaf(pg[g], vf[e], acc[g][e]);
    }
  }
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] += xor_lane<16>(acc[g][e]);
  __syncthreads();  // logits no longer needed -> reuse sm for the wave combine
  if (half == 0)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int e = 0; e < 8; ++e) sm[(w * G + g) * D + c * 8 + e] = acc[g][e];
  __syncthreads();

  const size_t bh = (size_t)b * Hkv + h;
  if (nsplit == 1) {
    for (int o = tid; o < G * D; o += NT) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < NW; ++i) v += sm[i * G * D + o];
      const int g = o / D;
      out[(b * Hq + h * G + g) * D + (o % D)] = to16<BF16>(v / stat[1][g]);
    }
    return;
  }
  float* po = part_o + (bh * max_splits + s) * G * D;
  for (int o = tid; o < G * D; o += NT) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) v += sm[i * G * D + o];
    po[o] = v;
  }
  if (tid < G) {
    part_ml[(bh * max_splits + s) * 2 * G + tid] = stat[0][tid];
    part_ml[(bh * max_splits + s) * 2 * G + G + tid] = stat[1][tid];
  }
#ifdef NOMERGE
  return;
#endif
#ifndef NOFENCE
  __threadfence();
#endif
  __syncthreads();
  if (tid == 0) last_flag = (atomicAdd(&counters[bh], 1) == nsplit - 1);
  __syncthreads();
  if (!last_flag) return;
  __threadfence();
  // ---- merge (last workgroup): split weights computed in parallel into LDS, then a wide sum ----
  {
    const float* ml = part_ml + bh * max_splits * 2 * G;
    float M[G], S[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { M[g] = -INFINITY; S[g] = 0.f; }
    for (int i = tid; i < nsplit; i += NT)
#pragma unroll
      for (int g = 0; g < G; ++g) M[g] = fmaxf(M[g], ml[i * 2 * G + g]);
    block_reduce<G, true>(M, red, stat[0], w, lane, tid);
#pragma unroll
    for (int g = 0; g < G; ++g) M[g] = stat[0][g];
    for (int i = tid; i < nsplit; i += NT)
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float e = exp2f(ml[i * 2 * G + g] - M[g]);
        sm[i * G + g] = e;
        S[g] += e * ml[i * 2 * G + G + g];
      }
    block_reduce<G, false>(S, red, stat[1], w, lane, tid);
    const float* pob = part_o + bh * max_splits * G * D;
    for (int o = tid; o < G * D; o += NT) {
      const int g = o / D;
      float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
      int i = 0;
      for (; i + 4 <= nsplit; i += 4) {
        v0 = fmaf(pob[(size_t)(i + 0) * G * D + o], sm[(i + 0) * G + g], v0);
        v1 = fmaf(pob[(size_t)(i + 1) * G * D + o], sm[(i + 1) * G + g], v1);
        v2 = fmaf(pob[(size_t)(i + 2) * G * D + o], sm[(i + 2) * G + g], v2);
        v3 = fmaf(pob[(size_t)(i + 3) * G * D + o], sm[(i + 3) * G + g], v3);
      }
      for (; i < nsplit; ++i) v0 = fmaf(pob[(size_t)i * G * D + o], sm[i * G + g], v0);
      out[(b * Hq + h * G + g) * D + (o % D)] = to16<BF16>(((v0 + v1) + (v2 + v3)) / stat[1][g]);
    }
  }
  if (tid == 0) counters[bh] = 0;
}

#define INST(NAME, BF, G, SP)                                                                                  \
  extern "C" __global__ void __launch_bounds__(NT) NAME(                                                       \
      const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const int* bt, const int* sl, uint16_t* out,  \
      float* po, float* pml, int* cnt, int bt_stride, int Hkv, int split_pages, int max_splits, float sc) {    \
    pa_body<BF, G, SP>(q, kc, vc, bt, sl, out, po, pml, cnt, bt_stride, Hkv, split_pages, max_splits, sc);     \
  }
INST(pa_strong_bf16_g4, true, 4, 64)
INST(pa_strong_f16_g4, false, 4, 64)
INST(pa_strong_bf16_g8, true, 8, 32)
INST(pa_strong_f16_g8, false, 8, 32)
