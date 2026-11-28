// Strong HIP C v2: paged decode attention, single pass with online softmax, NW waves per workgroup.
// Same layout / grid / split-merge as pa_strong.hip (v1, two-pass); differences:
//   * per wave, per page: issue the 8 K and 8 V 16-byte loads together, then scores (DPP row
//     reductions), page max via permlanex16, online rescale of (m, l, acc) -- no logits in LDS and no
//     barrier between a K pass and a V pass;
//   * waves are merged once at the end (rescale by 2^(m_w - M)), then the v1 tail (direct store or
//     partial + ticket + last-workgroup merge).
#include <hip/hip_runtime.h>
#include <stdint.h>

#define D 128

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
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
  } else {
    _Float16 h = (_Float16)x;
    return __builtin_bit_cast(uint16_t, h);
  }
}

template <bool BF16>
__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
  if constexpr (BF16) {
    typedef __bf16 bf2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf2, a), __builtin_bit_cast(bf2, b), c, false);
  } else {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
  }
}

template <int G, int NW, bool MAX>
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
  __syncthreads();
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

template <bool BF16, int G, int NW, bool PF, bool COOP = false>
__device__ __forceinline__ void pa2_body(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, const int* __restrict__ bt,
                                         const int* __restrict__ seq_lens, uint16_t* __restrict__ out,
                                         float* __restrict__ part_o, float* __restrict__ part_ml,
                                         int* __restrict__ counters, int bt_stride, int Hkv, int split_pages,
                                         int max_splits, float scale_log2) {
  constexpr int NT = NW * 32;
  constexpr int COMB = NW * G * D;
  constexpr int SMEM = COMB > 1024 * G ? COMB : 1024 * G;  // also holds <= 1024 split weights in the merge
  __shared__ float sm[SMEM];
  __shared__ float red[NW][G];
  __shared__ float stat[2][G];
  __shared__ int last_flag;

  const int h = blockIdx.x, s = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, half = lane >> 4, c = lane & 15;
  const int L = seq_lens[b];
  const int npages = (L + 15) >> 4;
  const int nsplit = (npages + split_pages - 1) / split_pages;
  if (s >= nsplit) return;
  const int p0 = s * split_pages, p1 = min(p0 + split_pages, npages);
  const int Hq = Hkv * G;
  const size_t tok_stride = (size_t)Hkv * D;

  // q scaled by scale*log2(e), rounded once to the KV dtype and kept packed (v_dot2_f32_{bf16,f16})
  uint32_t qp[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(q + ((size_t)b * Hq + h * G + g) * D + c * 8);
    float f[8];
    cvt8<BF16>(w4, f);
#pragma unroll
    for (int e = 0; e < 4; ++e)
      qp[g][e] = uint32_t(to16<BF16>(f[2 * e] * scale_log2)) | (uint32_t(to16<BF16>(f[2 * e + 1] * scale_log2)) << 16);
  }
  const int* btb = bt + (size_t)b * bt_stride;

  float m[G], l[G], acc[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] = 0.f;
  }
  // COOP: every wave takes 16/NW tokens of EVERY page (workgroup walks pages in order, like the
  // Triton tile loop); otherwise wave w takes whole pages p0+w, p0+w+NW, ...
  constexpr int I = COOP ? 8 / NW : 8;
  const int tok0 = COOP ? w * (16 / NW) : 0;
  auto load_page = [&](int phys, uint4 (&kw)[8], uint4 (&vw)[8]) {
    const size_t base = ((size_t)phys * 16 * Hkv + h) * D + c * 8;
#pragma unroll
    for (int i = 0; i < I; ++i) kw[i] = *reinterpret_cast<const uint4*>(kc + base + (tok0 + 2 * i + half) * tok_stride);
#pragma unroll
    for (int i = 0; i < I; ++i) vw[i] = *reinterpret_cast<const uint4*>(vc + base + (tok0 + 2 * i + half) * tok_stride);
  };
  auto compute = [&](int p, const uint4 (&kw)[8], const uint4 (&vw)[8]) {
    float sc[8][G];
#pragma unroll
    for (int i = 0; i < I; ++i) {
      const uint32_t ku[4] = {kw[i].x, kw[i].y, kw[i].z, kw[i].w};
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) a = dot2<BF16>(qp[g][e], ku[e], a);
        a += xor_lane<1>(a);
        a += xor_lane<2>(a);
        a += xor_lane<4>(a);
        a += xor_lane<8>(a);
        sc[i][g] = (p * 16 + tok0 + 2 * i + half < L) ? a : -INFINITY;
      }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float pm = sc[0][g];
#pragma unroll
      for (int i = 1; i < I; ++i) pm = fmaxf(pm, sc[i][g]);
      pm = fmaxf(pm, xor_lane<16>(pm));
      const float mn = fmaxf(m[g], pm);
      const float mref = (COOP && mn == -INFINITY) ? 0.f : mn;  // COOP: a wave may see only masked tokens
      const float alpha = exp2f(m[g] - mref);
      float ps = 0.f;
#pragma unroll
      for (int i = 0; i < I; ++i) {
        sc[i][g] = exp2f(sc[i][g] - mref);
        ps += sc[i][g];
      }
      ps += xor_lane<16>(ps);
      l[g] = l[g] * alpha + ps;
      m[g] = mn;
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[g][e] *= alpha;
    }
#pragma unroll
    for (int i = 0; i < I; ++i) {
      float vf[8];
      cvt8<BF16>(vw[i], vf);
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = fmaf(sc[i][g], vf[e], acc[g][e]);
    }
  };
  if constexpr (PF) {  // register double buffer: next page's 16 loads in flight during this page's math
    uint4 ka[8], va[8], kb[8], vb[8];
    int p = p0 + w;
    if (p < p1) load_page(btb[p], ka, va);
    for (; p < p1; p += 2 * NW) {
      if (p + NW < p1) load_page(btb[p + NW], kb, vb);
      compute(p, ka, va);
      if (p + NW >= p1) break;
      if (p + 2 * NW < p1) load_page(btb[p + 2 * NW], ka, va);
      compute(p + NW, kb, vb);
    }
  } else if constexpr (COOP) {
    int cur = btb[p0];  // block-table entry fetched one page ahead (no dependent load per page)
    for (int p = p0; p < p1; ++p) {
      const int nxt = btb[min(p + 1, p1 - 1)];
      uint4 kw[8], vw[8];
      load_page(cur, kw, vw);
      compute(p, kw, vw);
      cur = nxt;
    }
  } else {
    int cur = btb[min(p0 + w, p1 - 1)];
    for (int p = p0 + w; p < p1; p += NW) {
      const int nxt = btb[min(p + NW, p1 - 1)];
      uint4 kw[8], vw[8];
      load_page(cur, kw, vw);
      compute(p, kw, vw);
      cur = nxt;
    }
  }
  // halves share m -> plain add
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] += xor_lane<16>(acc[g][e]);
  // merge waves: M = max m_w, factor 2^(m_w - M) (waves without pages: m = -inf -> factor 0)
  float mw[G];
#pragma unroll
  for (int g = 0; g < G; ++g) mw[g] = m[g];
  block_reduce<G, NW, true>(mw, red, stat[0], w, lane, tid);
  float lw[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const float f = exp2f(m[g] - stat[0][g]);
    lw[g] = (lane == 0) ? l[g] * f : 0.f;  // l is wave-uniform: count it once
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[g][e] *= f;
  }
  if (half == 0)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int e = 0; e < 8; ++e) sm[(w * G + g) * D + c * 8 + e] = acc[g][e];
  block_reduce<G, NW, false>(lw, red, stat[1], w, lane, tid);  // also orders the sm writes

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
  __threadfence();
  __syncthreads();
  if (tid == 0) last_flag = (atomicAdd(&counters[bh], 1) == nsplit - 1);
  __syncthreads();
  if (!last_flag) return;
  __threadfence();
  {
    const float* ml = part_ml + bh * max_splits * 2 * G;
    float M[G], S[G];
#pragma unroll
    for (int g = 0; g < G; ++g) { M[g] = -INFINITY; S[g] = 0.f; }
    for (int i = tid; i < nsplit; i += NT)
#pragma unroll
      for (int g = 0; g < G; ++g) M[g] = fmaxf(M[g], ml[i * 2 * G + g]);
    block_reduce<G, NW, true>(M, red, stat[0], w, lane, tid);
#pragma unroll
    for (int g = 0; g < G; ++g) M[g] = stat[0][g];
    for (int i = tid; i < nsplit; i += NT)
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float e = exp2f(ml[i * 2 * G + g] - M[g]);
        sm[i * G + g] = e;
        S[g] += e * ml[i * 2 * G + G + g];
      }
    block_reduce<G, NW, false>(S, red, stat[1], w, lane, tid);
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

#define INST(DT, BF, G, NW) INSTP(DT, BF, G, NW, false, ) INSTP(DT, BF, G, NW, true, _pf) INSTC(DT, BF, G, NW)
#define INSTC(DT, BF, G, NW)                                                                                   \
  extern "C" __global__ void __launch_bounds__(NW * 32) pa2_##DT##_g##G##_w##NW##_coop(                        \
      const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const int* bt, const int* sl, uint16_t* out,  \
      float* po, float* pml, int* cnt, int bt_stride, int Hkv, int split_pages, int max_splits, float sc) {    \
    pa2_body<BF, G, NW, false, true>(q, kc, vc, bt, sl, out, po, pml, cnt, bt_stride, Hkv, split_pages,        \
                                     max_splits, sc);                                                          \
  }
#define INSTP(DT, BF, G, NW, PF, SUF)                                                                          \
  extern "C" __global__ void __launch_bounds__(NW * 32) pa2_##DT##_g##G##_w##NW##SUF(                          \
      const uint16_t* q, const uint16_t* kc, const uint16_t* vc, const int* bt, const int* sl, uint16_t* out,  \
      float* po, float* pml, int* cnt, int bt_stride, int Hkv, int split_pages, int max_splits, float sc) {    \
    pa2_body<BF, G, NW, PF>(q, kc, vc, bt, sl, out, po, pml, cnt, bt_stride, Hkv, split_pages, max_splits, sc);    \
  }
#define INST_NW(DT, BF, G) INSTC(DT, BF, G, 1) INST(DT, BF, G, 2) INST(DT, BF, G, 4) INST(DT, BF, G, 8)
INST_NW(bf16, true, 4)
INST_NW(f16, false, 4)
INST_NW(bf16, true, 8)
INST_NW(f16, false, 8)
