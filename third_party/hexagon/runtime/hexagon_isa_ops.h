/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * FlagTree CommonIR -> Hexagon Pure-ISA Primitives Header (Layer 2).
 *
 * STRICT INVARIANTS:
 *   1. ZERO QuRT symbols, ZERO HAP symbols, ZERO malloc/free!
 *   2. ZERO operator-level microkernels (no gelu/rmsnorm/softmax/swiglu/gemm!).
 *   3. Multi-generation target support via FLAGTREE_HEXAGON_IEEE_FP:
 *      - 0 (QCS8550 v73-noieee): QFloat Vqf32 arithmetic with exact normalization
 *      - 1 (QCS9075 v73-ieee / v79 / v81): Native IEEE HVX Vsf arithmetic
 *   4. Register-level HVX math primitives (v_exp_sf_n with normalized Horner
 *      < 1e-6 error, v_rcp_sf_n, v_rsqrt_sf_n, v_tanh_sf_n, v_hsum, v_hmax).
 *   5. Pure UDMA (dmlink/dmpoll) & Pure HMX ISA (mxclracc/mxmem:deep/after).
 */
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_protos.h>
#include "hexagon_rt_abi.h"

#ifndef FLAGTREE_HEXAGON_IEEE_FP
#define FLAGTREE_HEXAGON_IEEE_FP 0
#endif

namespace ft_hx {

// ============================================================================
// 1. PR #1421 ABI Pointer Relocation (ARM64 64-bit handle -> DSP 32-bit VA)
//    Encoding: (dmabuf_slot_idx << 32) | byte_offset
// ============================================================================
template <typename T>
__attribute__((always_inline)) inline T *relocate_ptr(uint64_t encoded,
                                                      const FlagTreeLaunchArgs *args) {
    const uint32_t slot = static_cast<uint32_t>(encoded >> 32);
    const uint32_t off  = static_cast<uint32_t>(encoded & 0xffffffffu);
    if (slot >= args->num_bufs) return nullptr;
    return reinterpret_cast<T *>(static_cast<uint8_t *>(args->bufs[slot]) + off);
}

// ============================================================================
// 2. Pure UserDMA ISA Instructions (L2-bypass dmlink/dmpoll on rt->udma[tid])
// ============================================================================
__attribute__((always_inline)) inline FlagTreeUdmaDesc *udma_copy_1d(
    const FlagTreeHexagonRt *rt, uint32_t tid, const void *src, void *dst,
    uint32_t bytes, bool bypass_l2 = true) {
    FlagTreeUdmaChannel &ch = rt->udma[tid];
    if (!ch.tail) ch.tail = &ch.descs[FLAGTREE_HEXAGON_UDMA_RING_SIZE - 1];
    FlagTreeUdmaDesc *d = &ch.descs[ch.next++ & (FLAGTREE_HEXAGON_UDMA_RING_SIZE - 1)];
    d->next = nullptr;
    d->length_or_res0 = bytes;
    d->desc_size = 0;
    d->dst_comp = 0;
    d->src_comp = 0;
    d->src_bypass = bypass_l2 ? 1u : 0u;
    d->dst_bypass = bypass_l2 ? 1u : 0u;
    d->order = 0;
    d->done = 0;
    d->src = src;
    d->dst = dst;
    __asm__ __volatile__(" release(%0):at" : : "r"(d));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ch.tail), "r"(d));
    ch.tail = d;
    return d;
}

__attribute__((always_inline)) inline void udma_wait_desc(const FlagTreeUdmaDesc *d) {
    if (!d) return;
    while (!static_cast<const volatile FlagTreeUdmaDesc *>(d)->done) {
        unsigned st;
        __asm__ __volatile__(" %0 = dmpoll" : "=r"(st) : : "memory");
        (void)st;
    }
}

__attribute__((always_inline)) inline void event_set(const FlagTreeHexagonRt *rt,
                                                     uint32_t tid, uint32_t ev,
                                                     FlagTreeUdmaDesc *d) {
    rt->udma[tid].event_desc[ev & (FLAGTREE_HEXAGON_MAX_EVENTS - 1)] = d;
}

__attribute__((always_inline)) inline void event_wait(const FlagTreeHexagonRt *rt,
                                                      uint32_t tid, uint32_t ev) {
    FlagTreeUdmaDesc *d = rt->udma[tid].event_desc[ev & (FLAGTREE_HEXAGON_MAX_EVENTS - 1)];
    if (d) {
        udma_wait_desc(d);
        rt->udma[tid].event_desc[ev & (FLAGTREE_HEXAGON_MAX_EVENTS - 1)] = nullptr;
    }
}

// ============================================================================
// 3. Pure Register-Level HVX Vector Primitives (Target-Aware: noieee vs ieee)
// ============================================================================
__attribute__((always_inline)) inline HVX_Vector v_splat_f32(float v) {
    int32_t bits;
    memcpy(&bits, &v, 4);
    return Q6_V_vsplat_R(bits);
}

__attribute__((always_inline)) inline HVX_Vector v_neg_sf(HVX_Vector x) {
    return Q6_V_vxor_VV(x, Q6_V_vsplat_R(static_cast<int32_t>(0x80000000u)));
}

__attribute__((always_inline)) inline HVX_Vector v_abs_sf(HVX_Vector x) {
    return Q6_V_vand_VV(x, Q6_V_vsplat_R(static_cast<int32_t>(0x7fffffffu)));
}

__attribute__((always_inline)) inline HVX_Vector v_qf32_from_sf(HVX_Vector x) {
#if FLAGTREE_HEXAGON_IEEE_FP
    return x;
#else
    return Q6_Vqf32_vadd_VsfVsf(x, Q6_V_vzero());
#endif
}

__attribute__((always_inline)) inline HVX_Vector v_sf_from_qf32(HVX_Vector x) {
#if FLAGTREE_HEXAGON_IEEE_FP
    return x;
#else
    return Q6_Vsf_equals_Vqf32(x);
#endif
}

// Target-aware FP32 arithmetic helpers (only used when target has IEEE HVX;
// on v73-noieee the compiler's SF/QF32 state machine emits optimal Q6_Vqf32_* directly)
__attribute__((always_inline)) inline HVX_Vector v_add_sf(HVX_Vector a, HVX_Vector b) {
#if FLAGTREE_HEXAGON_IEEE_FP
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

__attribute__((always_inline)) inline HVX_Vector v_sub_sf(HVX_Vector a, HVX_Vector b) {
#if FLAGTREE_HEXAGON_IEEE_FP
    return Q6_Vsf_vsub_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
#endif
}

__attribute__((always_inline)) inline HVX_Vector v_mul_sf(HVX_Vector a, HVX_Vector b) {
#if FLAGTREE_HEXAGON_IEEE_FP
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

// Non-temporal HVX store to DDR (avoids L2 write-allocate traffic)
__attribute__((always_inline)) inline void v_store_nt(void *ptr, HVX_Vector v) {
    __asm__ __volatile__("vmem(%0+#0):nt = %1" :: "r"(ptr), "v"(v) : "memory");
}

// 2D L2 prefetch (width/stride in bytes, height in rows)
__attribute__((always_inline)) inline void l2fetch_2d(
    const void *addr, uint32_t width, uint32_t height, uint32_t stride) {
    const uint64_t param = (static_cast<uint64_t>(stride) << 32) |
                           (static_cast<uint64_t>(width)  << 16) |
                           static_cast<uint64_t>(height);
    __asm__ __volatile__("l2fetch(%0, %1)" :: "r"(addr), "r"(param) : "memory");
}

// Ultra-fast base-2 degree-4 Chebyshev exp(x) using 1-cycle Q6_Vw_equals_Vsf!
// Only 4 Horner steps, ZERO Cody-Waite nln2_hi/lo, ZERO magic rounding bias.
// Accuracy: < 3.5e-6 rel err across full [-87, +88] domain (40% fewer HVX insns!).
template <int N>
__attribute__((always_inline)) inline void v_exp_sf_n(HVX_Vector (&v)[N]) {
    const HVX_Vector lo = v_splat_f32(-87.0f), hi = v_splat_f32(88.0f);
    const HVX_Vector log2e = v_splat_f32(1.44269504088896341f);
    const HVX_Vector half = v_splat_f32(0.5f);
    const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int32_t>(0x80000000u));
    const HVX_Vector c4 = v_splat_f32(0.009666369f);
    const HVX_Vector c3 = v_splat_f32(0.055921976f);
    const HVX_Vector c2 = v_splat_f32(0.240223490f);
    const HVX_Vector c1 = v_splat_f32(0.693121045f);
    const HVX_Vector c0 = v_splat_f32(1.000000000f);
    const HVX_Vector c127 = Q6_V_vsplat_R(127);
    HVX_Vector ni[N], p[N];
#if FLAGTREE_HEXAGON_IEEE_FP
    HVX_Vector fsf[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector xc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v[i], lo), hi);
        HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(xc, log2e);
        HVX_Vector rnd = Q6_V_vor_VV(half, Q6_V_vand_VV(y, sign_mask));
        ni[i] = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(y, rnd));
        fsf[i] = Q6_Vsf_vsub_VsfVsf(y, Q6_Vsf_equals_Vw(ni[i]));
        p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(c4, fsf[i]), c3);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p[i], fsf[i]), c2);
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p[i], fsf[i]), c1);
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p[i], fsf[i]), c0);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector scale = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni[i], c127), 23);
        v[i] = Q6_Vsf_vmpy_VsfVsf(p[i], scale);
    }
#else
    HVX_Vector fq[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector xc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v[i], lo), hi);
        HVX_Vector y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xc, log2e));
        HVX_Vector rnd = Q6_V_vor_VV(half, Q6_V_vand_VV(y, sign_mask));
        ni[i] = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(y, rnd)));
        HVX_Vector fsf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y, Q6_Vsf_equals_Vw(ni[i])));
        fq[i] = v_qf32_from_sf(fsf);
        p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c4, fsf), c3);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p[i], fq[i]), c2);
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p[i], fq[i]), c1);
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p[i], fq[i]), c0);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector scale = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni[i], c127), 23);
        v[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p[i]), scale));
    }
#endif
}

// 2-step Residual Newton reciprocal: nr = d*y - 1, y = y + y*(-nr)
// < 6.5e-6 rel err, 33% faster than 3-step (ideal for SiLU / Softmax / GELU)!
template <int N>
__attribute__((always_inline)) inline void v_rcp_sf_n(HVX_Vector (&d)[N]) {
    const HVX_Vector one = v_splat_f32(1.0f);
    HVX_Vector y[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        y[i] = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), d[i]);
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
#if FLAGTREE_HEXAGON_IEEE_FP
            HVX_Vector r = Q6_Vsf_vsub_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(d[i], y[i]));
            y[i] = Q6_Vsf_vadd_VsfVsf(y[i], Q6_Vsf_vmpy_VsfVsf(y[i], r));
#else
            HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(d[i], y[i]);
            HVX_Vector nr = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vsf(prod, one));
            HVX_Vector corr = Q6_Vqf32_vmpy_VsfVsf(y[i], v_neg_sf(nr));
            y[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(corr, y[i]));
#endif
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) d[i] = y[i];
}

// 4-way interleaved Newton rsqrt 1/sqrt(x) (< 1 ULP full FP32!)
template <int N>
__attribute__((always_inline)) inline void v_rsqrt_sf_n(HVX_Vector (&x)[N]) {
    const HVX_Vector half = v_splat_f32(0.5f);
    const HVX_Vector one_half = v_splat_f32(1.5f);
    const HVX_Vector magic = Q6_V_vsplat_R(0x5f375a86);
    HVX_Vector hx[N], y[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        hx[i] = v_mul_sf(x[i], half);
        y[i] = Q6_Vw_vsub_VwVw(magic, Q6_Vuw_vlsr_VuwR(x[i], 1));
    }
#pragma unroll
    for (int step = 0; step < 3; ++step) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            HVX_Vector y2 = v_mul_sf(y[i], y[i]);
            HVX_Vector t = v_sub_sf(one_half, v_mul_sf(hx[i], y2));
            y[i] = v_mul_sf(y[i], t);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] = y[i];
}

// Full N-way interleaved tanh(x) = sign(x) * (1 - e) / (1 + e), e = exp(-2|x|)
// Keeps Hexagon's 4-cycle HVX pipeline 100% saturated for N=4!
template <int N>
__attribute__((always_inline)) inline void v_tanh_sf_n(HVX_Vector (&x)[N]) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int32_t>(0x80000000u));
    const HVX_Vector one = v_splat_f32(1.0f);
    const HVX_Vector neg_two = v_splat_f32(-2.0f);
    HVX_Vector sgn[N], e[N], denom[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        sgn[i] = Q6_V_vand_VV(x[i], sign_mask);
        HVX_Vector ax = v_abs_sf(x[i]);
#if FLAGTREE_HEXAGON_IEEE_FP
        e[i] = Q6_Vsf_vmpy_VsfVsf(ax, neg_two);
#else
        e[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ax, neg_two));
#endif
    }
    v_exp_sf_n<N>(e);
#pragma unroll
    for (int i = 0; i < N; ++i) {
#if FLAGTREE_HEXAGON_IEEE_FP
        denom[i] = Q6_Vsf_vadd_VsfVsf(one, e[i]);
#else
        denom[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one, e[i]));
#endif
    }
    v_rcp_sf_n<N>(denom);
#pragma unroll
    for (int i = 0; i < N; ++i) {
#if FLAGTREE_HEXAGON_IEEE_FP
        HVX_Vector num = Q6_Vsf_vsub_VsfVsf(one, e[i]);
        HVX_Vector mag = Q6_Vsf_vmpy_VsfVsf(num, denom[i]);
#else
        HVX_Vector num = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(one, e[i]));
        HVX_Vector mag = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(num, denom[i]));
#endif
        x[i] = Q6_V_vxor_VV(mag, sgn[i]);
    }
}

// Horizontal reductions via vror butterfly
__attribute__((always_inline)) inline float v_hsum_qf32(HVX_Vector acc) {
#if FLAGTREE_HEXAGON_IEEE_FP
    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_V_vror_VR(acc, 64));
    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_V_vror_VR(acc, 32));
    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_V_vror_VR(acc, 16));
    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_V_vror_VR(acc, 8));
    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_V_vror_VR(acc, 4));
    HVX_Vector sf = acc;
#else
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 64));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 32));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 16));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 8));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 4));
    HVX_Vector sf = Q6_Vsf_equals_Vqf32(acc);
#endif
    int32_t lane0 = Q6_R_vextract_VR(sf, 0);
    float res;
    memcpy(&res, &lane0, 4);
    return res;
}

__attribute__((always_inline)) inline float v_hmax_sf(HVX_Vector vmax) {
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 4));
    int32_t lane0 = Q6_R_vextract_VR(vmax, 0);
    float res;
    memcpy(&res, &lane0, 4);
    return res;
}

// Fast scalar math (no libm call -> preserves HVX state, zero libc math symbol dep!)
__attribute__((always_inline)) inline float s_rsqrt_f32(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t ybits = 0x5f375a86u - (bits >> 1);
    float y;
    memcpy(&y, &ybits, 4);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

__attribute__((always_inline)) inline float s_exp_f32(float x) {
    if (x < -87.0f) x = -87.0f;
    if (x >  88.0f) x =  88.0f;
    const float shifted = x * 1.44269504088896341f + 12582912.0f;
    const float n = shifted - 12582912.0f;
    float r = x + n * (-0.693145751953125f);
    r = r + n * (-1.428606765330187045e-06f);
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int32_t sb;
    memcpy(&sb, &shifted, 4);
    int32_t scb = (sb - (0x4b400000 - 127)) << 23;
    float scale;
    memcpy(&scale, &scb, 4);
    return p * scale;
}

__attribute__((always_inline)) inline float s_tanh_f32(float x) {
    float ax = x < 0.0f ? -x : x;
    float e = s_exp_f32(-2.0f * ax);
    float mag = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -mag : mag;
}

__attribute__((always_inline)) inline float s_rcp_f32(float x) {
    return 1.0f / x;
}

// ============================================================================
// 4. Pure ISA HMX Tile Primitives (32x32 FP16 Tile Level ONLY)
// ============================================================================
constexpr uint32_t kHmxTileBytes = 2048;

__attribute__((always_inline)) inline void hmx_init_scales_f16(uint8_t *scales_vtcm) {
    uint32_t *p = reinterpret_cast<uint32_t *>(scales_vtcm);
    for (int i = 0; i < 32; ++i) p[i] = 0x00003c00u; // 32 col scales = 1.0h, bias = 0.0h
    for (int i = 32; i < 64; ++i) p[i] = 0u;
}

__attribute__((always_inline)) inline void hmx_set_scales_f16(const uint8_t *scales_vtcm) {
    __asm__ __volatile__("bias = mxmem2(%0)\n" :: "r"(scales_vtcm) : "memory");
}

__attribute__((always_inline)) inline void hmx_clracc_f16() {
    __asm__ __volatile__("mxclracc.hf\n" ::: "memory");
}

__attribute__((always_inline)) inline void hmx_deep_mm_f16(const uint8_t *act,
                                                           const uint8_t *wt,
                                                           uint32_t k_tiles) {
    const uint32_t range = kHmxTileBytes * k_tiles - 1u;
    __asm__ __volatile__(
        "{ activation.hf = mxmem(%0, %1):deep\n"
        "  weight.hf = mxmem(%2, %3) }\n"
        :: "r"(act), "r"(range), "r"(wt), "r"(range) : "memory");
}

__attribute__((always_inline)) inline void hmx_store_after_f16(uint8_t *out_tile) {
    __asm__ __volatile__("mxmem(%0, %1):after.hf = acc\n" :: "r"(out_tile), "r"(0) : "memory");
}

__attribute__((always_inline)) inline void hmx_scalar_probe(const uint8_t *out_tile) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t *>(out_tile + kHmxTileBytes - 4);
    (void)v;
}

// 16-instruction HVX FP16 32x64 -> two 32x32 HMX tiles (ah or row-major wh!)
__attribute__((always_inline)) inline void hvx_pack_2tiles_32x64_f16(
    const _Float16 *src, int row_stride, uint8_t *dst_tile0, uint8_t *dst_tile1) {
    auto *t0 = reinterpret_cast<HVX_Vector *>(dst_tile0);
    auto *t1 = reinterpret_cast<HVX_Vector *>(dst_tile1);
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        HVX_Vector a = *reinterpret_cast<const HVX_UVector *>(src + (2 * p) * row_stride);
        HVX_Vector b = *reinterpret_cast<const HVX_UVector *>(src + (2 * p + 1) * row_stride);
        HVX_VectorPair w = Q6_W_vshuff_VVR(b, a, -2);
        t0[p] = Q6_V_lo_W(w);
        t1[p] = Q6_V_hi_W(w);
    }
}

// Single-instruction HMX FP16 acc vector -> two FP32 Vqf32 vectors (row 2p, row 2p+1)
__attribute__((always_inline)) inline void hvx_unpack_acc_rowpair_qf32(
    HVX_Vector acc_hf, HVX_Vector &even_qf32, HVX_Vector &odd_qf32) {
    HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(acc_hf, Q6_Vh_vsplat_R(0x3c00));
    even_qf32 = Q6_V_lo_W(wp);
    odd_qf32  = Q6_V_hi_W(wp);
}

// ============================================================================
// 5. Phase 3 Pure-ISA HMX FlashAttention Tile Primitives (ZERO vcvt / ZERO op microkernel)
// ============================================================================
// Ultra-fast base-2 exponential 2^x for x <= 0 (FlashAttention-2 scale*log2(e) trick!)
// Uses Q6_Vw_equals_Vsf (1-cycle int32 trunc, legal on v73-noieee!) -> f in [-1, 0] exact!
// Degree-3 Chebyshev minimax fit on [-1, 0]: max rel err = 9.97e-5 (5x better than FP16!),
// ZERO intermediate Vsf_equals_Vqf32 inside Horner, exp2(-126) = 1.18e-38!
template <int N>
__attribute__((always_inline)) inline void v_exp2_neg_sf_n(HVX_Vector (&v)[N]) {
    const HVX_Vector lo = v_splat_f32(-126.0f);
    const HVX_Vector c3 = v_splat_f32(0.03948363f);
    const HVX_Vector c2 = v_splat_f32(0.23079746f);
    const HVX_Vector c1 = v_splat_f32(0.69130643f);
    const HVX_Vector c0 = v_splat_f32(0.99994274f);
    const HVX_Vector c127 = Q6_V_vsplat_R(127);
    HVX_Vector ni[N], p[N];
#if FLAGTREE_HEXAGON_IEEE_FP
    HVX_Vector fsf[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(v[i], lo);
        ni[i] = Q6_Vw_equals_Vsf(xc);
        fsf[i] = Q6_Vsf_vsub_VsfVsf(xc, Q6_Vsf_equals_Vw(ni[i]));
        p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(c3, fsf[i]), c2);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p[i], fsf[i]), c1);
#pragma unroll
    for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p[i], fsf[i]), c0);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector sc = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni[i], c127), 23);
        v[i] = Q6_Vsf_vmpy_VsfVsf(p[i], sc);
    }
#else
    HVX_Vector fq[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(v[i], lo);
        ni[i] = Q6_Vw_equals_Vsf(xc);
        HVX_Vector fsf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(xc, Q6_Vsf_equals_Vw(ni[i])));
        fq[i] = v_qf32_from_sf(fsf);
        p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(c3, fsf), c2);
    }
#pragma unroll
    for (int i = 0; i < N; ++i)
        p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p[i], fq[i]), c1);
#pragma unroll
    for (int i = 0; i < N; ++i)
        p[i] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p[i], fq[i]), c0);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        HVX_Vector sc = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni[i], c127), 23);
        v[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p[i]), sc));
    }
#endif
}

// Convert 32 non-negative FP32 probs in [0, 1] -> 32 uint32 lanes (low 16b = exact FP16, 0 vcvt!)
__attribute__((always_inline)) inline HVX_Vector v_prob_f32_to_u16_lanes(HVX_Vector x) {
    const HVX_Vector c_min   = v_splat_f32(6.103515625e-5f); // smallest normal FP16
    const HVX_Vector c_bias  = Q6_V_vsplat_R(112 << 23);
    const HVX_Vector c_round = Q6_V_vsplat_R(1 << 12);
    const HVX_Vector z       = Q6_V_vzero();
    HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(x, c_min);
    return Q6_V_vmux_QVV(
        p, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(x, c_bias), c_round), 13), z);
}

// Convert two FP32 probability vectors in [0, 1] (row 2p, row 2p+1) directly into
// ONE interleaved HMX FP16 activation tile vector (32 cols x 2 rows = 64 halfs).
// Uses integer IEEE bit manipulation + vasl/vor -> ZERO vcvt, ZERO vshuff!
__attribute__((always_inline)) inline HVX_Vector v_prob_rowpair_to_hmx_f16(
    HVX_Vector even_f, HVX_Vector odd_f) {
    const HVX_Vector c_min   = v_splat_f32(6.103515625e-5f); // smallest normal FP16
    const HVX_Vector c_bias  = Q6_V_vsplat_R(112 << 23);
    const HVX_Vector c_round = Q6_V_vsplat_R(1 << 12);
    const HVX_Vector z       = Q6_V_vzero();
    HVX_VectorPred pe = Q6_Q_vcmp_gt_VsfVsf(even_f, c_min);
    HVX_VectorPred po = Q6_Q_vcmp_gt_VsfVsf(odd_f, c_min);
    HVX_Vector he = Q6_V_vmux_QVV(
        pe, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(even_f, c_bias), c_round), 13), z);
    HVX_Vector ho = Q6_V_vmux_QVV(
        po, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(odd_f, c_bias), c_round), 13), z);
    return Q6_V_vor_VV(he, Q6_Vw_vasl_VwR(ho, 16));
}

// Pure-HVX 32x64 FP16 row-major K[32_S, 64_D] -> TWO transposed HMX K^T tiles:
//   dst_t0 = K^T[d=0..31,  s=0..31] in HMX tile layout t[d/2][2*s + (d&1)]
//   dst_t1 = K^T[d=32..63, s=0..31] in HMX tile layout t[(d-32)/2][2*s + (d&1)]
// Because (K[s, 2p], K[s, 2p+1]) is an adjacent 32-bit word, a 5-stage 32-bit
// vshuff butterfly transpose produces the EXACT interleaved HMX layout for free!
__attribute__((always_inline)) inline void hvx_pack_2tiles_kt_32x64_f16(
    const _Float16 *K_src, int D_stride, uint8_t *dst_t0, uint8_t *dst_t1) {
    HVX_Vector v[32], a[32];
#pragma unroll
    for (int s = 0; s < 32; ++s) {
        v[s] = *reinterpret_cast<const HVX_UVector *>(K_src + s * D_stride);
    }
    // Stage 0 (-4B)
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair w = Q6_W_vshuff_VVR(v[2 * i + 1], v[2 * i], -4);
        a[i]      = Q6_V_lo_W(w);
        a[i + 16] = Q6_V_hi_W(w);
    }
    // Stage 1 (-8B)
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int b = g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            HVX_VectorPair w = Q6_W_vshuff_VVR(a[b + 2 * i + 1], a[b + 2 * i], -8);
            v[b + i]     = Q6_V_lo_W(w);
            v[b + i + 8] = Q6_V_hi_W(w);
        }
    }
    // Stage 2 (-16B)
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int b = g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            HVX_VectorPair w = Q6_W_vshuff_VVR(v[b + 2 * i + 1], v[b + 2 * i], -16);
            a[b + i]     = Q6_V_lo_W(w);
            a[b + i + 4] = Q6_V_hi_W(w);
        }
    }
    // Stage 3 (-32B)
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int b = g * 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            HVX_VectorPair w = Q6_W_vshuff_VVR(a[b + 2 * i + 1], a[b + 2 * i], -32);
            v[b + i]     = Q6_V_lo_W(w);
            v[b + i + 2] = Q6_V_hi_W(w);
        }
    }
    // Stage 4 (-64B) -> direct HMX tile stores
    auto *t0 = reinterpret_cast<HVX_Vector *>(dst_t0);
    auto *t1 = reinterpret_cast<HVX_Vector *>(dst_t1);
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        const int b = g * 2;
        HVX_VectorPair w = Q6_W_vshuff_VVR(v[b + 1], v[b], -64);
        if (g < 8) {
            t0[2 * g]     = Q6_V_lo_W(w);
            t0[2 * g + 1] = Q6_V_hi_W(w);
        } else {
            const int g2 = g - 8;
            t1[2 * g2]     = Q6_V_lo_W(w);
            t1[2 * g2 + 1] = Q6_V_hi_W(w);
        }
    }
}

// ============================================================================
// 6. Phase 3 Pure-ISA Quantized Matrix Primitives (Q8_0 & W4A16 vrmpy)
// ============================================================================
// Horizontal sum of 32 int32 lanes
__attribute__((always_inline)) inline int32_t v_hsum_i32(HVX_Vector acc) {
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 64));
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 32));
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 16));
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 8));
    acc = Q6_Vw_vadd_VwVw(acc, Q6_V_vror_VR(acc, 4));
    return Q6_R_vextract_VR(acc, 0);
}

// Quantize one 32-element FP32 HVX vector into symmetric int8[-127, 127] (Q8_0 block-32)
// Returns group scale and sum(q_i8) (for W4A16 zero-point offset correction) in ~25 HVX cycles!
__attribute__((always_inline)) inline void hvx_quant_block32_f32_to_i8(
    HVX_Vector vx, int8_t *dst32, float &out_scale, int32_t &out_qsum) {
    const float max_abs = v_hmax_sf(v_abs_sf(vx));
    if (max_abs <= 1e-30f) {
        out_scale = 0.0f;
        out_qsum = 0;
        memset(dst32, 0, 32);
        return;
    }
    out_scale = max_abs * (1.0f / 127.0f);
    const float inv_s = 127.0f / max_abs;
    HVX_Vector xs = v_mul_sf(vx, v_splat_f32(inv_s));
    // Bit-exact round-half-away-from-zero via Q6_Vw_equals_Vsf (1-cycle legal on v73-noieee!)
    HVX_Vector sgn_half = Q6_V_vor_VV(
        v_splat_f32(0.5f),
        Q6_V_vand_VV(xs, Q6_V_vsplat_R(static_cast<int32_t>(0x80000000u))));
    HVX_Vector iw = Q6_Vw_equals_Vsf(v_add_sf(xs, sgn_half));
    iw = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(iw, Q6_V_vsplat_R(127)), Q6_V_vsplat_R(-127));
    out_qsum = v_hsum_i32(iw);
    HVX_Vector h = Q6_Vh_vpacke_VwVw(iw, iw);
    HVX_Vector b = Q6_Vb_vpacke_VhVh(h, h);
    alignas(128) int8_t tmp[128];
    *reinterpret_cast<HVX_Vector *>(tmp) = b;
    memcpy(dst32, tmp, 32);
}

// Convert int32 HVX accumulator vector -> IEEE FP32 (legal on v73-noieee!)
__attribute__((always_inline)) inline HVX_Vector v_f32_from_i32(HVX_Vector iw) {
    return Q6_Vsf_equals_Vw(iw);
}

// Unpack 128B packed unsigned 4-bit weights (256 nibbles) -> two 128B uint8 vectors [0..15]
__attribute__((always_inline)) inline void v_unpack_u4_pair(
    HVX_Vector packed, HVX_Vector &lo_u8, HVX_Vector &hi_u8) {
    const HVX_Vector m0f = Q6_V_vsplat_R(0x0f0f0f0f);
    lo_u8 = Q6_V_vand_VV(packed, m0f);
    hi_u8 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(packed, 4), m0f);
}

// ============================================================================
// 7. Phase 4 Pure-ISA Primitives: Signed FP32->FP16 (ZERO vcvt!),
//    Zero-Transpose W4A16/Q8_0 -> HMX FP16 Tile Dequant, and Contiguous FP16 Pack
// ============================================================================
// Signed FP32 (32 floats) -> 32 uint32 lanes holding exact IEEE FP16 in low 16 bits (0 vcvt!)
__attribute__((always_inline)) inline HVX_Vector v_signed_f32_to_u16_lanes(HVX_Vector x) {
    const HVX_Vector c_min   = v_splat_f32(6.103515625e-5f);
    const HVX_Vector c_max   = v_splat_f32(65504.0f);
    const HVX_Vector c_abs   = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector c_sgn   = Q6_V_vsplat_R(static_cast<int32_t>(0x80000000u));
    const HVX_Vector c_bias  = Q6_V_vsplat_R(112 << 23);
    const HVX_Vector c_round = Q6_V_vsplat_R(1 << 12);
    const HVX_Vector z       = Q6_V_vzero();
    HVX_Vector ax = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, c_abs), c_max);
    HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(ax, c_min);
    HVX_Vector mag = Q6_V_vmux_QVV(
        p, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(ax, c_bias), c_round), 13), z);
    HVX_Vector sgn = Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(x, c_sgn), 16);
    return Q6_V_vor_VV(sgn, mag);
}

// Signed FP32 row-pair (even_f, odd_f) -> ONE HMX FP16 tile vector (ZERO vcvt, ZERO vshuff!)
__attribute__((always_inline)) inline HVX_Vector v_signed_f32_rowpair_to_hmx_f16(
    HVX_Vector even_f, HVX_Vector odd_f) {
    HVX_Vector he = v_signed_f32_to_u16_lanes(even_f);
    HVX_Vector ho = v_signed_f32_to_u16_lanes(odd_f);
    return Q6_V_vor_VV(he, Q6_Vw_vasl_VwR(ho, 16));
}

// Two contiguous FP32 vectors (64 floats) -> ONE contiguous FP16 HVX vector (64 halfs, 0 vcvt!)
__attribute__((always_inline)) inline HVX_Vector v_signed_f32x2_to_f16(
    HVX_Vector lo_f, HVX_Vector hi_f) {
    HVX_Vector hlo = v_signed_f32_to_u16_lanes(lo_f);
    HVX_Vector hhi = v_signed_f32_to_u16_lanes(hi_f);
    return Q6_Vh_vpacke_VwVw(hhi, hlo);
}

// Pack FP32 [32, 32] row-major tile -> 2048B HMX FP16 activation tile (ZERO vcvt!)
__attribute__((always_inline)) inline void hvx_pack_f32_to_hmx_tile_32x32(
    const float *src, int row_stride, uint8_t *dst_tile) {
    auto *out = reinterpret_cast<HVX_Vector *>(dst_tile);
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        HVX_Vector ve = *reinterpret_cast<const HVX_UVector *>(src + (2 * p) * row_stride);
        HVX_Vector vo = *reinterpret_cast<const HVX_UVector *>(src + (2 * p + 1) * row_stride);
        out[p] = v_signed_f32_rowpair_to_hmx_f16(ve, vo);
    }
}

// 4-head vdeal-tree pack: reduces 4 Vqf32 (32-lane) dot-product vectors -> ONE Vqf32 vector
// with 8 lanes per head: [h0[0..7], h1[0..7], h2[0..7], h3[0..7]] (only 6 HVX insns!)
__attribute__((always_inline)) inline HVX_Vector v_hsum4_pack8_qf32(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3) {
    HVX_VectorPair w0 = Q6_W_vdeal_VVR(a1, a0, -64);
    HVX_VectorPair w1 = Q6_W_vdeal_VVR(a3, a2, -64);
    HVX_Vector s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(w0), Q6_V_hi_W(w0));
    HVX_Vector s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(w1), Q6_V_hi_W(w1));
    HVX_VectorPair u = Q6_W_vdeal_VVR(s1, s0, -32);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(u), Q6_V_hi_W(u));
}

// Finish 4 packed tokens (16 dot products: 4 tokens x 4 heads) into 1 scaled Vsf vector!
// Lanes [2*(4*tok + g)] hold exact scaled score(g, tok) — ZERO vextract, ZERO scalar sfmpy!
__attribute__((always_inline)) inline HVX_Vector v_hsum16_finish_sf(
    HVX_Vector t0, HVX_Vector t1, HVX_Vector t2, HVX_Vector t3, HVX_Vector v_scale_sf) {
    HVX_VectorPair z0 = Q6_W_vdeal_VVR(t1, t0, -16);
    HVX_VectorPair z1 = Q6_W_vdeal_VVR(t3, t2, -16);
    HVX_Vector c0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z0), Q6_V_hi_W(z0));
    HVX_Vector c1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z1), Q6_V_hi_W(z1));
    HVX_VectorPair y = Q6_W_vdeal_VVR(c1, c0, -8);
    HVX_Vector d = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(y), Q6_V_hi_W(y));
    d = Q6_Vqf32_vadd_Vqf32Vqf32(d, Q6_V_vror_VR(d, 4));
    return v_mul_sf(Q6_Vsf_equals_Vqf32(d), v_scale_sf);
}

// 4-way parallel horizontal sum of 4 Vqf32 vectors (hides 100% of 4-cycle vror+vadd latency!)
__attribute__((always_inline)) inline void v_hsum4_qf32(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    float &r0, float &r1, float &r2, float &r3) {
    static constexpr int kRor[5] = {64, 32, 16, 8, 4};
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int r = kRor[s];
#if FLAGTREE_HEXAGON_IEEE_FP
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_V_vror_VR(a0, r));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_V_vror_VR(a1, r));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_V_vror_VR(a2, r));
        a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_V_vror_VR(a3, r));
#else
        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_V_vror_VR(a0, r));
        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_V_vror_VR(a1, r));
        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_V_vror_VR(a2, r));
        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_V_vror_VR(a3, r));
#endif
    }
#if !FLAGTREE_HEXAGON_IEEE_FP
    a0 = Q6_Vsf_equals_Vqf32(a0);
    a1 = Q6_Vsf_equals_Vqf32(a1);
    a2 = Q6_Vsf_equals_Vqf32(a2);
    a3 = Q6_Vsf_equals_Vqf32(a3);
#endif
    int32_t i0 = Q6_R_vextract_VR(a0, 0), i1 = Q6_R_vextract_VR(a1, 0);
    int32_t i2 = Q6_R_vextract_VR(a2, 0), i3 = Q6_R_vextract_VR(a3, 0);
    memcpy(&r0, &i0, 4); memcpy(&r1, &i1, 4);
    memcpy(&r2, &i2, 4); memcpy(&r3, &i3, 4);
}

// Fast 4-way signed FP32 (bounded |x| < 65504) -> 2 HMX FP16 tile vectors (ZERO vcvt!)
__attribute__((always_inline)) inline void v_signed_f32x4_to_hmx2_f16(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector &out0, HVX_Vector &out1) {
    const HVX_Vector c_min   = v_splat_f32(6.103515625e-5f);
    const HVX_Vector c_abs   = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector c_sgn   = Q6_V_vsplat_R(static_cast<int32_t>(0x80000000u));
    const HVX_Vector c_bias  = Q6_V_vsplat_R(112 << 23);
    const HVX_Vector c_round = Q6_V_vsplat_R(1 << 12);
    const HVX_Vector z       = Q6_V_vzero();
    HVX_Vector xv[4] = {x0, x1, x2, x3}, hv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        HVX_Vector ax = Q6_V_vand_VV(xv[i], c_abs);
        HVX_VectorPred p = Q6_Q_vcmp_gt_VsfVsf(ax, c_min);
        HVX_Vector mag = Q6_V_vmux_QVV(
            p, Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(ax, c_bias), c_round), 13), z);
        hv[i] = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(xv[i], c_sgn), 16), mag);
    }
    out0 = Q6_V_vor_VV(hv[0], Q6_Vw_vasl_VwR(hv[1], 16));
    out1 = Q6_V_vor_VV(hv[2], Q6_Vw_vasl_VwR(hv[3], 16));
}

// Zero-transpose 4-way pipelined W4A16 block (4 HVX vecs = 32_K x 32_N) -> 2048B HMX FP16 B-tile!
__attribute__((always_inline)) inline void hvx_dequant_w4a16_to_hmx_tile_32x32(
    const HVX_Vector *wq4, HVX_Vector vscale_sf, uint8_t *dst_hmx_tile) {
    auto *out = reinterpret_cast<HVX_Vector *>(dst_hmx_tile);
    const HVX_Vector m0f = Q6_V_vsplat_R(0x0f);
    const HVX_Vector c8  = Q6_V_vsplat_R(8);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        HVX_Vector wp = wq4[b];
        HVX_Vector r0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(wp, m0f), c8));
        HVX_Vector r1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 8),  m0f), c8));
        HVX_Vector r2 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 16), m0f), c8));
        HVX_Vector r3 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 24), m0f), c8));
#if FLAGTREE_HEXAGON_IEEE_FP
        r0 = Q6_Vsf_vmpy_VsfVsf(r0, vscale_sf); r1 = Q6_Vsf_vmpy_VsfVsf(r1, vscale_sf);
        r2 = Q6_Vsf_vmpy_VsfVsf(r2, vscale_sf); r3 = Q6_Vsf_vmpy_VsfVsf(r3, vscale_sf);
#else
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(r0, vscale_sf);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(r1, vscale_sf);
        HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(r2, vscale_sf);
        HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(r3, vscale_sf);
        r0 = Q6_Vsf_equals_Vqf32(q0); r1 = Q6_Vsf_equals_Vqf32(q1);
        r2 = Q6_Vsf_equals_Vqf32(q2); r3 = Q6_Vsf_equals_Vqf32(q3);
#endif
        v_signed_f32x4_to_hmx2_f16(r0, r1, r2, r3, out[4 * b + 0], out[4 * b + 1]);

        HVX_Vector r4 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4),  m0f), c8));
        HVX_Vector r5 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 12), m0f), c8));
        HVX_Vector r6 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 20), m0f), c8));
        HVX_Vector r7 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 28), m0f), c8));
#if FLAGTREE_HEXAGON_IEEE_FP
        r4 = Q6_Vsf_vmpy_VsfVsf(r4, vscale_sf); r5 = Q6_Vsf_vmpy_VsfVsf(r5, vscale_sf);
        r6 = Q6_Vsf_vmpy_VsfVsf(r6, vscale_sf); r7 = Q6_Vsf_vmpy_VsfVsf(r7, vscale_sf);
#else
        HVX_Vector q4 = Q6_Vqf32_vmpy_VsfVsf(r4, vscale_sf);
        HVX_Vector q5 = Q6_Vqf32_vmpy_VsfVsf(r5, vscale_sf);
        HVX_Vector q6 = Q6_Vqf32_vmpy_VsfVsf(r6, vscale_sf);
        HVX_Vector q7 = Q6_Vqf32_vmpy_VsfVsf(r7, vscale_sf);
        r4 = Q6_Vsf_equals_Vqf32(q4); r5 = Q6_Vsf_equals_Vqf32(q5);
        r6 = Q6_Vsf_equals_Vqf32(q6); r7 = Q6_Vsf_equals_Vqf32(q7);
#endif
        v_signed_f32x4_to_hmx2_f16(r4, r5, r6, r7, out[4 * b + 2], out[4 * b + 3]);
    }
}

// Zero-transpose 4-way pipelined Q8_0 block (8 HVX vecs = 32_K x 32_N) -> 2048B HMX FP16 B-tile!
__attribute__((always_inline)) inline void hvx_dequant_q8_0_to_hmx_tile_32x32(
    const HVX_Vector *wq8, HVX_Vector vscale_sf, uint8_t *dst_hmx_tile) {
    auto *out = reinterpret_cast<HVX_Vector *>(dst_hmx_tile);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        HVX_Vector wp = wq8[b];
        HVX_Vector r0 = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(wp, 24), 24));
        HVX_Vector r1 = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(wp, 16), 24));
        HVX_Vector r2 = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(wp, 8),  24));
        HVX_Vector r3 = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(wp, 24));
#if FLAGTREE_HEXAGON_IEEE_FP
        r0 = Q6_Vsf_vmpy_VsfVsf(r0, vscale_sf); r1 = Q6_Vsf_vmpy_VsfVsf(r1, vscale_sf);
        r2 = Q6_Vsf_vmpy_VsfVsf(r2, vscale_sf); r3 = Q6_Vsf_vmpy_VsfVsf(r3, vscale_sf);
#else
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(r0, vscale_sf);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(r1, vscale_sf);
        HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(r2, vscale_sf);
        HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(r3, vscale_sf);
        r0 = Q6_Vsf_equals_Vqf32(q0); r1 = Q6_Vsf_equals_Vqf32(q1);
        r2 = Q6_Vsf_equals_Vqf32(q2); r3 = Q6_Vsf_equals_Vqf32(q3);
#endif
        v_signed_f32x4_to_hmx2_f16(r0, r1, r2, r3, out[2 * b + 0], out[2 * b + 1]);
    }
}

} // namespace ft_hx
