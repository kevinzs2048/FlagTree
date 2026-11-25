/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// IEEE FP32 vector math on HVX (-mhvx-ieee-fp), 32 lanes per vector.
//   exp: x = n ln2 + r (Cody-Waite, |r| <= ln2 / 2), e^r by its degree-7
//        Taylor polynomial (relative truncation < 6e-9), 2^n in the exponent
//        field; x clamped to [-87, 88].
//   reciprocal: bit-pattern estimate refined by three Newton steps, for
//        d in [1, 2^126].
//   silu(x) = x / (1 + exp(-x)) as x * reciprocal(1 + exp(-x)).
//   bf16 rounding: round-to-nearest-even on the low half, the integer rule of
//        ftt::to_bfloat16 (bit-identical to it).
// exp and silu agree with the scalar libm forms to a few ulp, not bitwise.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <string.h>

namespace ftt {
namespace hexagon {

// Row square sums an add kernel published for the norm_stats call right
// after it (the C++ renderer pairs the two calls): source is the add's
// result, rows x columns its dense shape.
struct row_stats_board {
    const float *source;
    long long rows, columns;
};
inline row_stats_board g_row_stats_board;
alignas(128) inline float g_row_stats[4096];

inline HVX_Vector hvx_f32(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return Q6_V_vsplat_R(bits);
}

inline HVX_Vector hvx_exp(HVX_Vector x) {
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, hvx_f32(-87.0f)), hvx_f32(88.0f));
    const HVX_Vector magic = hvx_f32(12582912.0f);  // 1.5 * 2^23
    const HVX_Vector shifted = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, hvx_f32(1.44269504088896341f)), magic);
    const HVX_Vector n = Q6_Vsf_vsub_VsfVsf(shifted, magic);                   // round(x / ln2), exact
    const HVX_Vector n_int = Q6_Vw_vsub_VwVw(shifted, Q6_V_vsplat_R(0x4b400000));
    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(n, hvx_f32(0.693145751953125f)));
    r = Q6_Vsf_vsub_VsfVsf(r, Q6_Vsf_vmpy_VsfVsf(n, hvx_f32(1.428606765330187045e-06f)));
    HVX_Vector p = hvx_f32(1.0f / 5040.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 720.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 120.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 24.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 6.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(0.5f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(1.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, r), hvx_f32(1.0f));
    const HVX_Vector scale = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n_int, Q6_V_vsplat_R(127)), 23);  // 2^n
    return Q6_Vsf_vmpy_VsfVsf(p, scale);
}

inline HVX_Vector hvx_reciprocal(HVX_Vector d) {
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), d);
    const HVX_Vector two = hvx_f32(2.0f);
    for (int step = 0; step < 3; ++step)
        y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d, y)));
    return y;
}

inline HVX_Vector hvx_silu(HVX_Vector x) {
    const HVX_Vector negated = Q6_V_vxor_VV(x, Q6_V_vsplat_R(static_cast<int>(0x80000000u)));
    return Q6_Vsf_vmpy_VsfVsf(x, hvx_reciprocal(Q6_Vsf_vadd_VsfVsf(hvx_f32(1.0f), hvx_exp(negated))));
}

// The forms above, N vectors at a time: per lane the same operations in the
// same order (bitwise the same results); the N chains are independent, so
// the compiler interleaves them instead of waiting on each operation's
// latency.
template <int N>
inline void hvx_exp_n(HVX_Vector (&v)[N]) {
    const HVX_Vector magic = hvx_f32(12582912.0f);  // 1.5 * 2^23
    HVX_Vector shifted[N], n[N], r[N], p[N];
    for (int i = 0; i < N; ++i) {
        v[i] = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v[i], hvx_f32(-87.0f)), hvx_f32(88.0f));
        shifted[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v[i], hvx_f32(1.44269504088896341f)), magic);
    }
    for (int i = 0; i < N; ++i) {
        n[i] = Q6_Vsf_vsub_VsfVsf(shifted[i], magic);
        r[i] = Q6_Vsf_vsub_VsfVsf(v[i], Q6_Vsf_vmpy_VsfVsf(n[i], hvx_f32(0.693145751953125f)));
        r[i] = Q6_Vsf_vsub_VsfVsf(r[i], Q6_Vsf_vmpy_VsfVsf(n[i], hvx_f32(1.428606765330187045e-06f)));
        p[i] = hvx_f32(1.0f / 5040.0f);
    }
    static constexpr float c[7] = {1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f};
    for (int k = 0; k < 7; ++k)
        for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p[i], r[i]), hvx_f32(c[k]));
    for (int i = 0; i < N; ++i) {
        const HVX_Vector n_int = Q6_Vw_vsub_VwVw(shifted[i], Q6_V_vsplat_R(0x4b400000));
        v[i] = Q6_Vsf_vmpy_VsfVsf(p[i], Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n_int, Q6_V_vsplat_R(127)), 23));
    }
}

template <int N>
inline void hvx_reciprocal_n(HVX_Vector (&d)[N]) {
    HVX_Vector y[N];
    for (int i = 0; i < N; ++i) y[i] = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), d[i]);
    for (int step = 0; step < 3; ++step)
        for (int i = 0; i < N; ++i) y[i] = Q6_Vsf_vmpy_VsfVsf(y[i], Q6_Vsf_vsub_VsfVsf(hvx_f32(2.0f), Q6_Vsf_vmpy_VsfVsf(d[i], y[i])));
    for (int i = 0; i < N; ++i) d[i] = y[i];
}

// v[i] = factor[i] * 1 / (1 + exp(-x[i])) (hvx_silu with factor = x).
template <int N>
inline void hvx_sigmoid_gate_n(HVX_Vector (&v)[N], const HVX_Vector (&factor)[N], const HVX_Vector (&x)[N]) {
    HVX_Vector e[N];
    for (int i = 0; i < N; ++i) e[i] = Q6_V_vxor_VV(x[i], Q6_V_vsplat_R(static_cast<int>(0x80000000u)));
    hvx_exp_n(e);
    for (int i = 0; i < N; ++i) e[i] = Q6_Vsf_vadd_VsfVsf(hvx_f32(1.0f), e[i]);
    hvx_reciprocal_n(e);
    for (int i = 0; i < N; ++i) v[i] = Q6_Vsf_vmpy_VsfVsf(factor[i], e[i]);
}

template <int N>
inline void hvx_silu_n(HVX_Vector (&v)[N]) {
    const HVX_Vector (&x)[N] = v;
    HVX_Vector copy[N];
    for (int i = 0; i < N; ++i) copy[i] = x[i];
    hvx_sigmoid_gate_n(v, copy, copy);
}

// dst[i] = (_Float16)src[i] for i < count (a multiple of 64), round to
// nearest even as the scalar conversion; any alignment.
inline void hvx_store_f16(const float *src, _Float16 *dst, long count) {
    for (long i = 0; i < count; i += 64) {
        const HVX_Vector low = *reinterpret_cast<const HVX_UVector *>(src + i);
        const HVX_Vector high = *reinterpret_cast<const HVX_UVector *>(src + i + 32);
        const HVX_VectorPair split = Q6_W_vdeal_VVR(high, low, -4);  // even elements, odd elements
        *reinterpret_cast<HVX_UVector *>(dst + i) = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
    }
}

// log(y) for finite y >= 1: y = 2^e m with m in [sqrt(1/2), sqrt(2)),
// log m = 2 atanh(s), s = (m - 1) / (m + 1) (|s| <= 0.1716; reciprocal as
// hvx_reciprocal), atanh by its odd series to s^11 (next term < 1e-11
// relative). A few ulp from libm.
inline HVX_Vector hvx_log_ge1(HVX_Vector y) {
    const HVX_Vector one = hvx_f32(1.0f), two = hvx_f32(2.0f);
    HVX_Vector e = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(y, 23), Q6_V_vsplat_R(127));
    HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_VV(y, Q6_V_vsplat_R(0x007FFFFF)), Q6_V_vsplat_R(0x3F800000));  // [1, 2)
    const HVX_VectorPred big = Q6_Q_vcmp_gt_VsfVsf(m, hvx_f32(1.41421356f));
    m = Q6_V_vmux_QVV(big, Q6_Vsf_vmpy_VsfVsf(m, hvx_f32(0.5f)), m);
    e = Q6_V_vmux_QVV(big, Q6_Vw_vadd_VwVw(e, Q6_V_vsplat_R(1)), e);
    const HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(m, one), hvx_reciprocal(Q6_Vsf_vadd_VsfVsf(m, one)));
    const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(s, s);
    HVX_Vector p = hvx_f32(1.0f / 11.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 9.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 7.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 5.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 3.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), one);
    const HVX_Vector ln_m = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(two, s), p);
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(e), hvx_f32(0.693147180559945f)), ln_m);
}

// *dst = v: a non-temporal whole-line store when dst is 128-byte aligned
// (output rows written once, read by a later call), a plain store otherwise.
inline void hvx_store_nt(float *dst, HVX_Vector v) {
    if (!(reinterpret_cast<uintptr_t>(dst) & 127))
        Q6_vmem_QRIV_nt(Q6_Q_vcmp_eq_VbVb(v, v), dst, v);
    else
        *reinterpret_cast<HVX_UVector *>(dst) = v;
}

// ftt::to_float(ftt::to_bfloat16(x)) per lane.
inline HVX_Vector hvx_round_bf16(HVX_Vector x) {
    const HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 16), Q6_V_vsplat_R(1));
    const HVX_Vector rounded = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(x, Q6_V_vsplat_R(0x7fff)), odd);
    return Q6_V_vand_VV(rounded, Q6_V_vsplat_R(static_cast<int>(0xffff0000u)));
}

} // namespace hexagon
} // namespace ftt
