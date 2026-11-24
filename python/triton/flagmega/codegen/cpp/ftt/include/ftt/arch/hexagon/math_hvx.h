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

// ftt::to_float(ftt::to_bfloat16(x)) per lane.
inline HVX_Vector hvx_round_bf16(HVX_Vector x) {
    const HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 16), Q6_V_vsplat_R(1));
    const HVX_Vector rounded = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(x, Q6_V_vsplat_R(0x7fff)), odd);
    return Q6_V_vand_VV(rounded, Q6_V_vsplat_R(static_cast<int>(0xffff0000u)));
}

} // namespace hexagon
} // namespace ftt
