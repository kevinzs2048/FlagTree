/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// norm_apply over one dense FP32 row on HVX: out = (x - mean) * inverse_std *
// scale + bias, with the row statistics computed once by the caller (the
// generic loop recomputes them per element). IEEE FP32 lanes; the scalar
// form may fuse the final multiply-add, so results can differ by one ulp.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace ftt {
namespace hexagon {

inline HVX_Vector hvx_splat_f32(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return Q6_V_vsplat_R(bits);
}

template <int64_t N, class Src, class Scale, class Bias, class Res>
inline bool norm_apply_row(const Src *source, const Scale *scale, const Bias *bias, Res *result, float mean,
                           float inverse_std) {
    using s = std::remove_cv_t<Src>;
    using w = std::remove_cv_t<Scale>;
    using b = std::remove_cv_t<Bias>;
    using r = std::remove_cv_t<Res>;
    if constexpr (!(std::is_same_v<s, float> && std::is_same_v<w, float> && std::is_same_v<b, float>
                    && std::is_same_v<r, float> && N % 32 == 0)) {
        return false;
    } else {
        const HVX_Vector m = hvx_splat_f32(mean), inv = hvx_splat_f32(inverse_std);
        // Four vectors per step: loads, arithmetic, then stores (result may
        // alias source; per lane the same operations).
        constexpr int64_t G = N % 128 == 0 ? 4 : 1;
        for (int64_t i = 0; i < N; i += 32 * G) {
            HVX_Vector x[G], w[G], b[G];
            for (int64_t j = 0; j < G; ++j) {
                x[j] = *reinterpret_cast<const HVX_UVector *>(source + i + 32 * j);
                w[j] = *reinterpret_cast<const HVX_UVector *>(scale + i + 32 * j);
                b[j] = *reinterpret_cast<const HVX_UVector *>(bias + i + 32 * j);
            }
            for (int64_t j = 0; j < G; ++j)
                x[j] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[j], m), inv), w[j]), b[j]);
            for (int64_t j = 0; j < G; ++j) *reinterpret_cast<HVX_UVector *>(result + i + 32 * j) = x[j];
        }
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
