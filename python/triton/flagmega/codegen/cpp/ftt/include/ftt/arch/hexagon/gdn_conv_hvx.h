/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// GDN causal convolution, one decode token, on HVX: per channel c
//   acc = x[c] * w[c][H] (current first) + sum_h round(state[c][h] * w[c][h])
// (with the template's rounding flags), out = silu(acc), and the state
// shifted by one with x[c] appended. The state layout is the template's
// [c / 8][h][c % 8]; 32 channels (four groups of 8) are gathered per vector.
// Products, bf16 roundings and sums follow the scalar order (bit-identical);
// silu uses the HVX exp (a few ulp from libm).
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/pool.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace ftt {
namespace hexagon {

template <int History, bool CurrentFirst, bool RoundProducts, bool RoundBeforeActivation, class X, class S, class W,
          class R>
inline bool gdn_conv_decode(const X *x_any, S *state_any, const W *weight_any, R *result_any, int64_t channels,
                            int64_t channel_stride, int64_t tap_stride) {
    using x_t = std::remove_cv_t<X>;
    using s_t = std::remove_cv_t<S>;
    using w_t = std::remove_cv_t<W>;
    using r_t = std::remove_cv_t<R>;
    if constexpr (!(std::is_same_v<x_t, float> && std::is_same_v<s_t, float> && std::is_same_v<w_t, float>
                    && std::is_same_v<r_t, float> && History > 0)) {
        return false;
    } else {
        if (channels % 32) return false;
        struct job_t {
            const float *x;
            float *state;
            const float *weight;
            float *result;
            int64_t channel_stride, tap_stride;
        } job{x_any, state_any, weight_any, result_any, channel_stride, tap_stride};
        parallel_for(channels / 32, [&job](int64_t begin, int64_t end) {
            float history[History][32] __attribute__((aligned(128)));
            float taps[History + 1][32] __attribute__((aligned(128)));
            for (int64_t chunk = begin; chunk < end; ++chunk) {
                const int64_t c0 = chunk * 32;
                for (int g = 0; g < 4; ++g)
                    for (int h = 0; h < History; ++h)
                        memcpy(&history[h][8 * g], job.state + ((c0 / 8 + g) * History + h) * 8, 32);
                for (int c = 0; c < 32; ++c)
                    for (int t = 0; t <= History; ++t)
                        taps[t][c] = job.weight[(c0 + c) * job.channel_stride + t * job.tap_stride];
                const HVX_Vector current = *reinterpret_cast<const HVX_UVector *>(job.x + c0);
                HVX_Vector acc = Q6_V_vzero();
                auto term = [&](HVX_Vector value, int tap) {
                    const HVX_Vector product = Q6_Vsf_vmpy_VsfVsf(value, *reinterpret_cast<const HVX_Vector *>(taps[tap]));
                    return RoundProducts ? hvx_round_bf16(product) : product;
                };
                if constexpr (CurrentFirst) acc = term(current, History);
                for (int h = 0; h < History; ++h)
                    acc = Q6_Vsf_vadd_VsfVsf(acc, term(*reinterpret_cast<const HVX_Vector *>(history[h]), h));
                if constexpr (!CurrentFirst) acc = Q6_Vsf_vadd_VsfVsf(acc, term(current, History));
                if constexpr (RoundBeforeActivation) acc = hvx_round_bf16(acc);
                *reinterpret_cast<HVX_UVector *>(job.result + c0) = hvx_silu(acc);
                float shifted[32] __attribute__((aligned(128)));
                *reinterpret_cast<HVX_Vector *>(shifted) = current;
                for (int g = 0; g < 4; ++g) {
                    float *group = job.state + (c0 / 8 + g) * History * 8;
                    for (int h = 0; h + 1 < History; ++h) memcpy(group + h * 8, &history[h + 1][8 * g], 32);
                    memcpy(group + (History - 1) * 8, &shifted[8 * g], 32);
                }
            }
        });
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
