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
                            int64_t channel_stride, int64_t tap_stride, int64_t tokens = 1, int64_t x_token_stride = 0,
                            int64_t result_token_stride = 0) {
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
            int64_t channel_stride, tap_stride, tokens, x_stride, r_stride;
        } job{x_any, state_any, weight_any, result_any, channel_stride, tap_stride, tokens, x_token_stride,
              result_token_stride};
        // Jobs of V 32-channel vectors (four when the channels allow): per
        // token the V chains are independent and interleave.
        auto run = [&job](auto width, int64_t begin, int64_t end) {
            constexpr int V = decltype(width)::value;
            for (int64_t block = begin; block < end; ++block) {
                const int64_t base = block * 32 * V;
                alignas(128) float history[History][32 * V];
                alignas(128) float taps[History + 1][32 * V];
                for (int g = 0; g < 4 * V; ++g)
                    for (int h = 0; h < History; ++h)
                        memcpy(&history[h][8 * g], job.state + ((base / 8 + g) * History + h) * 8, 32);
                for (int c = 0; c < 32 * V; ++c)
                    for (int t = 0; t <= History; ++t)
                        taps[t][c] = job.weight[(base + c) * job.channel_stride + t * job.tap_stride];
                HVX_Vector tap[History + 1][V], past[History][V];
                for (int v = 0; v < V; ++v) {
                    for (int t = 0; t <= History; ++t) tap[t][v] = *reinterpret_cast<const HVX_Vector *>(&taps[t][32 * v]);
                    for (int h = 0; h < History; ++h) past[h][v] = *reinterpret_cast<const HVX_Vector *>(&history[h][32 * v]);
                }
                for (int64_t token = 0; token < job.tokens; ++token) {
                    const float *const x = job.x + token * job.x_stride + base;
                    HVX_Vector current[V], acc[V];
                    for (int v = 0; v < V; ++v) current[v] = *reinterpret_cast<const HVX_UVector *>(x + 32 * v);
                    auto term = [&](HVX_Vector value, const HVX_Vector &weight) {
                        const HVX_Vector product = Q6_Vsf_vmpy_VsfVsf(value, weight);
                        return RoundProducts ? hvx_round_bf16(product) : product;
                    };
                    for (int v = 0; v < V; ++v) acc[v] = CurrentFirst ? term(current[v], tap[History][v]) : Q6_V_vzero();
                    for (int h = 0; h < History; ++h)
                        for (int v = 0; v < V; ++v) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], term(past[h][v], tap[h][v]));
                    for (int v = 0; v < V; ++v) {
                        if constexpr (!CurrentFirst) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], term(current[v], tap[History][v]));
                        if constexpr (RoundBeforeActivation) acc[v] = hvx_round_bf16(acc[v]);
                    }
                    hvx_silu_n(acc);
                    float *const out = job.result + token * job.r_stride + base;
                    for (int v = 0; v < V; ++v) *reinterpret_cast<HVX_UVector *>(out + 32 * v) = acc[v];
                    for (int v = 0; v < V; ++v) {
                        for (int h = 0; h + 1 < History; ++h) past[h][v] = past[h + 1][v];
                        past[History - 1][v] = current[v];
                    }
                }
                for (int v = 0; v < V; ++v)
                    for (int h = 0; h < History; ++h) *reinterpret_cast<HVX_Vector *>(&history[h][32 * v]) = past[h][v];
                for (int g = 0; g < 4 * V; ++g) {
                    float *group = job.state + (base / 8 + g) * History * 8;
                    for (int h = 0; h < History; ++h) memcpy(group + h * 8, &history[h][8 * g], 32);
                }
            }
        };
        if (job.tokens > 1 && channels % 128 == 0)
            parallel_for(channels / 128, [&run](int64_t begin, int64_t end) { run(std::integral_constant<int, 4>{}, begin, end); });
        else
            parallel_for(channels / 32, [&run](int64_t begin, int64_t end) { run(std::integral_constant<int, 1>{}, begin, end); });
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
