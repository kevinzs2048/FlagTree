/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// Gated DeltaNet decode (one token) on HVX for the Hexagon target: the
// gdn_recurrent/persistent core with its per-value-head gates precomputed.
//
// For value head h (key head kh = tiled ? h % key_heads : h / repeats) and
// each value row v of its key_dim x value_dim FP32 state S (rows contiguous,
// state[(h * value_dim + v) * key_dim + k]):
//   kn = key[kh] / max(|key[kh]|, eps)            (or / sqrt(|.|^2 + eps))
//   qn = query[kh] / max(|query[kh]|, eps) * query_scale
//   t = S[v] * decay;  recalled = t . kn;  delta = (value[h, v] - recalled) * beta
//   S[v] = t + kn * delta;  core[h, v] = S[v] . qn
// the arithmetic of the generic template, computed once per key head instead
// of once per value, with FP32 lanes (summation order differs).
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <math.h>
#include <type_traits>
#include <stdint.h>
#include <string.h>

namespace ftt {
namespace hexagon {

inline float hvx_sum_sf(HVX_Vector value) {
    for (int bytes = 64; bytes >= 4; bytes >>= 1) value = Q6_Vsf_vadd_VsfVsf(value, Q6_V_vror_VR(value, bytes));
    float lanes[32] __attribute__((aligned(128)));
    *reinterpret_cast<HVX_Vector *>(lanes) = value;
    return lanes[0];
}

inline HVX_Vector hvx_splat_sf(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return Q6_V_vsplat_R(bits);
}

struct gdn_delta_job {
    const float *qkv;
    float *state, *core;
    const float *gates;  // beta, decay per value head
    const float *normalized;  // per key head: kn[key_dim] then qn[key_dim]
    int64_t value_heads, key_heads, repeats, key_dim, value_dim;
    bool tiled;
};

template <int KeyDim>
inline void gdn_delta_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const gdn_delta_job *>(opaque);
    constexpr int vectors = KeyDim / 32;
    const int64_t first = job.value_heads * part / parts, last = job.value_heads * (part + 1) / parts;
    for (int64_t head = first; head < last; ++head) {
        const int64_t key_head = job.tiled ? head % job.key_heads : head / job.repeats;
        const auto *kn = reinterpret_cast<const HVX_Vector *>(job.normalized + key_head * 2 * KeyDim);
        const auto *qn = kn + vectors;
        const float beta = job.gates[2 * head], decay = job.gates[2 * head + 1];
        const HVX_Vector decay_v = hvx_splat_sf(decay);
        // The state streams from DDR once per token: prefetch 16 rows ahead.
        constexpr int64_t ahead = 16;
        const uint64_t fetch = (uint64_t(KeyDim * 4) << 32) | (uint64_t(KeyDim * 4) << 16) | uint64_t(ahead);
        for (int64_t v = 0; v < job.value_dim; ++v) {
            const int64_t value = head * job.value_dim + v;
            if (v % ahead == 0 && (head + 1 < last || v + ahead < job.value_dim))
                Q6_l2fetch_AP(job.state + (value + ahead) * KeyDim, fetch);
            auto *row = reinterpret_cast<HVX_UVector *>(job.state + value * KeyDim);
            HVX_Vector decayed[vectors];
            HVX_Vector recall = Q6_V_vzero();
            for (int i = 0; i < vectors; ++i) {
                decayed[i] = Q6_Vsf_vmpy_VsfVsf(row[i], decay_v);
                recall = Q6_Vsf_vadd_VsfVsf(recall, Q6_Vsf_vmpy_VsfVsf(decayed[i], kn[i]));
            }
            const float recalled = hvx_sum_sf(recall);
            const float target = job.qkv[2 * job.key_heads * KeyDim + value];
            const HVX_Vector delta = hvx_splat_sf((target - recalled) * beta);
            HVX_Vector core = Q6_V_vzero();
            for (int i = 0; i < vectors; ++i) {
                const HVX_Vector updated = Q6_Vsf_vadd_VsfVsf(decayed[i], Q6_Vsf_vmpy_VsfVsf(kn[i], delta));
                row[i] = updated;
                core = Q6_Vsf_vadd_VsfVsf(core, Q6_Vsf_vmpy_VsfVsf(updated, qn[i]));
            }
            job.core[value] = hvx_sum_sf(core);
        }
    }
}

// True when the call's q/k/v, state and core buffers are FP32 (the HVX path).
template <class Q, class S, class C>
constexpr bool gdn_hvx_types() {
    using q = std::remove_cv_t<std::remove_pointer_t<Q>>;
    using s = std::remove_cv_t<std::remove_pointer_t<S>>;
    using c = std::remove_cv_t<std::remove_pointer_t<C>>;
    return std::is_same_v<q, float> && std::is_same_v<s, float> && std::is_same_v<c, float>;
}

// The decode delta rule over all value heads; gates[2h], gates[2h + 1] are
// head h's beta and decay. KeyDim % 32 == 0. Instantiated for any buffer
// types, it runs only for FP32 ones (gdn_hvx_types) and returns whether it ran.
template <int KeyDim, class Q, class S, class C>
inline bool gdn_delta_rule(const Q *qkv_any, S *state_any, C *core_any, const float *gates, int64_t value_heads,
                           int64_t key_heads, int64_t repeats, int64_t value_dim, bool tiled, float epsilon,
                           bool norm_add, float query_scale) {
    static_assert(KeyDim % 32 == 0, "key_dim must fill HVX vectors");
    if constexpr (!gdn_hvx_types<const Q *, S *, C *>()) {
        return false;
    } else {
    const float *qkv = qkv_any;
    float *state = state_any, *core = core_any;
    alignas(128) static float normalized[64 * 2 * KeyDim];  // up to 64 key heads
    if (key_heads > 64) __builtin_trap();
    for (int64_t key_head = 0; key_head < key_heads; ++key_head) {
        const float *query = qkv + key_head * KeyDim;
        const float *key = qkv + key_heads * KeyDim + key_head * KeyDim;
        float query_square_sum = 0.0f, key_square_sum = 0.0f;
        for (int k = 0; k < KeyDim; ++k) {
            query_square_sum += query[k] * query[k];
            key_square_sum += key[k] * key[k];
        }
        float query_norm, key_norm;
        if (norm_add) {
            query_norm = sqrtf(query_square_sum + epsilon);
            key_norm = sqrtf(key_square_sum + epsilon);
        } else {
            query_norm = sqrtf(query_square_sum);
            key_norm = sqrtf(key_square_sum);
            query_norm = query_norm > epsilon ? query_norm : epsilon;
            key_norm = key_norm > epsilon ? key_norm : epsilon;
        }
        float *kn = normalized + key_head * 2 * KeyDim, *qn = kn + KeyDim;
        for (int k = 0; k < KeyDim; ++k) {
            kn[k] = key[k] / key_norm;
            qn[k] = (query[k] / query_norm) * query_scale;
        }
    }
    gdn_delta_job job{qkv, state, core, gates, normalized, value_heads, key_heads, repeats, KeyDim, value_dim, tiled};
    parallel_parts(gdn_delta_part<KeyDim>, &job);
    return true;
    }
}

#if defined(FTT_HEXAGON_HMX)
// gdn_norm_gate_rows with its rows handed to the next projection: groups of 4 rows as 2 tokens x 2 heads
// (each row's operations those of gdn_norm_gate_rows), the head's two token rows written into the packed
// activation tile (hmx_pack_tile's vector) at vtcm + offset right away (see act_handoff_region).
// Per pool part: UDMA descriptors for the staged token-pair rows (x and z of a pair, two pairs in flight).
struct norm_stage_ring {
    udma_descriptor d[8];
    udma_descriptor *tail;
    unsigned next;
};
alignas(128) inline norm_stage_ring g_norm_rings[pool_parts];
inline udma_descriptor *norm_stage_rows(norm_stage_ring &r, const float *src, float *dst, unsigned row_bytes,
                                        unsigned src_stride) {
    if (!r.tail) r.tail = &r.d[7];
    udma_descriptor *x = &r.d[r.next++ % 8];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;  // 2D through L2 (the rows were just written by HVX stores)
    x->src = src;
    x->dst = dst;
    x->row_size = row_bytes;
    x->nrows = 2;
    x->src_stride = src_stride;
    x->dst_stride = row_bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

template <int ValueDim>
inline void gdn_norm_gate_pairs(float *rows, const float *z, const float *weight, int64_t stride, int64_t tokens,
                                int64_t heads, float epsilon, unsigned char *vtcm, uint32_t offset) {
    constexpr int vectors = ValueDim / 32;
    constexpr int R = 4;
    const int64_t head_pairs = (heads + 1) / 2, k_tiles = heads * vectors;
    // The stage: per part two buffers of a token pair's x and z rows (2 x 2 x width floats), under the tiles.
    const uint64_t width_bytes = uint64_t(heads * ValueDim * 4), pair_bytes = 4 * width_bytes;
    unsigned char *stage = nullptr;
#if !defined(FTT_NORM_NO_STAGE)
    if (width_bytes <= 0xffff && stride * 4 <= 0xffff && uint64_t(pool_parts) * 2 * pair_bytes + 2048 <= offset)
        stage = vtcm + ((offset - uint64_t(pool_parts) * 2 * pair_bytes) & ~uint64_t(2047));
#endif
    // silu of an FP16 value by table at the bottom of VTCM: silu_table[h] = hvx_silu_n(float(h)) for every FP16
    // bit pattern h (the same operations: the same results). z rows from an HMX projection hold FP16 values;
    // each group of z vectors is checked (FP32 -> FP16 -> FP32 exact) and computed as before otherwise.
    constexpr uint64_t silu_table_bytes = 65536 * 4, silu_gather_bytes = 16 * 128;
    float *silu_table = nullptr;
#if !defined(FTT_NORM_SILU_TABLE_OFF)
    if (silu_table_bytes + pool_parts * silu_gather_bytes <= uint64_t(stage ? stage - vtcm : offset)) {
        silu_table = reinterpret_cast<float *>(vtcm);
        parallel_for(65536 / 64, [silu_table](int64_t begin, int64_t end) {
            alignas(128) int16_t lanes_b[64];
            for (int i = 0; i < 64; ++i) lanes_b[i] = int16_t(i);
            const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b);
            for (int64_t g = begin; g < end; ++g) {  // FP16 patterns [64 g, 64 g + 64) as FP32, then silu
                const HVX_Vector h = Q6_Vh_vadd_VhVh(lanes, Q6_Vh_vsplat_R(int32_t(64 * g)));
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h);  // lo: even lanes (patterns 64 g + 2 i), hi: odd
                HVX_Vector v[2] = {Q6_V_lo_W(w), Q6_V_hi_W(w)};
                hvx_silu_n(v);
                const HVX_VectorPair back = Q6_W_vshuff_VVR(v[1], v[0], -4);  // words in pattern order
                reinterpret_cast<HVX_Vector *>(silu_table + 64 * g)[0] = Q6_V_lo_W(back);
                reinterpret_cast<HVX_Vector *>(silu_table + 64 * g)[1] = Q6_V_hi_W(back);
            }
        });
    }
#endif
    parallel_for((tokens / 2) * head_pairs, [&](int64_t begin, int64_t end) {
        const int64_t part = (begin * pool_parts + (tokens / 2) * head_pairs - 1) / ((tokens / 2) * head_pairs);
        float *const buf[2] = {stage ? reinterpret_cast<float *>(stage + (part * 2) * pair_bytes) : nullptr,
                               stage ? reinterpret_cast<float *>(stage + (part * 2 + 1) * pair_bytes) : nullptr};
        udma_descriptor *pend[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
        const int64_t tp_first = begin / head_pairs, tp_last = (end - 1) / head_pairs;
        auto issue = [&](int64_t tp) {
            const int b = int((tp - tp_first) & 1);
            pend[b][0] = norm_stage_rows(g_norm_rings[part], rows + 2 * tp * stride, buf[b], unsigned(width_bytes),
                                         unsigned(stride * 4));
            pend[b][1] = norm_stage_rows(g_norm_rings[part], z + 2 * tp * stride, buf[b] + 2 * heads * ValueDim,
                                         unsigned(width_bytes), unsigned(stride * 4));
        };
        if (stage) {
            issue(tp_first);
            if (tp_first + 1 <= tp_last) issue(tp_first + 1);
        }
        int64_t staged_tp = -1;
        const uint64_t piece = uint64_t(heads * ValueDim * 4);
        auto fetch = [&](int64_t pair) {  // the x and z rows of a token pair into L2
            if (2 * pair >= tokens || piece > 0xffff || stride * 4 > 0xffff) return;
            Q6_l2fetch_AP(rows + 2 * pair * stride, (uint64_t(stride * 4) << 32) | (piece << 16) | 2u);
            Q6_l2fetch_AP(const_cast<float *>(z + 2 * pair * stride), (uint64_t(stride * 4) << 32) | (piece << 16) | 2u);
        };
        int64_t fetched = begin / head_pairs;
        fetch(fetched);
        fetch(++fetched);
        for (int64_t u = begin; u < end; ++u) {
            const int64_t tp = u / head_pairs, h0 = 2 * (u % head_pairs), t0 = 2 * tp;
            const int bsel = int((tp - tp_first) & 1);
            if (stage && tp != staged_tp) {  // this pair's rows: wait for them, then ask for the pair after next
                udma_wait(pend[bsel][0]);
                udma_wait(pend[bsel][1]);
                staged_tp = tp;
                if (tp > tp_first && tp + 1 <= tp_last) issue(tp + 1);
            }
            if (!stage) while (fetched < tp + 2) fetch(++fetched);
            const int count = h0 + 1 < heads ? 4 : 2;
            float *x[R];
            const float *g[R];
            const float *xs[R];
            for (int r = 0; r < R; ++r) {  // r: token t0 + (r & 1), head h0 + (r >> 1)
                const int rr = r < count ? r : 0;
                const int64_t t = t0 + (rr & 1), h = h0 + (rr >> 1);
                x[r] = rows + t * stride + h * ValueDim;
                g[r] = stage ? buf[bsel] + 2 * heads * ValueDim + (rr & 1) * heads * ValueDim + h * ValueDim
                             : z + t * stride + h * ValueDim;
                xs[r] = stage ? buf[bsel] + (rr & 1) * heads * ValueDim + h * ValueDim : x[r];
            }
            HVX_Vector value[R][vectors], squares[R];
            for (int r = 0; r < R; ++r) {
                squares[r] = Q6_V_vzero();
                for (int k = 0; k < vectors; ++k) {
                    value[r][k] = *reinterpret_cast<const HVX_UVector *>(xs[r] + 32 * k);
                    squares[r] = Q6_Vsf_vadd_VsfVsf(squares[r], Q6_Vsf_vmpy_VsfVsf(value[r][k], value[r][k]));
                }
            }
            float sums[R];
            for (int r = 0; r < R; ++r) sums[r] = hvx_sum_sf(squares[r]);
            HVX_Vector inverse_rms[R];
            for (int r = 0; r < R; ++r) inverse_rms[r] = hvx_splat_sf(ftt::rsqrt(sums[r] / float(ValueDim) + epsilon));
            HVX_Vector gate[R * vectors];
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < vectors; ++k) gate[r * vectors + k] = *reinterpret_cast<const HVX_UVector *>(g[r] + 32 * k);
            bool gate_done = false;
            if (silu_table) {
                HVX_Vector idx[R * vectors], miss = Q6_V_vzero();
                for (int i = 0; i < R * vectors; ++i) {
                    const HVX_Vector h2 = Q6_Vhf_vcvt_VsfVsf(gate[i], gate[i]);  // word j: two copies of h(gate[j])
                    miss = Q6_V_vor_VV(miss, Q6_V_vxor_VV(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(h2)), gate[i]));
                    idx[i] = Q6_Vw_vasl_VwR(Q6_V_vand_VV(h2, Q6_V_vsplat_R(0xffff)), 2);
                }
                alignas(128) int32_t miss_b[32];
                *reinterpret_cast<HVX_Vector *>(miss_b) = miss;
                int32_t any = 0;
                for (int i = 0; i < 32; ++i) any |= miss_b[i];
                if (!any) {
                    HVX_Vector *gathered = reinterpret_cast<HVX_Vector *>(
                        reinterpret_cast<unsigned char *>(silu_table) + 65536 * 4 + part * 16 * 128);
                    const uint32_t base = uint32_t(reinterpret_cast<uintptr_t>(silu_table));
                    for (int i = 0; i < R * vectors; ++i) Q6_vgather_ARMVw(gathered + i, base, 65536 * 4 - 1, idx[i]);
                    for (int i = 0; i < R * vectors; ++i) gate[i] = gathered[i];
                    gate_done = true;
                }
            }
            if (!gate_done) hvx_silu_n(gate);
            HVX_Vector result[R][vectors];
            for (int r = 0; r < count; ++r)
                for (int k = 0; k < vectors; ++k) {
                    const HVX_Vector w = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
                    result[r][k] = Q6_Vsf_vmpy_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(value[r][k], inverse_rms[r]), w), gate[r * vectors + k]);
                    *reinterpret_cast<HVX_UVector *>(x[r] + 32 * k) = result[r][k];
                }
            const int64_t rt = t0 / 32, p = (t0 % 32) / 2;
            for (int hh = 0; hh < count / 2; ++hh)
                for (int k = 0; k < vectors; ++k) {
                    const int64_t kt = (h0 + hh) * vectors + k;
                    reinterpret_cast<HVX_Vector *>(vtcm + offset + (rt * k_tiles + kt) * hmx_tile_bytes)[p] =
                        Q6_Vhf_vcvt_VsfVsf(result[2 * hh][k], result[2 * hh + 1][k]);
                }
        }
        for (int b = 0; b < 2; ++b)
            for (int k = 0; k < 2; ++k)
                if (pend[b][k] && !pend[b][k]->done) udma_wait(pend[b][k]);
    });
}
#endif

// The GDN output norm of prefill rows on HVX, in place: per token t and value
// head h over x = rows + t * stride + h * ValueDim,
//   x = ((x * rsqrt(mean(x^2) + epsilon)) * weight) * silu(z)
// with z at the same offsets from `z` (the template's arithmetic; summation
// order and the exponential differ by FP32 rounding).
template <int ValueDim>
inline void gdn_norm_gate_rows(float *rows, const float *z, const float *weight, int64_t stride, int64_t tokens,
                               int64_t heads, float epsilon, bool accurate_silu, bool handoff = false) {
    static_assert(ValueDim % 32 == 0, "value_dim must fill HVX vectors");
    (void)accurate_silu;  // both forms are x / (1 + exp(-x)) here
    constexpr int vectors = ValueDim / 32;
#if defined(FTT_GDN_NO_NORM_ROWS)
    for (int64_t t = 0; t < tokens; ++t)
        for (int64_t h = 0; h < heads; ++h) {
            float *x = rows + t * stride + h * ValueDim;
            const float *g = z + t * stride + h * ValueDim;
            float square_sum = 0.0f;
            for (int v = 0; v < ValueDim; ++v) square_sum += x[v] * x[v];
            const float inverse_rms = ftt::rsqrt(square_sum / float(ValueDim) + epsilon);
            for (int v = 0; v < ValueDim; ++v) x[v] = ((x[v] * inverse_rms) * weight[v]) * ftt::silu(g[v]);
        }
    return;
#endif
#if defined(FTT_HEXAGON_HMX)
    if (handoff && tokens % 2 == 0 && (heads * ValueDim) % 32 == 0) {  // the out projection may take the rows packed
        uint32_t offset = 0;
        unsigned char *vtcm = act_handoff_region(tokens, heads * ValueDim, offset);
        if (vtcm) {
            gdn_norm_gate_pairs<ValueDim>(rows, z, weight, stride, tokens, heads, epsilon, vtcm, offset);
            act_handoff_publish(rows, tokens, heads * ValueDim, offset, stride);
            return;
        }
    }
#else
    (void)handoff;
#endif
    // Rows in groups of R: per row the operations of the single-row form, the
    // R chains independent (interleaved by the compiler).
    constexpr int R = 4;
    parallel_for(tokens * heads, [&](int64_t begin, int64_t end) {
#if !defined(FTT_NORM_NO_PREFETCH)
        // The x and z pieces of a token (heads x ValueDim floats) into L2 two tokens ahead.
        const uint64_t piece = uint64_t(heads * ValueDim * 4);
        auto fetch = [&](int64_t t) {
            if (t >= tokens || piece > 0xffff) return;
            Q6_l2fetch_AP(rows + t * stride, (piece << 32) | (piece << 16) | 1u);
            Q6_l2fetch_AP(const_cast<float *>(z + t * stride), (piece << 32) | (piece << 16) | 1u);
        };
        int64_t fetched = begin / heads;
        fetch(fetched);
        fetch(++fetched);
#endif
        for (int64_t i0 = begin; i0 < end; i0 += R) {
#if !defined(FTT_NORM_NO_PREFETCH)
            while (fetched < i0 / heads + 2) fetch(++fetched);
#endif
            const int count = end - i0 < R ? int(end - i0) : R;
            float *x[R];
            const float *g[R];
            for (int r = 0; r < R; ++r) {
                const int64_t i = i0 + (r < count ? r : 0), t = i / heads, h = i % heads;
                x[r] = rows + t * stride + h * ValueDim;
                g[r] = z + t * stride + h * ValueDim;
            }
            HVX_Vector value[R][vectors], squares[R];
            for (int r = 0; r < R; ++r) {
                squares[r] = Q6_V_vzero();
                for (int k = 0; k < vectors; ++k) {
                    value[r][k] = *reinterpret_cast<const HVX_UVector *>(x[r] + 32 * k);
                    squares[r] = Q6_Vsf_vadd_VsfVsf(squares[r], Q6_Vsf_vmpy_VsfVsf(value[r][k], value[r][k]));
                }
            }
            float sums[R];
            for (int r = 0; r < R; ++r) sums[r] = hvx_sum_sf(squares[r]);
            HVX_Vector inverse_rms[R];
            for (int r = 0; r < R; ++r) inverse_rms[r] = hvx_splat_sf(ftt::rsqrt(sums[r] / float(ValueDim) + epsilon));
            HVX_Vector gate[R * vectors];
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < vectors; ++k) gate[r * vectors + k] = *reinterpret_cast<const HVX_UVector *>(g[r] + 32 * k);
            hvx_silu_n(gate);
            for (int r = 0; r < count; ++r)
                for (int k = 0; k < vectors; ++k) {
                    const HVX_Vector w = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
                    *reinterpret_cast<HVX_UVector *>(x[r] + 32 * k) = Q6_Vsf_vmpy_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(value[r][k], inverse_rms[r]), w), gate[r * vectors + k]);
                }
        }
    });
}

} // namespace hexagon
} // namespace ftt
