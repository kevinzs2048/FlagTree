/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// nn.routed_experts on Hexagon v73 HVX, one token row at a time (Qwen3.5/3.6 MoE):
//   logits = router x (FP32, the rows streamed through VTCM by UDMA), p = softmax(logits), the top_k experts
//   by p (renormalized), and out = sum_k w_k down_k(silu(gate_k x) * up_k x) + sigmoid(shared_gate . x) shared,
// gate/up/down being the selected experts' slices of native K-quant stacks [E][rows][row bytes]. Every
// projection is the int16_block32 matrix-vector product of the dense K-quant path (kquant_hvx.h: the panel
// layout, kq_unit_dot): the selected experts' 32-row panels form one gathered list split over the pool, each
// panel's units streamed through the part's VTCM slot. silu(g) * u on HVX (math_hvx.h); sums in FP32.
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/gdn_hvx.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace ftt {
namespace hexagon {


// ---- int8_block32 activations on vrmpy for Q4_K expert stacks (activation_quantization int8_block32) --------------------------------
// The prepared Q4_K units of an expert stack get their code bytes rearranged once (moe_i8_relayout) so word lane i
// of a code vector holds row i's four k values (the bytes 2i, 2i + 1, 64 + 2i, 65 + 2i of the int16 layout, which
// that path pairs with activation codes 4v .. 4v + 3): a vector's low/high nibbles then multiply four int8
// activation codes per lane in one vrmpy, without unpacking.
struct kq_matvec_job8 {
    const uint32_t *words;  // int8 codes, four per word
    const float *scales, *sums;
};

// Units [0, units) of a prepared Q4_K region (unit_bytes each): their 32 code vectors rearranged in place.
inline void moe_i8_relayout_units(unsigned char *base, int64_t units) {
    using fmt = kq_format<kq_encoding::q4_k>;
    for (int64_t u = 0; u < units; ++u)
        for (int64_t v = 0; v < fmt::header / 128; ++v) {
            HVX_Vector *p = reinterpret_cast<HVX_Vector *>(base + u * fmt::unit_bytes + v * 128);
            *p = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(*p, 64), *p, -2));
        }
}

template <bool Aligned = true>
__attribute__((always_inline)) inline HVX_Vector kq_unit_dot_q4k_i8(const kq_matvec_job8 &job, const unsigned char *unit,
                                                                   int64_t index, HVX_Vector acc) {
    using fmt = kq_format<kq_encoding::q4_k>;
    const int64_t block0 = index * fmt::unit_tiles;
    const unsigned char *header = unit + fmt::header;
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(header));
    const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256),
                     c = kq_vload<Aligned>(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const HVX_Vector scb = half ? Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top))
                                    : Q6_V_vand_VV(a, six);
        const HVX_Vector mnb = half ? Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top))
                                    : Q6_V_vand_VV(b, six);
        HVX_Vector sc[4], mn[4];
        kq_bytes_to_words(scb, sc);
        kq_bytes_to_words(mnb, mn);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * half + p;
            const int64_t ba = block0 + 2 * t, bb = ba + 1;
            const uint32_t *wa = job.words + ba * 8, *wb = job.words + bb * 8;
            HVX_Vector da0 = Q6_V_vzero(), db0 = Q6_V_vzero(), da1 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
            for (int v = 0; v < 8; v += 2) {
                HVX_Vector l0, h0, l1, h1;
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v, l0, h0);
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v + 1, l1, h1);
                da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, l0, static_cast<int>(wa[v]));
                db0 = Q6_Vw_vrmpyacc_VwVubRb(db0, h0, static_cast<int>(wb[v]));
                da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, l1, static_cast<int>(wa[v + 1]));
                db1 = Q6_Vw_vrmpyacc_VwVubRb(db1, h1, static_cast<int>(wb[v + 1]));
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int g = 2 * p + e;
                const int64_t blk = e ? bb : ba;
                const HVX_Vector ds = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[g]));
                const HVX_Vector dmn = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[g]));
                const HVX_Vector dot = e ? Q6_Vw_vadd_VwVw(db0, db1) : Q6_Vw_vadd_VwVw(da0, da1);
                const HVX_Vector term = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot),
                                                           Q6_Vsf_vmpy_VsfVsf(ds, hvx_f32(job.scales[blk])));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vsub_VsfVsf(term, Q6_Vsf_vmpy_VsfVsf(dmn, hvx_f32(job.sums[blk]))));
            }
        }
    }
    return acc;
}

// int8_block32 codes (nearest, ties to even, |code| <= 127) in natural order, per-block scales and
// scale * sum(codes); n % 128 == 0.
inline void quantize_int8_block32(const float *x, int64_t n, int8_t *codes, float *scales, float *sums) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff), magic = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector high = Q6_V_vsplat_R(127), low = Q6_V_vsplat_R(-127);
    for (int64_t base = 0; base < n; base += 128) {
        HVX_Vector words[4];
        for (int j = 0; j < 4; ++j) {
            const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(x + base + 32 * j);
            HVX_Vector m = Q6_V_vand_VV(v, magnitude);
            for (int bytes = 64; bytes >= 4; bytes >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, bytes));
            const int32_t amax_bits = hvx_lane0_bits(m);
            float amax;
            memcpy(&amax, &amax_bits, 4);
            const float scale = amax / 127.0f, inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            int32_t inverse_bits;
            memcpy(&inverse_bits, &inverse, 4);
            const HVX_Vector rounded = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v, Q6_V_vsplat_R(inverse_bits)), magic);
            words[j] = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(rounded, magic), high), low);
            HVX_Vector s = words[j];
            for (int bytes = 64; bytes >= 4; bytes >>= 1) s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, bytes));
            const int32_t total = hvx_lane0_bits(s);
            scales[(base + 32 * j) / 32] = scale;
            sums[(base + 32 * j) / 32] = scale * float(total);
        }
        const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(words[1], words[0]), h23 = Q6_Vh_vpacke_VwVw(words[3], words[2]);
        *reinterpret_cast<HVX_UVector *>(codes + base) = Q6_Vb_vpacke_VhVh(h23, h01);
    }
}

// Each prepared Q4_K expert stack rearranged once per library (decode and prefill programs share it).
inline const unsigned char *g_moe_i8_stacks[1024];
inline void moe_i8_prepare(const unsigned char *stack, int64_t rows, int64_t k) {
    for (auto *p : g_moe_i8_stacks) {
        if (p == stack) return;
        if (!p) break;
    }
    for (auto *&p : g_moe_i8_stacks)
        if (!p) { p = stack; break; }
    moe_i8_relayout_units(const_cast<unsigned char *>(stack), rows / 32 * (k / 256));
}

// The experts' unit product: int16_block32 codes on vdmpy, or (I8: activation_quantization int8_block32) Q4_K
// stacks with int8_block32 codes on vrmpy (other encodings keep int16_block32).
template <kq_encoding F, bool I8>
__attribute__((always_inline)) inline HVX_Vector moe_dot(const kq_matvec_job &mj, const unsigned char *unit, int64_t u,
                                                         HVX_Vector acc) {
    if constexpr (I8 && F == kq_encoding::q4_k)
        return kq_unit_dot_q4k_i8<true>(kq_matvec_job8{mj.words, mj.scales, mj.sums}, unit, u, acc);
    return kq_unit_dot<F, true>(mj, unit, u, acc);
}
template <kq_encoding F, bool I8> inline bool moe_prepare(const unsigned char *stack, int64_t rows, int64_t k) {
    if (!prepare_kq<F>(stack, rows, k)) return false;
    if constexpr (I8 && F == kq_encoding::q4_k) moe_i8_prepare(stack, rows, k);
    return true;
}

constexpr int moe_max_top_k = 16;
constexpr int64_t moe_max_ff = 1024, moe_max_hidden = 8192, moe_max_experts = 512;

struct moe_panel_task {
    const unsigned char *w;
    const uint32_t *words;
    const float *scales, *sums;
    float *out;
};

template <kq_encoding F, bool I8> struct moe_gather_job {
    const moe_panel_task *tasks;
    int64_t n, units;
    unsigned char *vtcm;
};

// Panels [first, last) of the list per part, each one DMA'd whole into the part's VTCM slot (up to three in
// flight) and reduced as in kq_matvec_part.
template <kq_encoding F, bool I8> inline void moe_gather_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_gather_job<F, I8> *>(opaque);
    using fmt = kq_format<F>;
    const int64_t first = job.n * part / parts, last = job.n * (part + 1) / parts;
    if (first >= last) return;
    const unsigned panel_bytes = unsigned(job.units * fmt::unit_bytes);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    int in_flight = int(q8_0_slot_bytes / panel_bytes);
    if (in_flight > 3) in_flight = 3;
    if (in_flight < 1) __builtin_trap();
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[3] = {};
    for (int i = 0; i < in_flight && first + i < last; ++i)
        pending[i] = udma_push(ring, job.tasks[first + i].w, slots + i * panel_bytes, panel_bytes);
    for (int64_t t = first; t < last; ++t) {
        const int b = int((t - first) % in_flight);
        udma_wait(pending[b]);
        const moe_panel_task &task = job.tasks[t];
        const kq_matvec_job mj{nullptr, 0, 0, task.words, task.scales, task.sums, nullptr, nullptr};
        HVX_Vector acc = Q6_V_vzero();
        for (int64_t u = 0; u < job.units; ++u)
            acc = moe_dot<F, I8>(mj, slots + b * panel_bytes + u * fmt::unit_bytes, u, acc);
        *reinterpret_cast<HVX_UVector *>(task.out) = acc;
        if (t + in_flight < last)
            pending[b] = udma_push(ring, job.tasks[t + in_flight].w, slots + b * panel_bytes, panel_bytes);
    }
}

template <kq_encoding F, bool I8> inline void moe_run_gather(const moe_panel_task *tasks, int64_t n, int64_t k) {
    moe_gather_job<F, I8> job{tasks, n, k / kq_unit_k<F>(), q8_0_vtcm()};
    if (!job.vtcm) __builtin_trap();
    parallel_parts(moe_gather_part<F, I8>, &job);
}

// int16_block32 codes, scales and scale * sum(codes) of n values (n % 64 == 0).
inline void moe_quantize(const float *x, int64_t n, int16_t *codes, float *scales, float *sums) {
    quantize_int16_block32_hvx_range(x, codes, scales, 0, n);
    for (int64_t b = 0; b < n / 32; ++b) {
        int32_t total = 0;
        for (int i = 0; i < 32; ++i) total += codes[b * 32 + i];
        sums[b] = scales[b] * float(total);
    }
}

// The codes a stack of encoding F reduces against: int8 for Q4_K when I8, else int16_block32.
template <kq_encoding F, bool I8> inline void moe_quantize_for(const float *x, int64_t n, int16_t *codes, float *scales, float *sums) {
    if constexpr (I8 && F == kq_encoding::q4_k) {
        quantize_int8_block32(x, n, reinterpret_cast<int8_t *>(codes), scales, sums);
        return;
    }
    moe_quantize(x, n, codes, scales, sums);
}

struct moe_router_job {
    const float *w, *x;
    float *logits;
    int64_t rows, h;
    unsigned char *vtcm;
};
// Router rows through the part's VTCM slot (UDMA, a few rows per chunk), FP32 dots on HVX.
inline void moe_router_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_router_job *>(opaque);
    const int64_t first = job.rows * part / parts, last = job.rows * (part + 1) / parts;
    if (first >= last) return;
    int64_t rows_per_chunk = int64_t(q8_0_slot_bytes / 3) / (job.h * 4);
    if (rows_per_chunk < 1) __builtin_trap();
    if (rows_per_chunk > 8) rows_per_chunk = 8;
    const unsigned chunk_bytes = unsigned(rows_per_chunk * job.h * 4);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[3] = {};
    const int64_t chunks = (last - first + rows_per_chunk - 1) / rows_per_chunk;
    auto rows_of = [&](int64_t c) { return first + (c + 1) * rows_per_chunk <= last ? rows_per_chunk : last - first - c * rows_per_chunk; };
    for (int i = 0; i < 3 && i < chunks; ++i)
        pending[i] = udma_push(ring, job.w + (first + i * rows_per_chunk) * job.h, slots + i * chunk_bytes,
                               unsigned(rows_of(i) * job.h * 4));
    const HVX_Vector *x = reinterpret_cast<const HVX_Vector *>(job.x);
    for (int64_t c = 0; c < chunks; ++c) {
        const int b = int(c % 3);
        udma_wait(pending[b]);
        const int64_t r0 = first + c * rows_per_chunk, rows = rows_of(c);
        for (int64_t r = 0; r < rows; ++r) {
            const HVX_Vector *w = reinterpret_cast<const HVX_Vector *>(slots + b * chunk_bytes + r * job.h * 4);
            HVX_Vector acc[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
            for (int64_t i = 0; i < job.h / 32; i += 4)
                for (int j = 0; j < 4; ++j) acc[j] = Q6_Vsf_vadd_VsfVsf(acc[j], Q6_Vsf_vmpy_VsfVsf(w[i + j], x[i + j]));
            job.logits[r0 + r] =
                hvx_sum_sf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(acc[0], acc[1]), Q6_Vsf_vadd_VsfVsf(acc[2], acc[3])));
        }
        if (c + 3 < chunks)
            pending[b] = udma_push(ring, job.w + (first + (c + 3) * rows_per_chunk) * job.h, slots + b * chunk_bytes,
                                   unsigned(rows_of(c + 3) * job.h * 4));
    }
}

struct moe_scratch {
    alignas(128) float x[moe_max_hidden];
    alignas(128) int16_t x_codes[moe_max_hidden];
    alignas(128) float x_scales[moe_max_hidden / 32], x_sums[moe_max_hidden / 32];
    alignas(128) float logits[moe_max_experts];
    alignas(128) float gate[moe_max_top_k][moe_max_ff], up[moe_max_top_k][moe_max_ff], act[moe_max_top_k][moe_max_ff];
    alignas(128) int16_t act_codes[moe_max_top_k][moe_max_ff];
    alignas(128) float act_scales[moe_max_top_k][moe_max_ff / 32], act_sums[moe_max_top_k][moe_max_ff / 32];
    alignas(128) float down[moe_max_top_k][moe_max_hidden];
    moe_panel_task tasks[moe_max_top_k * 2 * (moe_max_hidden / 32)];
};
inline moe_scratch g_moe;

// One token row. x, shared and out: hidden floats; router: [E][H] FP32; *_stack: native K-quant stacks.
template <kq_encoding Fg, kq_encoding Fu, kq_encoding Fd, bool I8 = false>
inline void routed_experts_token(const float *x_in, const float *router, const unsigned char *gate_stack,
                                 const unsigned char *up_stack, const unsigned char *down_stack, const float *shared,
                                 const float *shared_gate, float *out, int64_t H, int64_t E, int64_t F, int K,
                                 bool normalize) {
    static_assert(Fg == Fu, "gate and up share one gathered product");
#if defined(FTT_MOE_ABLATE_SKIP)  // measurement builds only: the layer without its routed experts
    for (int64_t i = 0; i < H; ++i) out[i] = shared[i];
    return;
#endif
    if (H > moe_max_hidden || H % 128 || F > moe_max_ff || F % 64 || K > moe_max_top_k || E > moe_max_experts)
        __builtin_trap();
    moe_scratch &s = g_moe;
    memcpy(s.x, x_in, size_t(H) * 4);  // aligned for the vector loads
    const int64_t gu_row = kq_row_bytes<Fg>(H), down_row = kq_row_bytes<Fd>(F);
    if (!moe_prepare<Fg, I8>(gate_stack, E * F, H) || !moe_prepare<Fu, I8>(up_stack, E * F, H) || !moe_prepare<Fd, I8>(down_stack, E * H, F))
        __builtin_trap();
    // Router logits, softmax, top-k and renormalized weights.
    moe_router_job rj{router, s.x, s.logits, E, H, q8_0_vtcm()};
    if (!rj.vtcm) __builtin_trap();
    parallel_parts(moe_router_part, &rj);
    float m = s.logits[0];
    for (int64_t e = 1; e < E; ++e) m = s.logits[e] > m ? s.logits[e] : m;
    float probs[moe_max_experts], total = 0.0f;
    for (int64_t e = 0; e < E; ++e) { probs[e] = expf(s.logits[e] - m); total += probs[e]; }
    for (int64_t e = 0; e < E; ++e) probs[e] /= total;
    int ids[moe_max_top_k];
    float weights[moe_max_top_k], wsum = 0.0f;
    bool taken[moe_max_experts] = {};
    for (int k = 0; k < K; ++k) {
        int best = -1;
        for (int64_t e = 0; e < E; ++e)
            if (!taken[e] && (best < 0 || probs[e] > probs[best])) best = int(e);
        taken[best] = true;
        ids[k] = best;
        weights[k] = probs[best];
        wsum += probs[best];
    }
    if (normalize)
        for (int k = 0; k < K; ++k) weights[k] /= wsum;
    // Gate and up of every selected expert: one gathered panel list.
    moe_quantize_for<Fg, I8>(s.x, H, s.x_codes, s.x_scales, s.x_sums);
    int64_t n = 0;
    auto add = [&](const unsigned char *w, float *o, const int16_t *codes, const float *scales, const float *sums) {
        s.tasks[n++] = moe_panel_task{w, reinterpret_cast<const uint32_t *>(codes), scales, sums, o};
    };
    for (int k = 0; k < K; ++k)
        for (int64_t p = 0; p < F / 32; ++p) {
            const int64_t row = int64_t(ids[k]) * F + p * 32;
            add(gate_stack + row * gu_row, s.gate[k] + p * 32, s.x_codes, s.x_scales, s.x_sums);
            add(up_stack + row * gu_row, s.up[k] + p * 32, s.x_codes, s.x_scales, s.x_sums);
        }
    moe_run_gather<Fg, I8>(s.tasks, n, H);
    // silu(gate) * up on HVX, quantized per expert, the experts split over the pool.
    struct act_job { int k; int64_t f; } aj{K, F};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const act_job *>(opaque);
        moe_scratch &s = g_moe;
        for (int64_t k = int64_t(j.k) * part / parts; k < int64_t(j.k) * (part + 1) / parts; ++k) {
            for (int64_t i = 0; i < j.f; i += 128) {
                HVX_Vector g[4], u[4], v[4];
                for (int q = 0; q < 4; ++q) {
                    g[q] = *reinterpret_cast<const HVX_Vector *>(s.gate[k] + i + 32 * q);
                    u[q] = *reinterpret_cast<const HVX_Vector *>(s.up[k] + i + 32 * q);
                }
                hvx_sigmoid_gate_n(v, g, g);  // g * sigmoid(g)
                for (int q = 0; q < 4; ++q)
                    *reinterpret_cast<HVX_Vector *>(s.act[k] + i + 32 * q) = Q6_Vsf_vmpy_VsfVsf(v[q], u[q]);
            }
            moe_quantize_for<Fd, I8>(s.act[k], j.f, s.act_codes[k], s.act_scales[k], s.act_sums[k]);
        }
    }, &aj);
    // Down of every selected expert against its own activation.
    n = 0;
    for (int k = 0; k < K; ++k)
        for (int64_t p = 0; p < H / 32; ++p)
            add(down_stack + (int64_t(ids[k]) * H + p * 32) * down_row, s.down[k] + p * 32, s.act_codes[k],
                s.act_scales[k], s.act_sums[k]);
    moe_run_gather<Fd, I8>(s.tasks, n, F);
    // Weighted sum plus the sigmoid-gated shared expert, on HVX.
    const HVX_Vector *xv = reinterpret_cast<const HVX_Vector *>(s.x);
    HVX_Vector g = Q6_V_vzero();
    for (int64_t i = 0; i < H / 32; ++i)
        g = Q6_Vsf_vadd_VsfVsf(g, Q6_Vsf_vmpy_VsfVsf(reinterpret_cast<const HVX_UVector *>(shared_gate)[i], xv[i]));
    const float shared_weight = 1.0f / (1.0f + expf(-hvx_sum_sf(g)));
    HVX_Vector wk[moe_max_top_k];
    for (int k = 0; k < K; ++k) wk[k] = hvx_splat_sf(weights[k]);
    const HVX_Vector ws = hvx_splat_sf(shared_weight);
    for (int64_t i = 0; i < H; i += 32) {
        HVX_Vector acc = Q6_Vsf_vmpy_VsfVsf(ws, *reinterpret_cast<const HVX_UVector *>(shared + i));
        for (int k = 0; k < K; ++k)
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(wk[k], *reinterpret_cast<const HVX_Vector *>(s.down[k] + i)));
        *reinterpret_cast<HVX_UVector *>(out + i) = acc;
    }
}


// ---- Several token rows per call (prefill): every selected expert's panels stream once per call ----------------
// The rows are routed together (router rows through VTCM once per group of up to 8 token rows), grouped by
// expert, and each gate/up/down panel is DMA'd once and reduced against every row that selected it. Per row the
// router logits, the selection, the gate/up/down values and the activation quantization are those of
// routed_experts_token (the same reductions in the same order); only the final sum adds the experts in expert
// order instead of selection order.
constexpr int64_t moe_max_rows = 512;

// One panel list entry: a gate (then its up) or a down panel of one expert, against that expert's slots.
struct moe_rows_task {
    const unsigned char *w;
    int32_t expert, panel;
};

struct moe_rows_scratch {
    int64_t rows = 0, hidden = 0, ff = 0, top_k = 0, experts = 0;
    unsigned char *memory = nullptr;
    float *x = nullptr, *x_scales = nullptr, *x_sums = nullptr, *logits = nullptr;
    int16_t *x_codes = nullptr, *act_codes = nullptr;
    float *act = nullptr, *act_scales = nullptr, *act_sums = nullptr;
    int32_t *slot_expert = nullptr, *expert_start = nullptr, *expert_slots = nullptr;
    float *slot_weight = nullptr, *shared_weight = nullptr;
    float *gate_tmp = nullptr;  // per part: rows x 32 gate values of the panel being reduced
    float *shared = nullptr;    // the rows' shared-expert outputs (FP32)
    struct moe_rows_task *tasks = nullptr;
};
inline moe_rows_scratch g_moe_rows;

inline bool moe_rows_reserve(int64_t T, int64_t H, int64_t F, int64_t K, int64_t E) {
    moe_rows_scratch &s = g_moe_rows;
    if (s.memory && T <= s.rows && H == s.hidden && F == s.ff && K == s.top_k && E == s.experts) return true;
    free(s.memory);
    s.memory = nullptr;
    int64_t at = 0;
    auto take = [&](int64_t bytes) { const int64_t here = at; at += (bytes + 127) / 128 * 128; return here; };
    const int64_t ox = take(T * H * 4), oxc = take(T * H * 2), oxs = take(T * H / 32 * 4), oxu = take(T * H / 32 * 4),
                  ol = take(T * E * 4), oa = take(T * K * F * 4), oac = take(T * K * F * 2),
                  oas = take(T * K * F / 32 * 4), oau = take(T * K * F / 32 * 4), ose = take(T * K * 4),
                  oes = take((E + 1) * 4), oel = take(T * K * 4), osw = take(T * K * 4), osh = take(T * 4),
                  ogt = take(int64_t(pool_parts) * T * 32 * 4), osr = take(T * H * 4),
                  otk = take(E * (2 * F / 32 > H / 32 ? 2 * F / 32 : H / 32) * int64_t(sizeof(moe_rows_task)));
    unsigned char *raw = static_cast<unsigned char *>(malloc(size_t(at + 128)));
    if (!raw) return false;
    unsigned char *base = reinterpret_cast<unsigned char *>((reinterpret_cast<uintptr_t>(raw) + 127) & ~uintptr_t(127));
    s = moe_rows_scratch{T, H, F, K, E, raw,
                         reinterpret_cast<float *>(base + ox), reinterpret_cast<float *>(base + oxs),
                         reinterpret_cast<float *>(base + oxu), reinterpret_cast<float *>(base + ol),
                         reinterpret_cast<int16_t *>(base + oxc), reinterpret_cast<int16_t *>(base + oac),
                         reinterpret_cast<float *>(base + oa), reinterpret_cast<float *>(base + oas),
                         reinterpret_cast<float *>(base + oau), reinterpret_cast<int32_t *>(base + ose),
                         reinterpret_cast<int32_t *>(base + oes), reinterpret_cast<int32_t *>(base + oel),
                         reinterpret_cast<float *>(base + osw), reinterpret_cast<float *>(base + osh),
                         reinterpret_cast<float *>(base + ogt), reinterpret_cast<float *>(base + osr),
                         reinterpret_cast<moe_rows_task *>(base + otk)};
    return true;
}

// Router logits of rows [first, last) in groups of up to 8 rows: each group streams the router through the
// part's VTCM slot once; every (row, expert) dot is routed_experts_token's (four interleaved accumulators).
struct moe_rows_router_job {
    const float *w;
    int64_t rows, h, experts;
    unsigned char *vtcm;
};
inline void moe_rows_router_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_rows_router_job *>(opaque);
    moe_rows_scratch &s = g_moe_rows;
    const int64_t first_row = job.rows * part / parts, last_row = job.rows * (part + 1) / parts;
    int64_t rows_per_chunk = int64_t(q8_0_slot_bytes / 3) / (job.h * 4);
    if (rows_per_chunk < 1) __builtin_trap();
    if (rows_per_chunk > 8) rows_per_chunk = 8;
    const unsigned chunk_bytes = unsigned(rows_per_chunk * job.h * 4);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    const int64_t chunks = (job.experts + rows_per_chunk - 1) / rows_per_chunk;
    auto rows_of = [&](int64_t c) { return (c + 1) * rows_per_chunk <= job.experts ? rows_per_chunk : job.experts - c * rows_per_chunk; };
    for (int64_t g0 = first_row; g0 < last_row; g0 += 8) {
        const int64_t g1 = g0 + 8 < last_row ? g0 + 8 : last_row;
        udma_descriptor *pending[3] = {};
        for (int i = 0; i < 3 && i < chunks; ++i)
            pending[i] = udma_push(ring, job.w + i * rows_per_chunk * job.h, slots + i * chunk_bytes,
                                   unsigned(rows_of(i) * job.h * 4));
        for (int64_t c = 0; c < chunks; ++c) {
            const int b = int(c % 3);
            udma_wait(pending[b]);
            for (int64_t r = 0; r < rows_of(c); ++r) {
                const HVX_Vector *w = reinterpret_cast<const HVX_Vector *>(slots + b * chunk_bytes + r * job.h * 4);
                for (int64_t t = g0; t < g1; ++t) {
                    const HVX_Vector *x = reinterpret_cast<const HVX_Vector *>(s.x + t * job.h);
                    HVX_Vector acc[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                    for (int64_t i = 0; i < job.h / 32; i += 4)
                        for (int j = 0; j < 4; ++j) acc[j] = Q6_Vsf_vadd_VsfVsf(acc[j], Q6_Vsf_vmpy_VsfVsf(w[i + j], x[i + j]));
                    s.logits[t * job.experts + c * rows_per_chunk + r] =
                        hvx_sum_sf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(acc[0], acc[1]), Q6_Vsf_vadd_VsfVsf(acc[2], acc[3])));
                }
            }
            if (c + 3 < chunks)
                pending[b] = udma_push(ring, job.w + (c + 3) * rows_per_chunk * job.h, slots + b * chunk_bytes,
                                       unsigned(rows_of(c + 3) * job.h * 4));
        }
    }
}


template <kq_encoding Fg, kq_encoding Fd, bool I8> struct moe_rows_job {
    const moe_rows_task *tasks;
    const int64_t *bounds;  // part p takes tasks [bounds[p], bounds[p + 1])
    int64_t h, f, k;
    unsigned char *vtcm;
    bool down;
    float *const *out_rows;
};

// Panels of this part: each DMA'd whole into the part's VTCM slot (up to three in flight). A gate panel's
// values wait in the part's gate_tmp for the up panel that follows it, which writes silu(gate) * up; a down
// panel adds weight * value into the rows' outputs (the part owns those 32 columns of every row).
template <kq_encoding Fg, kq_encoding Fd, bool I8> inline void moe_rows_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_rows_job<Fg, Fd, I8> *>(opaque);
    moe_rows_scratch &s = g_moe_rows;
    const int64_t first = job.bounds[part], last = job.bounds[part + 1];
    if (first >= last) return;
    const int64_t units = job.down ? job.f / kq_unit_k<Fd>() : job.h / kq_unit_k<Fg>();
    const unsigned panel_bytes = unsigned(units * (job.down ? kq_format<Fd>::unit_bytes : kq_format<Fg>::unit_bytes));
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    int in_flight = int(q8_0_slot_bytes / panel_bytes);
    if (in_flight > 3) in_flight = 3;
    if (in_flight < 1) __builtin_trap();
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[3] = {};
    for (int i = 0; i < in_flight && first + i < last; ++i)
        pending[i] = udma_push(ring, job.tasks[first + i].w, slots + i * panel_bytes, panel_bytes);
    float *const gate_tmp = s.gate_tmp + int64_t(part) * s.rows * 32;
    for (int64_t t = first; t < last; ++t) {
        const int b = int((t - first) % in_flight);
        udma_wait(pending[b]);
        const moe_rows_task &task = job.tasks[t];
        const unsigned char *panel = slots + b * panel_bytes;
        const int32_t *slot = s.expert_slots + s.expert_start[task.expert];
        const int64_t n = s.expert_start[task.expert + 1] - s.expert_start[task.expert];
        // Gate and up panels alternate (gate first) in a gate/up list.
        const bool is_up = !job.down && (t - first) % 2 == 1;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t sl = slot[i], row = sl / job.k;
            HVX_Vector acc = Q6_V_vzero();
            if (job.down) {
                const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(s.act_codes + sl * job.f),
                                       s.act_scales + sl * (job.f / 32), s.act_sums + sl * (job.f / 32), nullptr, nullptr};
                for (int64_t u = 0; u < units; ++u)
                    acc = moe_dot<Fd, I8>(mj, panel + u * kq_format<Fd>::unit_bytes, u, acc);
                HVX_UVector *o = reinterpret_cast<HVX_UVector *>(job.out_rows[row] + int64_t(task.panel) * 32);
                *o = Q6_Vsf_vadd_VsfVsf(*o, Q6_Vsf_vmpy_VsfVsf(hvx_splat_sf(s.slot_weight[sl]), acc));
            } else {
                const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(s.x_codes + row * job.h),
                                       s.x_scales + row * (job.h / 32), s.x_sums + row * (job.h / 32), nullptr, nullptr};
                for (int64_t u = 0; u < units; ++u)
                    acc = moe_dot<Fg, I8>(mj, panel + u * kq_format<Fg>::unit_bytes, u, acc);
                if (!is_up) {
                    reinterpret_cast<HVX_Vector *>(gate_tmp)[i] = acc;
                } else {
                    HVX_Vector g[1] = {reinterpret_cast<const HVX_Vector *>(gate_tmp)[i]}, v[1];
                    hvx_sigmoid_gate_n(v, g, g);  // g * sigmoid(g)
                    *reinterpret_cast<HVX_Vector *>(s.act + sl * job.f + int64_t(task.panel) * 32) = Q6_Vsf_vmpy_VsfVsf(v[0], acc);
                }
            }
        }
        if (t + in_flight < last)
            pending[b] = udma_push(ring, job.tasks[t + in_flight].w, slots + b * panel_bytes, panel_bytes);
    }
}

// Selection of one row's experts from its logits: routed_experts_token's softmax, top-k and renormalization.
inline void moe_select(const float *logits, int64_t E, int K, bool normalize, int *ids, float *weights) {
    float m = logits[0];
    for (int64_t e = 1; e < E; ++e) m = logits[e] > m ? logits[e] : m;
    float probs[moe_max_experts], total = 0.0f;
    for (int64_t e = 0; e < E; ++e) { probs[e] = expf(logits[e] - m); total += probs[e]; }
    for (int64_t e = 0; e < E; ++e) probs[e] /= total;
    float wsum = 0.0f;
    bool taken[moe_max_experts] = {};
    for (int k = 0; k < K; ++k) {
        int best = -1;
        for (int64_t e = 0; e < E; ++e)
            if (!taken[e] && (best < 0 || probs[e] > probs[best])) best = int(e);
        taken[best] = true;
        ids[k] = best;
        weights[k] = probs[best];
        wsum += probs[best];
    }
    if (normalize)
        for (int k = 0; k < K; ++k) weights[k] /= wsum;
}

// T token rows, after moe_rows_reserve: the caller has written the rows' FP32 values to g_moe_rows.x and their
// shared-expert outputs to g_moe_rows.shared (T x H each); out_rows: the T result rows.
template <kq_encoding Fg, kq_encoding Fu, kq_encoding Fd, bool I8 = false>
inline void routed_experts_rows(int64_t T, const float *router, const unsigned char *gate_stack,
                                const unsigned char *up_stack, const unsigned char *down_stack,
                                const float *shared_gate, float *const *out_rows, int64_t H, int64_t E, int64_t F,
                                int K, bool normalize) {
    static_assert(Fg == Fu, "gate and up share one panel list");
    moe_rows_scratch &s = g_moe_rows;
#if defined(FTT_MOE_ABLATE_SKIP)  // measurement builds only: the layer without its routed experts
    for (int64_t t = 0; t < T; ++t) memcpy(out_rows[t], s.shared + t * H, size_t(H) * 4);
    return;
#endif
    if (H > moe_max_hidden || H % 128 || F > moe_max_ff || F % 64 || K > moe_max_top_k || E > moe_max_experts || T > s.rows)
        __builtin_trap();
    const int64_t gu_row = kq_row_bytes<Fg>(H), down_row = kq_row_bytes<Fd>(F);
    if (!moe_prepare<Fg, I8>(gate_stack, E * F, H) || !moe_prepare<Fu, I8>(up_stack, E * F, H) || !moe_prepare<Fd, I8>(down_stack, E * H, F))
        __builtin_trap();
    unsigned char *const vtcm = q8_0_vtcm();
    if (!vtcm) __builtin_trap();
    // Router logits of every row, then the rows' quantized activations, in parallel.
    moe_rows_router_job rj{router, T, H, E, vtcm};
    parallel_parts(moe_rows_router_part, &rj);
    struct rows_job { int64_t t, h; const float *shared_gate; } qj{T, H, shared_gate};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const rows_job *>(opaque);
        moe_rows_scratch &s = g_moe_rows;
        for (int64_t t = j.t * part / parts; t < j.t * (part + 1) / parts; ++t) {
            moe_quantize_for<Fg, I8>(s.x + t * j.h, j.h, s.x_codes + t * j.h, s.x_scales + t * (j.h / 32), s.x_sums + t * (j.h / 32));
            const HVX_Vector *xv = reinterpret_cast<const HVX_Vector *>(s.x + t * j.h);
            HVX_Vector g = Q6_V_vzero();
            for (int64_t i = 0; i < j.h / 32; ++i)
                g = Q6_Vsf_vadd_VsfVsf(g, Q6_Vsf_vmpy_VsfVsf(reinterpret_cast<const HVX_UVector *>(j.shared_gate)[i], xv[i]));
            s.shared_weight[t] = 1.0f / (1.0f + expf(-hvx_sum_sf(g)));
        }
    }, &qj);
    // Selection per row; the slots (row * K + k) grouped by expert (counting sort, rows ascending).
    for (int64_t e = 0; e <= E; ++e) s.expert_start[e] = 0;
    for (int64_t t = 0; t < T; ++t) {
        int ids[moe_max_top_k];
        float weights[moe_max_top_k];
        moe_select(s.logits + t * E, E, K, normalize, ids, weights);
        for (int k = 0; k < K; ++k) {
            s.slot_expert[t * K + k] = ids[k];
            s.slot_weight[t * K + k] = weights[k];
            ++s.expert_start[ids[k] + 1];
        }
    }
    for (int64_t e = 0; e < E; ++e) s.expert_start[e + 1] += s.expert_start[e];
    {
        int32_t fill[moe_max_experts];
        for (int64_t e = 0; e < E; ++e) fill[e] = s.expert_start[e];
        for (int64_t sl = 0; sl < T * K; ++sl) s.expert_slots[fill[s.slot_expert[sl]]++] = int32_t(sl);
    }
    // Gate/up panel list (gate then up of each panel), split over the parts by rows reduced, pairs kept whole.
    moe_rows_task *const tasks = s.tasks;
    int64_t bounds[pool_parts + 1];
    int64_t n = 0, work = 0;
    for (int64_t e = 0; e < E; ++e) {
        const int64_t rows = s.expert_start[e + 1] - s.expert_start[e];
        if (!rows) continue;
        for (int64_t p = 0; p < F / 32; ++p) {
            const int64_t row = e * F + p * 32;
            tasks[n++] = moe_rows_task{gate_stack + row * gu_row, int32_t(e), int32_t(p)};
            tasks[n++] = moe_rows_task{up_stack + row * gu_row, int32_t(e), int32_t(p)};
            work += 2 * (rows + 4);  // the reductions and a panel's DMA
        }
    }
    {
        int64_t done = 0, at = 0;
        bounds[0] = 0;
        for (unsigned part = 1; part < pool_parts; ++part) {
            const int64_t target = work * part / pool_parts;
            while (at < n && done < target) {
                done += 2 * (s.expert_start[tasks[at].expert + 1] - s.expert_start[tasks[at].expert] + 4);
                at += 2;
            }
            bounds[part] = at;
        }
        bounds[pool_parts] = n;
    }
    moe_rows_job<Fg, Fd, I8> gj{tasks, bounds, H, F, K, vtcm, false, out_rows};
    parallel_parts(moe_rows_part<Fg, Fd, I8>, &gj);
    // Quantized activations per slot; each row's output starts as its gated shared expert.
    struct act_job { int64_t slots, f, t, h; float *const *out; } aj{T * K, F, T, H, out_rows};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const act_job *>(opaque);
        moe_rows_scratch &s = g_moe_rows;
        for (int64_t sl = j.slots * part / parts; sl < j.slots * (part + 1) / parts; ++sl)
            moe_quantize_for<Fd, I8>(s.act + sl * j.f, j.f, s.act_codes + sl * j.f, s.act_scales + sl * (j.f / 32), s.act_sums + sl * (j.f / 32));
        for (int64_t t = j.t * part / parts; t < j.t * (part + 1) / parts; ++t) {
            const HVX_Vector ws = hvx_splat_sf(s.shared_weight[t]);
            for (int64_t i = 0; i < j.h; i += 32)
                *reinterpret_cast<HVX_UVector *>(j.out[t] + i) =
                    Q6_Vsf_vmpy_VsfVsf(ws, *reinterpret_cast<const HVX_Vector *>(s.shared + t * j.h + i));
        }
    }, &aj);
    // Down panels by output column: part p owns columns [H * p / parts, ...) of every row.
    n = 0;
    bounds[0] = 0;
    for (unsigned part = 0; part < pool_parts; ++part) {
        for (int64_t p = (H / 32) * part / pool_parts; p < (H / 32) * (part + 1) / pool_parts; ++p)
            for (int64_t e = 0; e < E; ++e)
                if (s.expert_start[e + 1] > s.expert_start[e])
                    tasks[n++] = moe_rows_task{down_stack + (e * H + p * 32) * down_row, int32_t(e), int32_t(p)};
        bounds[part + 1] = n;
    }
    moe_rows_job<Fg, Fd, I8> dj{tasks, bounds, H, F, K, vtcm, true, out_rows};
    parallel_parts(moe_rows_part<Fg, Fd, I8>, &dj);
}

}  // namespace hexagon
}  // namespace ftt
