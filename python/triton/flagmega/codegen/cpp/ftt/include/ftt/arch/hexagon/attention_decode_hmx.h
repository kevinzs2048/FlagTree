/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// Paged-attention decode partials of one token on HMX (Hexagon v73), for long contexts: per KV head, the G query
// heads that share it are the rows of small matrix products over the context, in chunks of CH keys:
//   S^T = K Q^T            K rows as HMX activation tiles (rows interleaved in pairs, no transpose), Q^T as weights
//   rows = transpose(S^T)  FP32 per-head score rows on HVX, then the online softmax in FP32
//   O_chunk = P V          P (FP16) as activation tiles, V rows as weight tiles
//   O = corr O + O_chunk   in FP32
// The result is paged_attention_partial's state of the whole context (one context shard):
//   max = max_t s_t,  sum = sum_t exp(s_t - max),  acc = sum_t exp(s_t - max) v_t,  s_t = (q . k_t) * scale.
// Q, P and the HMX accumulators are FP16 (as the prefill path); scores, softmax and O are FP32.
//
// Per chunk: the pool stages the next chunk's K/V rows into VTCM by 2D UDMA and interleaves them into tiles, and
// transposes this chunk's S^T tiles; the calling thread runs the HMX products with the pool idle (no HVX work of the
// workers under the HMX lock).
#include <ftt/arch/hexagon/attention_hvx.h>
#include <ftt/arch/hexagon/attention_prefill_hmx.h>

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX)

namespace attention_decode {

constexpr unsigned CH = 256, NG = CH / 32, MAX_GROUP = 32, DEPTH = 3;
constexpr uint32_t TILE = hmx_tile_bytes;

struct layout {
    uint32_t qt, kbuf, kslot, vbuf, vslot, sbuf, pbuf, obuf, rows, ostate, mstate, stage, stage_part, end;
    layout(unsigned head_dim, unsigned kv_heads, unsigned group) {
        const unsigned dt = head_dim / 32;
        qt = 0;                                         // [kv][dt] Q^T weight tiles
        kbuf = qt + kv_heads * dt * TILE;               // [slot][kv][NG][dt] K activation tiles
        kslot = kv_heads * NG * dt * TILE;
        vbuf = kbuf + 2 * kslot;                        // [slot][kv][dt][NG] V weight tiles
        vslot = kv_heads * dt * NG * TILE;
        sbuf = vbuf + 2 * vslot;                        // [kv][NG] S^T tiles
        pbuf = sbuf + kv_heads * NG * TILE;             // [kv][NG] P activation tiles
        obuf = pbuf + kv_heads * NG * TILE;             // [kv][dt] O_chunk tiles
        rows = obuf + kv_heads * dt * TILE;             // [kv][group][CH] FP32 score rows
        ostate = rows + kv_heads * group * CH * 4;      // [kv][group][head_dim] FP32 O
        mstate = ostate + kv_heads * group * head_dim * 4;  // 3 x [kv][group] vectors: m, l, corr
        stage = mstate + 3 * kv_heads * group * 128;    // per pool part: DEPTH x (32 K rows, 32 V rows)
        stage_part = DEPTH * 2 * 32 * head_dim * 2;
        end = stage + pool_parts * stage_part;
    }
};

template <int HeadDim, class KeyRow> struct job {
    KeyRow key_row;  // key_row(kv_head, token): the key row (its value row at + value_offset)
    int64_t value_offset, length;
    unsigned kv_heads, group;
    float scale;
    uint8_t *work;
    const layout *l;
    int64_t chunk, chunks;
};

// Per pool part: UDMA transfers of the next chunk's first items issued at the end of the previous staging, so they
// run while the HMX products and the softmax do (chunk1: their chunk + 1, 0 none). Trivial and zero-initialized: the
// DSP library has no C++ runtime for guarded dynamic initialization.
struct pending {
    int64_t chunk1;
    unsigned issued;
    udma_descriptor *dk[DEPTH], *dv[DEPTH];
};
alignas(128) inline pending g_pending[pool_parts];

// Keys [CH c, CH (c + 1)) of every KV head into tile slot c % 2: per item (KV head, group of 32 keys) the K and V rows
// copied to the part's VTCM stage by UDMA (DEPTH items in flight), rows past the context zeroed, then each pair of
// rows interleaved into the tiles (element (p, col, r) of a tile: row 2 p + r, column col). Then the first items of
// chunk `prefetch` (if any) issued.
template <int HeadDim, class KeyRow>
inline void stage_chunk(const job<HeadDim, KeyRow> &j, int64_t c, int64_t prefetch, unsigned part, unsigned parts) {
    namespace ap = attention_prefill;
    constexpr unsigned V = HeadDim / 64, DT = HeadDim / 32, row_bytes = HeadDim * 2, item_bytes = 2 * 32 * row_bytes;
    const layout &L = *j.l;
    const unsigned items = j.kv_heads * NG, first = items * part / parts, last = items * (part + 1) / parts;
    uint8_t *stage = j.work + L.stage + part * L.stage_part;
    ap::attn_stage_ring &ring = ap::g_attn_rings[part];
    pending &pend = g_pending[part];
    auto issue = [&](int64_t chunk, unsigned it) {
        const unsigned kv = it / NG, g = it % NG;
        const auto *r0 = reinterpret_cast<const char *>(j.key_row(kv, chunk * CH + 32 * g));
        const int64_t stride = reinterpret_cast<const char *>(j.key_row(kv, chunk * CH + 32 * g + 1)) - r0;
        uint8_t *buf = stage + ((it - first) % DEPTH) * item_bytes;
        pend.dk[(it - first) % DEPTH] = ap::attn_stage_rows(ring, r0, buf, row_bytes, unsigned(stride));
        pend.dv[(it - first) % DEPTH] = ap::attn_stage_rows(ring, r0 + j.value_offset * 2, buf + 32 * row_bytes, row_bytes, unsigned(stride));
    };
    const unsigned slot = unsigned(c % 2);
    const int64_t c0 = c * CH;
    unsigned issued = pend.chunk1 == c + 1 ? pend.issued : 0;
    for (unsigned it = first + issued; it < last && it < first + DEPTH; ++it, ++issued) issue(c, it);
    pend.chunk1 = 0;
    for (unsigned it = first; it < last; ++it) {
        const unsigned kv = it / NG, g = it % NG;
        const int64_t t0 = c0 + 32 * g;
        udma_wait(pend.dk[(it - first) % DEPTH]);
        udma_wait(pend.dv[(it - first) % DEPTH]);
        uint8_t *buf = stage + ((it - first) % DEPTH) * item_bytes;
        if (t0 + 32 > j.length)  // rows past the context (another block's or stale rows): zero, no NaN in the products
            for (int64_t t = t0 > j.length ? 0 : j.length - t0; t < 32; ++t)
                for (unsigned m = 0; m < V; ++m) {
                    reinterpret_cast<HVX_Vector *>(buf + t * row_bytes)[m] = Q6_V_vzero();
                    reinterpret_cast<HVX_Vector *>(buf + (32 + t) * row_bytes)[m] = Q6_V_vzero();
                }
        uint8_t *kd = j.work + L.kbuf + slot * L.kslot + (kv * NG + g) * DT * TILE;
        uint8_t *vd = j.work + L.vbuf + slot * L.vslot + kv * DT * NG * TILE;
        const HVX_Vector *kr = reinterpret_cast<const HVX_Vector *>(buf), *vr = reinterpret_cast<const HVX_Vector *>(buf + 32 * row_bytes);
        for (unsigned p = 0; p < 16; ++p)
            for (unsigned m = 0; m < V; ++m) {
                const HVX_VectorPair wk = Q6_W_vshuff_VVR(kr[(2 * p + 1) * V + m], kr[2 * p * V + m], -2);
                const HVX_VectorPair wv = Q6_W_vshuff_VVR(vr[(2 * p + 1) * V + m], vr[2 * p * V + m], -2);
                reinterpret_cast<HVX_Vector *>(kd + (2 * m) * TILE)[p] = Q6_V_lo_W(wk);
                reinterpret_cast<HVX_Vector *>(kd + (2 * m + 1) * TILE)[p] = Q6_V_hi_W(wk);
                reinterpret_cast<HVX_Vector *>(vd + ((2 * m) * NG + g) * TILE)[p] = Q6_V_lo_W(wv);
                reinterpret_cast<HVX_Vector *>(vd + ((2 * m + 1) * NG + g) * TILE)[p] = Q6_V_hi_W(wv);
            }
        if (it + DEPTH < last) issue(c, it + DEPTH);
    }
    if (prefetch >= 0) {  // the next chunk's first items, in flight until its staging
        unsigned n = 0;
        for (unsigned it = first; it < last && it < first + DEPTH; ++it, ++n) issue(prefetch, it);
        pend.chunk1 = prefetch + 1;
        pend.issued = n;
    }
}

// Pool phase A: stage chunk + 1; the FP32 score rows of chunk (its S^T tiles transposed).
template <int HeadDim, class KeyRow> inline void phase_a(void *opaque, unsigned part, unsigned parts) {
    const auto &j = *static_cast<const job<HeadDim, KeyRow> *>(opaque);
    const layout &L = *j.l;
    if (j.chunk + 1 < j.chunks) stage_chunk<HeadDim>(j, j.chunk + 1, j.chunk + 2 < j.chunks ? j.chunk + 2 : -1, part, parts);
    if (j.chunk < 0) return;
    const unsigned items = j.kv_heads * NG;
    for (unsigned it = items * part / parts; it < items * (part + 1) / parts; ++it) {
        const unsigned kv = it / NG, g = it % NG;
        if (int64_t(j.chunk) * CH + 32 * g >= j.length) continue;
        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(j.work + L.sbuf + (kv * NG + g) * TILE);
        HVX_Vector r[32];
        for (unsigned p = 0; p < 16; ++p) {
            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[p]);
            r[2 * p] = Q6_V_lo_W(w);
            r[2 * p + 1] = Q6_V_hi_W(w);
        }
        gdn_chunk::transpose32(r);  // r[h] = query head h over the group's 32 keys
        float *rows = reinterpret_cast<float *>(j.work + L.rows) + kv * j.group * CH;
        for (unsigned h = 0; h < j.group; ++h) *reinterpret_cast<HVX_Vector *>(rows + h * CH + g * 32) = r[h];
    }
}

// Pool phase B, per (KV head, pair of query heads): the previous chunk's O update, then this chunk's online softmax
// into P tiles (rows 2 pair, 2 pair + 1).
template <int HeadDim, class KeyRow> inline void phase_b(void *opaque, unsigned part, unsigned parts) {
    const auto &j = *static_cast<const job<HeadDim, KeyRow> *>(opaque);
    constexpr unsigned DT = HeadDim / 32;
    const layout &L = *j.l;
    const unsigned pairs = (j.group + 1) / 2, items = j.kv_heads * pairs, slots = j.kv_heads * j.group;
    alignas(128) static const int32_t lane_b[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                                    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lane_b), lowest = hvx_f32(-1e30f),
                     vscale = hvx_f32(j.scale), floor_arg = hvx_f32(-87.0f);
    for (unsigned it = items * part / parts; it < items * (part + 1) / parts; ++it) {
        const unsigned kv = it / pairs, pr = it % pairs;
        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(j.work + L.mstate), *lv = mv + slots, *cv = lv + slots;
        float *ost = reinterpret_cast<float *>(j.work + L.ostate) + kv * j.group * HeadDim;
        const unsigned heads = 2 * pr + 1 < j.group ? 2 : 1;
        if (j.chunk > 0)  // O = corr O + P V of the previous chunk
            for (unsigned n = 0; n < DT; ++n) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(j.work + L.obuf + (kv * DT + n) * TILE)[pr]);
                for (unsigned r = 0; r < heads; ++r) {
                    const unsigned h = 2 * pr + r;
                    HVX_Vector *o = reinterpret_cast<HVX_Vector *>(ost + h * HeadDim + 32 * n);
                    *o = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(*o, cv[kv * j.group + h]), r ? Q6_V_hi_W(w) : Q6_V_lo_W(w));
                }
            }
        if (j.chunk >= j.chunks) continue;  // the final update only
        const int64_t valid = j.length - j.chunk * CH < int64_t(CH) ? j.length - j.chunk * CH : CH;
        const unsigned ng = unsigned((valid + 31) / 32);
        const float *rows = reinterpret_cast<const float *>(j.work + L.rows) + kv * j.group * CH;
        HVX_Vector *ptile = reinterpret_cast<HVX_Vector *>(j.work + L.pbuf + kv * NG * TILE);
        HVX_Vector prob[2][NG];
        for (unsigned r = 0; r < 2; ++r) {
            if (r >= heads) {
                for (unsigned g = 0; g < NG; ++g) prob[r][g] = Q6_V_vzero();
                continue;
            }
            const unsigned h = 2 * pr + r, slot = kv * j.group + h;
            HVX_Vector x[NG], mx = lowest;
            for (unsigned g = 0; g < ng; ++g) {
                HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(rows + h * CH + g * 32), vscale);
                const int64_t left = valid - 32 * int64_t(g);
                if (left < 32) v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(int(left)), lanes), v, lowest);
                x[g] = v;
                mx = Q6_Vsf_vmax_VsfVsf(mx, v);
            }
            for (int b = 64; b >= 4; b >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, b));
            const HVX_Vector m_new = Q6_Vsf_vmax_VsfVsf(mv[slot], mx);
            const HVX_Vector corr = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(mv[slot], m_new), floor_arg));
            HVX_Vector sum = Q6_V_vzero();
            for (unsigned g = 0; g < NG; ++g) {
                if (g >= ng) { prob[r][g] = Q6_V_vzero(); continue; }
                HVX_Vector p = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[g], m_new), floor_arg));
                const int64_t left = valid - 32 * int64_t(g);
                if (left < 32) p = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(int(left)), lanes), p, Q6_V_vzero());
                prob[r][g] = p;
                sum = Q6_Vsf_vadd_VsfVsf(sum, p);
            }
            for (int b = 64; b >= 4; b >>= 1) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, b));
            lv[slot] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[slot], corr), sum);
            mv[slot] = m_new;
            cv[slot] = corr;
        }
        for (unsigned g = 0; g < NG; ++g) ptile[g * 16 + pr] = Q6_Vhf_vcvt_VsfVsf(prob[0][g], prob[1][g]);
    }
}

}  // namespace attention_decode

// The partials of one decode token over keys [0, length): query_row(h) the FP32 query of head h (HeadDim contiguous);
// max_at(h), sum_at(h): one FP32 value; acc_at(h): HeadDim contiguous FP32; key_row(kv_head, token): the paged
// cache's key row, its value row at + value_offset. Returns false (nothing computed) when the geometry or VTCM does
// not fit, or HMX is unavailable.
template <int HeadDim, class QueryRow, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_decode_hmx(QueryRow query_row, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                 int64_t value_offset, int64_t length, int64_t q_heads, int64_t kv_heads, float scale) {
    namespace ad = attention_decode;
    constexpr unsigned DT = HeadDim / 32;
    if (HeadDim % 64 || length < 1 || kv_heads < 1 || q_heads % kv_heads) return false;
    const unsigned group = unsigned(q_heads / kv_heads);
    if (group > ad::MAX_GROUP) return false;
    const ad::layout L(HeadDim, unsigned(kv_heads), group);
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u, cfg = ad::TILE;
    if (ad::TILE + config + L.end > hmx_vtcm_bytes) return false;
    act_handoff_drop();  // this call uses the whole VTCM
    uint8_t *base = hmx_acquire();
    if (!base) return false;
    uint8_t *work = base + ad::TILE + config;
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    // Q^T weight tiles (element (p, c, r) = query head c of the KV head, dimension 32 d + 2 p + r; columns past the
    // group zero), the P tiles' rows past the group zero, and the running state.
    for (unsigned kv = 0; kv < kv_heads; ++kv)
        for (unsigned d = 0; d < DT; ++d) {
            _Float16 *tile = reinterpret_cast<_Float16 *>(work + L.qt + (kv * DT + d) * ad::TILE);
            for (unsigned c = 0; c < 32; ++c) {
                const float *q = c < group ? query_row(kv * group + c) + 32 * d : nullptr;
                for (unsigned p = 0; p < 16; ++p)
                    for (unsigned r = 0; r < 2; ++r) tile[(p * 32 + c) * 2 + r] = q ? _Float16(q[2 * p + r]) : _Float16(0.0f);
            }
        }
    for (unsigned i = 0; i < kv_heads * ad::NG; ++i)
        for (unsigned p = (group + 1) / 2; p < 16; ++p) reinterpret_cast<HVX_Vector *>(work + L.pbuf + i * ad::TILE)[p] = Q6_V_vzero();
    for (unsigned i = 0; i < kv_heads * group * HeadDim / 32; ++i) reinterpret_cast<HVX_Vector *>(work + L.ostate)[i] = Q6_V_vzero();
    for (unsigned i = 0; i < kv_heads * group; ++i) {
        reinterpret_cast<HVX_Vector *>(work + L.mstate)[i] = hvx_f32(-1e30f);
        reinterpret_cast<HVX_Vector *>(work + L.mstate)[kv_heads * group + i] = Q6_V_vzero();
    }
    const int64_t chunks = (length + ad::CH - 1) / ad::CH;
    ad::job<HeadDim, KeyRow> j{key_row, value_offset, length, unsigned(kv_heads), group, scale, work, &L, -1, chunks};
    parallel_parts(ad::phase_a<HeadDim, KeyRow>, &j);  // stage chunk 0
    auto with_hmx = [&](auto &&body) {
        if (!hmx_lock()) __builtin_trap();
        if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
        body();
        hmx_unlock();
    };
    for (int64_t c = 0; c < chunks; ++c) {
        const unsigned slot = unsigned(c % 2);
        const int64_t valid = length - c * ad::CH < int64_t(ad::CH) ? length - c * ad::CH : ad::CH;
        const unsigned ng = unsigned((valid + 31) / 32);
        with_hmx([&] {  // S^T = K Q^T per group of 32 keys
            for (unsigned kv = 0; kv < kv_heads; ++kv)
                for (unsigned g = 0; g < ng; ++g) {
                    hexkl_micro_hmx_acc_clear_f16();
                    gdn_chunk::mm(work + L.kbuf + slot * L.kslot + (kv * ad::NG + g) * DT * ad::TILE, work + L.qt + kv * DT * ad::TILE, DT);
                    if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(work + L.sbuf + (kv * ad::NG + g) * ad::TILE - base)))
                        __builtin_trap();
                }
        });
        j.chunk = c;
        parallel_parts(ad::phase_a<HeadDim, KeyRow>, &j);  // stage c + 1, score rows of c
        parallel_parts(ad::phase_b<HeadDim, KeyRow>, &j);  // O update of c - 1, P of c
        with_hmx([&] {  // O_chunk = P V per 32 output dimensions
            for (unsigned kv = 0; kv < kv_heads; ++kv)
                for (unsigned n = 0; n < DT; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    gdn_chunk::mm(work + L.pbuf + kv * ad::NG * ad::TILE, work + L.vbuf + slot * L.vslot + (kv * DT + n) * ad::NG * ad::TILE, ng);
                    if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(work + L.obuf + (kv * DT + n) * ad::TILE - base)))
                        __builtin_trap();
                }
        });
    }
    j.chunk = chunks;
    parallel_parts(ad::phase_b<HeadDim, KeyRow>, &j);  // the last O update
    for (unsigned kv = 0; kv < kv_heads; ++kv)
        for (unsigned h = 0; h < group; ++h) {
            const unsigned slot = kv * group + h;
            const HVX_Vector *mv = reinterpret_cast<const HVX_Vector *>(work + L.mstate);
            *max_at(slot) = attention_prefill::lane0(mv[slot]);
            *sum_at(slot) = attention_prefill::lane0(mv[kv_heads * group + slot]);
            const float *o = reinterpret_cast<const float *>(work + L.ostate) + slot * HeadDim;
            float *acc = acc_at(slot);
            for (unsigned d = 0; d < HeadDim; d += 32)
                *reinterpret_cast<HVX_UVector *>(acc + d) = *reinterpret_cast<const HVX_Vector *>(o + d);
        }
    if (hvx_locked) qurt_hvx_unlock();
    hmx_release();
    return true;
}

#else

template <int HeadDim, class QueryRow, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_decode_hmx(QueryRow, MaxAt, SumAt, AccAt, KeyRow, int64_t, int64_t, int64_t, int64_t, float) {
    return false;
}

#endif

}  // namespace hexagon
}  // namespace ftt
