/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// Paged-attention partials of a prefill chunk on HMX (Hexagon v73): flash
// attention over the paged FP16 cache for every query row of the call, the
// I8 experiment kernel (q35_attn_hmx.c) in FlagMega's buffers.
//
// Per KV head and group of 32 tokens, the rows R = 4 t + h are the group's
// tokens times the KV head's query heads (HeadsPerKv = 4). Per block of 256
// keys: S = Q K^T on HMX (FP16 operands and accumulator), the online softmax
// in FP32 on HVX (causal: row t sees the keys up to position + t), P back in
// FP16 and O = diag(correction) O + P V on HMX, O kept in FP32. The result is
// paged_attention_partial's state of the whole context (one context shard):
//   max = max_t s_t,  sum = sum_t exp(s_t - max),  acc = sum_t exp(s_t - max) v_t
// with s_t = (q . k_t) * scale.
//
// The cache is FlagMega's paged layout (a token's head row of HeadDim FP16
// values contiguous); the blocks are rearranged into HMX tiles as they are
// staged into VTCM:
//   K weight tile (j, d): element (p, c, r) = key 32 j + c, dimension 32 d + 2 p + r
//   V weight tile (j, n): element (p, c, r) = key 32 j + 2 p + r, dimension 32 n + c
// Tiles are 32 x 32 FP16 (2048 bytes); element (pair p, column c, parity r) at
// half (p * 32 + c) * 2 + r; an activation tile holds rows 2 p + r, columns c.
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/gdn_chunk_hmx.h>

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX)

namespace attention_prefill {

constexpr unsigned ROWS = 128, GROUP = 32, BC = 256, NKT = BC / 32, HEADS_PER_KV = 4;
constexpr uint32_t TILE = hmx_tile_bytes;
using gdn_chunk::mm;
using gdn_chunk::transpose32;

inline float lane0(HVX_Vector v) {
    const int32_t b = Q6_R_vextract_VR(v, 0);
    float x;
    memcpy(&x, &b, 4);
    return x;
}
inline HVX_Vector hmax(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, s));
    return v;
}
inline HVX_Vector hsum(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, s));
    return v;
}

// Keys [first, first + 32 * tiles) of one KV head into K tiles kdst[j][HeadDim / 32]
// and V tiles vdst[HeadDim / 32][NKT] (rows past `limit` are copied as they are:
// the softmax masks them).
template <int HeadDim, class KeyRow>
inline void stage_block(KeyRow key_row, int64_t value_offset, int64_t first, unsigned tiles, uint8_t *kdst,
                        uint8_t *vdst) {
    constexpr unsigned DT = HeadDim / 32;
    for (unsigned j = 0; j < tiles; ++j) {
        const _Float16 *rows[32];
        for (unsigned c = 0; c < 32; ++c) rows[c] = key_row(first + 32 * j + c);
        for (unsigned m = 0; m < DT / 2; ++m) {  // 64 dimensions: tiles 2m and 2m + 1
            HVX_Vector r[32];
            for (unsigned c = 0; c < 32; ++c) r[c] = *reinterpret_cast<const HVX_UVector *>(rows[c] + 64 * m);
            transpose32(r);  // r[i] = dimension pair i (dimensions 64m + 2i, + 1) over the 32 keys
            HVX_Vector *k0 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m) * TILE);
            HVX_Vector *k1 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m + 1) * TILE);
            for (unsigned p = 0; p < 16; ++p) { k0[p] = r[p]; k1[p] = r[16 + p]; }
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m) * NKT + j) * TILE);
            HVX_Vector *v1 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m + 1) * NKT + j) * TILE);
            for (unsigned p = 0; p < 16; ++p) {
                const HVX_Vector a = *reinterpret_cast<const HVX_UVector *>(rows[2 * p] + value_offset + 64 * m);
                const HVX_Vector b = *reinterpret_cast<const HVX_UVector *>(rows[2 * p + 1] + value_offset + 64 * m);
                const HVX_VectorPair w = Q6_W_vshuff_VVR(b, a, -2);  // halves a0 b0 a1 b1 ...
                v0[p] = Q6_V_lo_W(w);
                v1[p] = Q6_V_hi_W(w);
            }
        }
    }
}

}  // namespace attention_prefill

// The partials of `tokens` (a multiple of 32) query rows at positions
// position .. position + tokens - 1 of a chunk; state s = token * q_heads + head.
// query_at(s), acc_at(s): HeadDim contiguous FP32 values; max_at(s), sum_at(s):
// one FP32 value; key_row(kv_head, token): the paged cache's key row (its value
// row at + value_offset). Returns false when the geometry or VTCM does not fit.
template <int HeadDim, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx(QueryAt query_at, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                  int64_t value_offset, int64_t position, int64_t tokens, int64_t q_heads,
                                  int64_t kv_heads, float scale) {
    using namespace attention_prefill;
    constexpr unsigned DT = HeadDim / 32;
    if (HeadDim % 64 || tokens % GROUP || q_heads != kv_heads * HEADS_PER_KV) return false;
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    // [accumulator][config][Q 4 x DT][K NKT x DT][V DT x NKT][S 4 x NKT][O FP32][m, l, correction]
    const uint32_t q_off = TILE + config, k_off = q_off + 4 * DT * TILE, v_off = k_off + NKT * DT * TILE;
    const uint32_t s_off = v_off + DT * NKT * TILE, o_off = s_off + 4 * NKT * TILE;
    const uint32_t m_off = o_off + 4 * DT * 32 * 128, end = m_off + 3 * ROWS * 128;
    if (end > hmx_vtcm_bytes) return false;
    uint8_t *base = hmx_acquire();
    if (!base) __builtin_trap();  // a configuration error, not a slow path
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (!hmx_lock()) __builtin_trap();
    uint8_t *qtile = base + q_off, *kbuf = base + k_off, *vbuf = base + v_off, *stile = base + s_off;
    HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base + o_off);  // [4 r][DT n][32 rows]
    HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(base + m_off), *lv = mv + ROWS, *cv = lv + ROWS;
    const uint32_t cfg = TILE;
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
    const int64_t kvlen = position + tokens;
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b), vscale = hvx_f32(scale),
                     minus = hvx_f32(-1e30f), floor_arg = hvx_f32(-87.0f);
    for (int64_t kh = 0; kh < kv_heads; ++kh) {
        auto row_of = [&](int64_t token) { return key_row(kh, token); };
        for (int64_t t0 = 0; t0 < tokens; t0 += GROUP) {
            // Q tiles: row R = 4 t + h (token t0 + t, head 4 kh + h)
            for (unsigned r = 0; r < 4; ++r)
                for (unsigned d = 0; d < DT; ++d) {
                    HVX_Vector *tile = reinterpret_cast<HVX_Vector *>(qtile + (r * DT + d) * TILE);
                    for (unsigned p = 0; p < 16; ++p) {
                        const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                        const float *x0 = query_at((t0 + R0 / 4) * q_heads + kh * 4 + R0 % 4) + d * 32;
                        const float *x1 = query_at((t0 + R1 / 4) * q_heads + kh * 4 + R1 % 4) + d * 32;
                        tile[p] = Q6_Vhf_vcvt_VsfVsf(*reinterpret_cast<const HVX_UVector *>(x0),
                                                     *reinterpret_cast<const HVX_UVector *>(x1));
                    }
                }
            for (unsigned i = 0; i < 4 * DT * 32; ++i) o[i] = Q6_V_vzero();
            for (unsigned i = 0; i < ROWS; ++i) { mv[i] = minus; lv[i] = Q6_V_vzero(); }
            int64_t hi = position + t0 + GROUP;  // keys the group's last token sees, exclusive
            if (hi > kvlen) hi = kvlen;
            for (int64_t kb = 0; kb < hi; kb += BC) {
                const unsigned nk = unsigned((hi - kb + 31) / 32 < NKT ? (hi - kb + 31) / 32 : NKT);
                stage_block<HeadDim>(row_of, value_offset, kb, nk, kbuf, vbuf);
                // S = Q K^T
                for (unsigned r = 0; r < 4; ++r)
                    for (unsigned j = 0; j < nk; ++j) {
                        hexkl_micro_hmx_acc_clear_f16();
                        mm(qtile + r * DT * TILE, kbuf + j * DT * TILE, DT);
                        if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(s_off + (r * NKT + j) * TILE)))
                            __builtin_trap();
                    }
                // online softmax per row; P back into the S tiles (FP16)
                for (unsigned r = 0; r < 4; ++r)
                    for (unsigned q = 0; q < 16; ++q) {
                        HVX_Vector x[2][NKT];
                        for (unsigned j = 0; j < nk; ++j) {
                            const HVX_VectorPair w =
                                Q6_Wsf_vcvt_Vhf(reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q]);
                            x[0][j] = Q6_V_lo_W(w);
                            x[1][j] = Q6_V_hi_W(w);
                        }
                        for (unsigned par = 0; par < 2; ++par) {
                            const unsigned R = r * 32 + 2 * q + par;
                            int64_t lim = position + t0 + R / 4;  // last visible key
                            if (lim > kvlen - 1) lim = kvlen - 1;
                            HVX_Vector mx = minus;
                            for (unsigned j = 0; j < nk; ++j) {
                                const int rel = int(lim - (kb + 32 * j));  // lanes above rel are masked
                                HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], vscale);
                                v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(rel)), minus, v);
                                x[par][j] = v;
                                mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                            }
                            const HVX_Vector mold = mv[R], mnew = Q6_Vsf_vmax_VsfVsf(mold, hmax(mx));
                            HVX_Vector s = Q6_V_vzero();
                            for (unsigned j = 0; j < nk; ++j) {
                                x[par][j] = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[par][j], mnew), floor_arg));
                                s = Q6_Vsf_vadd_VsfVsf(s, x[par][j]);
                            }
                            const HVX_Vector c = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(mold, mnew), floor_arg));
                            cv[R] = c;
                            mv[R] = mnew;
                            lv[R] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[R], c), hsum(s));
                        }
                        for (unsigned j = 0; j < nk; ++j)
                            reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] =
                                Q6_Vhf_vcvt_VsfVsf(x[0][j], x[1][j]);
                    }
                // O = diag(c) O + P V
                for (unsigned r = 0; r < 4; ++r)
                    for (unsigned n = 0; n < DT; ++n) {
                        hexkl_micro_hmx_acc_clear_f16();
                        mm(stile + r * NKT * TILE, vbuf + n * NKT * TILE, nk);
                        if (hexkl_micro_hmx_acc_read_f16(base, cfg, 0)) __builtin_trap();
                        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(base);
                        HVX_Vector *oo = o + (r * DT + n) * 32;
                        for (unsigned q = 0; q < 16; ++q) {
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                            const unsigned R = r * 32 + 2 * q;
                            oo[2 * q] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q], cv[R]), Q6_V_lo_W(w));
                            oo[2 * q + 1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q + 1], cv[R + 1]), Q6_V_hi_W(w));
                        }
                    }
            }
            // The partial state of every row of the group.
            for (unsigned r = 0; r < 4; ++r)
                for (unsigned q = 0; q < 32; ++q) {
                    const unsigned R = r * 32 + q;
                    const int64_t state = (t0 + R / 4) * q_heads + kh * 4 + R % 4;
                    *max_at(state) = lane0(mv[R]);
                    *sum_at(state) = lane0(lv[R]);
                    float *acc = acc_at(state);
                    for (unsigned n = 0; n < DT; ++n)
                        *reinterpret_cast<HVX_UVector *>(acc + 32 * n) = o[(r * DT + n) * 32 + q];
                }
        }
    }
    hmx_unlock();
    if (hvx_locked) qurt_hvx_unlock();
    hmx_release();
    return true;
}

#else

template <int HeadDim, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx(QueryAt, MaxAt, SumAt, AccAt, KeyRow, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  float) { return false; }

#endif

}  // namespace hexagon
}  // namespace ftt
