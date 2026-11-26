/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// Gated DeltaNet over a prefill chunk on HMX: blocks of 32 tokens in chunked
// (WY) form, the I8 kernel (q35_delta_hmx.c) in FlagMega's buffers.
//
// Per value head, with S0 its state before a block (S[i][v]: key i, value v)
// and per token t: decay d_t, beta b_t, g_t = sum_{u<=t} log d_u,
// gamma_t = exp(g_t). The per-token rule
//   delta_t = b_t (v_t - d_t S_{t-1}^T k_t), out_t = S_t^T q_t,
//   S_t = d_t S_{t-1} + k_t delta_t^T
// over a block is, with A[t][j] = b_t exp(g_t - g_j) k_t.k_j (j < t) and
// M[t][j] = exp(g_t - g_j) (j <= t):
//   E     = V - diag(gamma) K S0                (one deep product [I | -gamma K] x [V ; S0])
//   Delta = (I + A)^-1 diag(b) E                (forward substitution on HVX, product on HMX)
//   O     = diag(gamma) Q S0 + (M . Q K^T) Delta (one deep product [gamma Q | M.QK^T] x [S0 ; Delta])
//   S1    = gamma_31 S0 + K^T diag(exp(g_31 - g_j)) Delta
// HMX operands are FP16 and its accumulator is read back as FP16; the solve
// and the state update are FP32 on HVX. Every head's state stays FP32 in VTCM
// for the call (2 MB for 32 heads of 128 x 128). FlagMega's state rows are
// value rows (state[(h * value_dim + v) * key_dim + k]): they are transposed
// on the way in and out.
//
// Tiles are 32 x 32 FP16 (2048 bytes); element (pair p, column c, parity r)
// at half (p * 32 + c) * 2 + r. An activation tile holds rows 2p + r and
// columns c (as the accumulator read-back); a weight tile holds reduction
// index 2p + r and output column c. So a row-major X with pairs of rows
// interleaved is X as an activation and X as a weight.
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/gdn_hvx.h>

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX)

namespace gdn_chunk {

constexpr unsigned C = 32, HD = 128, NV = HD / 32, MAX_HEADS = 32;
constexpr uint32_t TILE = hmx_tile_bytes;

inline HVX_Vector vmul(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vmpy_VsfVsf(a, b); }
inline HVX_Vector vadd(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vadd_VsfVsf(a, b); }
inline HVX_Vector vsub(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vsub_VsfVsf(a, b); }
inline HVX_Vector pack(HVX_Vector row0, HVX_Vector row1) { return Q6_Vhf_vcvt_VsfVsf(row0, row1); }
inline HVX_Vector ld(const float *p) { return *reinterpret_cast<const HVX_UVector *>(p); }
inline void st(float *p, HVX_Vector v) { *reinterpret_cast<HVX_UVector *>(p) = v; }

// r[0..31]: 32 rows of 32 words -> r[i] = column i.
inline void transpose32(HVX_Vector *r) {
    for (int stage = 0; stage < 5; ++stage) {
        HVX_Vector n[32];
        for (int i = 0; i < 16; ++i) {
            const HVX_VectorPair w = Q6_W_vshuff_VVR(r[i + 16], r[i], -4);
            n[2 * i] = Q6_V_lo_W(w);
            n[2 * i + 1] = Q6_V_hi_W(w);
        }
        for (int i = 0; i < 32; ++i) r[i] = n[i];
    }
}

// One deep product over `tiles` activation/weight tile pairs into the accumulator.
inline void mm(const uint8_t *activation, const uint8_t *weight, unsigned tiles) { hmx_deep_mm(activation, weight, tiles); }

// A block's inputs, head-major: k, q (normalized, q scaled) and v [head][token][128],
// log decay and beta [head][token].
struct block {
    alignas(128) float k[MAX_HEADS * C * HD];
    alignas(128) float q[MAX_HEADS * C * HD];
    alignas(128) float v[MAX_HEADS * C * HD];
    alignas(128) float log_decay[MAX_HEADS * C];
    alignas(128) float beta[MAX_HEADS * C];
};
inline block g_block;

// Where each head's prepared k, q and v rows ([token][128]) are: g_block, or
// (phased form) the VTCM scratch of the pool part preparing it.
struct head_rows {
    float *k[MAX_HEADS], *q[MAX_HEADS], *v[MAX_HEADS];
};
inline head_rows g_rows;
inline void rows_in_block(int64_t h) {
    g_rows.k[h] = g_block.k + h * C * HD;
    g_rows.q[h] = g_block.q + h * C * HD;
    g_rows.v[h] = g_block.v + h * C * HD;
}
constexpr uint32_t SCRATCH_PART = 3 * C * HD * 4;  // one part's k, q, v rows

// The VTCM working area: [accumulator][config][states][work tiles].
constexpr uint32_t STATES = MAX_HEADS * HD * HD * 4;
constexpr uint32_t WORK_TILES = 58;
inline uint32_t area_bytes(uint32_t config) { return TILE + config + STATES + WORK_TILES * TILE; }

// FlagMega state (value rows) <-> VTCM state (key rows), one head.
inline void load_state(const float *flagmega, HVX_Vector *S) {
    for (unsigned d = 0; d < NV; ++d)       // key block
        for (unsigned n = 0; n < NV; ++n) {  // value block
            HVX_Vector r[32];
            for (unsigned c = 0; c < 32; ++c) r[c] = ld(flagmega + (32 * n + c) * HD + 32 * d);
            transpose32(r);  // r[i] = key 32d + i over values 32n..
            for (unsigned i = 0; i < 32; ++i) S[(32 * d + i) * NV + n] = r[i];
        }
}
inline void store_state(const HVX_Vector *S, float *flagmega) {
    for (unsigned d = 0; d < NV; ++d)
        for (unsigned n = 0; n < NV; ++n) {
            HVX_Vector r[32];
            for (unsigned i = 0; i < 32; ++i) r[i] = S[(32 * d + i) * NV + n];
            transpose32(r);  // r[c] = value 32n + c over keys 32d..
            for (unsigned c = 0; c < 32; ++c) st(flagmega + (32 * n + c) * HD + 32 * d, r[c]);
        }
}

// The inputs of one block for one value head: k, q (normalized, q scaled), v
// [token][128] at g_rows (g_block or the VTCM rows of the part), its gates into g_block.
struct prep_args {
    const float *qkv;
    int64_t qkv_stride;
    const float *gates;
    int64_t start, tokens, value_heads, key_heads, repeats;
    bool tiled, norm_add;
    float epsilon, query_scale;
};
inline prep_args g_prep;

// The rows of value head h's q, k and v pieces for the block into L2.
inline void prep_prefetch(const prep_args &p, int64_t h) {
    if (h >= p.value_heads) return;
    const int64_t kh = p.tiled ? h % p.key_heads : h / p.repeats;
    const int64_t rows = p.tokens - p.start < int64_t(C) ? p.tokens - p.start : int64_t(C);
    if (rows <= 0) return;
    const uint64_t control = (uint64_t(p.qkv_stride * 4) << 32) | (uint64_t(HD * 4) << 16) | uint64_t(rows);
    const float *row = p.qkv + p.start * p.qkv_stride;
    Q6_l2fetch_AP(const_cast<float *>(row + kh * HD), control);
    Q6_l2fetch_AP(const_cast<float *>(row + p.key_heads * HD + kh * HD), control);
    Q6_l2fetch_AP(const_cast<float *>(row + 2 * p.key_heads * HD + h * HD), control);
}

// hvx_sum_sf of 32 vectors at once: r[t] -> lane t of the result, with
// hvx_sum_sf's additions in its order (lane i + lane i + 16, then + 8, ... + 1).
inline HVX_Vector lane_sums32(HVX_Vector *r) {
    transpose32(r);  // r[j] = lane j over the 32 vectors
    for (unsigned half = 16; half >= 1; half >>= 1)
        for (unsigned j = 0; j < half; ++j) r[j] = vadd(r[j], r[j + half]);
    return r[0];
}

inline void prep_head(const prep_args &p, int64_t h, bool kq_ready = false, const float *sq = nullptr,
                      const float *sk = nullptr, const float *sv = nullptr) {
    block &b = g_block;
    if (kq_ready) {  // k and q rows already prepared by the previous head of this key head (same rows)
        const int64_t start = p.start, value_heads = p.value_heads, key_heads = p.key_heads;
        const int64_t rows = p.tokens - start < int64_t(C) ? p.tokens - start : int64_t(C);
        for (unsigned t = 0; t < C; ++t) {
            float *vdst = g_rows.v[h] + t * HD;
            if (int64_t(t) >= rows) {
                for (unsigned i = 0; i < NV; ++i) st(vdst + 32 * i, Q6_V_vzero());
                b.beta[h * C + t] = 0.0f;
                b.log_decay[h * C + t] = 0.0f;
                continue;
            }
            const float *value = sv ? sv + t * HD : p.qkv + (start + t) * p.qkv_stride + 2 * key_heads * HD + h * HD;
            for (unsigned i = 0; i < NV; ++i) st(vdst + 32 * i, ld(value + 32 * i));
            const float *gate = p.gates + (start + t) * 2 * value_heads + 2 * h;
            b.beta[h * C + t] = gate[0];
            b.log_decay[h * C + t] = gate[1];
        }
        return;
    }
    const int64_t start = p.start, key_heads = p.key_heads, value_heads = p.value_heads;
    const int64_t kh = p.tiled ? h % key_heads : h / p.repeats;
    const int64_t rows = p.tokens - start < int64_t(C) ? p.tokens - start : int64_t(C);
    const float *qkv = p.qkv;
    const int64_t qkv_stride = p.qkv_stride;
    alignas(128) HVX_Vector qsq[C], ksq[C];
    for (unsigned t = 0; t < C; ++t) {
        if (int64_t(t) >= rows) { qsq[t] = Q6_V_vzero(); ksq[t] = Q6_V_vzero(); continue; }
        const float *row = qkv + (start + t) * qkv_stride;
        const float *query = sq ? sq + t * HD : row + kh * HD, *key = sk ? sk + t * HD : row + key_heads * HD + kh * HD;
        HVX_Vector qs = Q6_V_vzero(), ks = Q6_V_vzero();
        float *kdst = g_rows.k[h] + t * HD, *qdst = g_rows.q[h] + t * HD, *vdst = g_rows.v[h] + t * HD;
        const float *value = sv ? sv + t * HD : row + 2 * key_heads * HD + h * HD;
        for (unsigned i = 0; i < NV; ++i) {
            const HVX_Vector qv = ld(query + 32 * i), kv = ld(key + 32 * i);
            qs = vadd(qs, vmul(qv, qv));
            ks = vadd(ks, vmul(kv, kv));
            st(qdst + 32 * i, qv);  // raw rows: scaled in place below
            st(kdst + 32 * i, kv);
            st(vdst + 32 * i, ld(value + 32 * i));
        }
        qsq[t] = qs;
        ksq[t] = ks;
    }
    alignas(128) float qsum[C], ksum[C], qscale[C], kscale[C];
    *reinterpret_cast<HVX_Vector *>(qsum) = lane_sums32(qsq);
    *reinterpret_cast<HVX_Vector *>(ksum) = lane_sums32(ksq);
    const float epsilon = p.epsilon, query_scale = p.query_scale;
    for (int64_t t = 0; t < rows; ++t) {
        float query_norm, key_norm;
        if (p.norm_add) {
            query_norm = sqrtf(qsum[t] + epsilon);
            key_norm = sqrtf(ksum[t] + epsilon);
        } else {
            query_norm = sqrtf(qsum[t]);
            key_norm = sqrtf(ksum[t]);
            query_norm = query_norm > epsilon ? query_norm : epsilon;
            key_norm = key_norm > epsilon ? key_norm : epsilon;
        }
        qscale[t] = query_scale / query_norm;
        kscale[t] = 1.0f / key_norm;
    }
    for (unsigned t = 0; t < C; ++t) {
        float *kdst = g_rows.k[h] + t * HD, *qdst = g_rows.q[h] + t * HD, *vdst = g_rows.v[h] + t * HD;
        if (int64_t(t) >= rows) {  // padding: zero rows, beta 0, log decay 0
            for (unsigned i = 0; i < NV; ++i) {
                st(kdst + 32 * i, Q6_V_vzero());
                st(qdst + 32 * i, Q6_V_vzero());
                st(vdst + 32 * i, Q6_V_vzero());
            }
            b.beta[h * C + t] = 0.0f;
            b.log_decay[h * C + t] = 0.0f;
            continue;
        }
        const HVX_Vector qs = hvx_f32(qscale[t]), ks = hvx_f32(kscale[t]);
        for (unsigned i = 0; i < NV; ++i) {
            st(kdst + 32 * i, vmul(ld(kdst + 32 * i), ks));
            st(qdst + 32 * i, vmul(ld(qdst + 32 * i), qs));
        }
        const float *gate = p.gates + (start + t) * 2 * value_heads + 2 * h;
        b.beta[h * C + t] = gate[0];
        b.log_decay[h * C + t] = gate[1];
    }
}

struct run_args {
    uint8_t *area;
    uint32_t config;
    unsigned heads;
    float *state;               // FlagMega layout, `heads` x 128 x 128
    float *out;                 // core rows: out + t * out_stride + h * 128
    int64_t out_stride;
    bool first, last;           // first block of the call: load the states; last: store them
    unsigned rows = C;          // the block's real tokens (the rest padded: no effect on the state)
    uint8_t *scratch = nullptr; // phased form: pool_parts x SCRATCH_PART bytes of VTCM for the prepared rows
    uint8_t *stage = nullptr;   // phased form: pool_parts x 2 x SCRATCH_PART bytes of VTCM for the raw rows (UDMA)
};

// One block of every head (the calling thread holds HVX and HMX).
inline void run(const run_args &a) {
    const block &b = g_block;
    uint8_t *base = a.area, *cfg = base + TILE;
    uint8_t *sarea = cfg + a.config;
    uint8_t *wb = sarea + STATES;                     // per output tile n: [V_n, S_0n..S_3n, Delta_n]
    uint8_t *ae = wb + 24 * TILE;                     // activation [I | -gamma K_0..3]
    uint8_t *ao = ae + 5 * TILE;                      // activation [gamma Q_0..3 | M.QK^T]
    uint8_t *pk = ao + 5 * TILE, *pq = pk + 4 * TILE; // K, Q as activations
    uint8_t *pkt = pq + 4 * TILE;                     // K^T as weights
    uint8_t *pktr = pkt + 4 * TILE;                   // K^T diag(exp(g_31 - g_j)) as activations
    uint8_t *ptb = pktr + 4 * TILE;                   // (I + A)^-1 diag(b)
    uint8_t *pe = ptb + TILE;                         // E as weights [4 n]
    uint8_t *qko = pe + 4 * TILE, *kko = qko + TILE, *tmp = kko + TILE;
    static_assert(24 + 5 + 5 + 4 + 4 + 4 + 4 + 1 + 4 + 3 == WORK_TILES, "work tiles");
    const uint32_t cfg_offset = uint32_t(cfg - base);
    alignas(128) float am[C * C];
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
    // The identity activation tile (VTCM keeps nothing between leases).
    alignas(128) static uint16_t identity[TILE / 2];
    static bool identity_ready;
    if (!identity_ready) {
        for (unsigned p = 0; p < 16; ++p)
            for (unsigned c = 0; c < 32; ++c)
                for (unsigned r = 0; r < 2; ++r) identity[(p * 32 + c) * 2 + r] = (c == 2 * p + r) ? 0x3C00 : 0;
        identity_ready = true;
    }
    for (unsigned i = 0; i < TILE / 128; ++i)
        reinterpret_cast<HVX_Vector *>(ae)[i] = reinterpret_cast<const HVX_Vector *>(identity)[i];
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b), zero = Q6_V_vzero(),
                     one = hvx_f32(1.0f), floor_arg = hvx_f32(-87.0f);
    for (unsigned h = 0; h < a.heads; ++h) {
        const float *K = b.k + size_t(h) * C * HD, *Q = b.q + size_t(h) * C * HD, *V = b.v + size_t(h) * C * HD;
        const float *lg = b.log_decay + h * C, *bet = b.beta + h * C;
        if (h + 1 < a.heads) {  // the next head's rows into L2
            const uint64_t ctl = (uint64_t(HD * 4) << 32) | (uint64_t(HD * 4) << 16) | C;
            Q6_l2fetch_AP(const_cast<float *>(K + C * HD), ctl);
            Q6_l2fetch_AP(const_cast<float *>(Q + C * HD), ctl);
            Q6_l2fetch_AP(const_cast<float *>(V + C * HD), ctl);
        }
        HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(h) * HD * HD * 4);
        if (a.first) load_state(a.state + size_t(h) * HD * HD, S);
        // gates: g (log of the cumulative decay), gamma, exp(g_31 - g_j), b
        alignas(128) float g[C], gam[C], bb[C];
        float sum = 0.0f;
        for (unsigned t = 0; t < C; ++t) { sum += lg[t]; g[t] = sum; bb[t] = bet[t]; }
        const HVX_Vector G = *reinterpret_cast<const HVX_Vector *>(g), Bv = *reinterpret_cast<const HVX_Vector *>(bb);
        *reinterpret_cast<HVX_Vector *>(gam) = hvx_exp(Q6_Vsf_vmax_VsfVsf(G, floor_arg));
        const HVX_Vector Rv = hvx_exp(Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(g[C - 1]), G), floor_arg));
        const float glast = gam[C - 1];
        // packs
        for (unsigned d = 0; d < 4; ++d)
            for (unsigned p = 0; p < 16; ++p) {
                const unsigned t0 = 2 * p, t1 = t0 + 1;
                const HVX_Vector k0 = ld(K + t0 * HD + 32 * d), k1 = ld(K + t1 * HD + 32 * d);
                const HVX_Vector q0 = ld(Q + t0 * HD + 32 * d), q1 = ld(Q + t1 * HD + 32 * d);
                reinterpret_cast<HVX_Vector *>(pk + d * TILE)[p] = pack(k0, k1);
                reinterpret_cast<HVX_Vector *>(pq + d * TILE)[p] = pack(q0, q1);
                reinterpret_cast<HVX_Vector *>(ae + (1 + d) * TILE)[p] =
                    pack(vmul(k0, hvx_f32(-gam[t0])), vmul(k1, hvx_f32(-gam[t1])));
                reinterpret_cast<HVX_Vector *>(ao + d * TILE)[p] =
                    pack(vmul(q0, hvx_f32(gam[t0])), vmul(q1, hvx_f32(gam[t1])));
            }
        for (unsigned n = 0; n < 4; ++n)
            for (unsigned p = 0; p < 16; ++p) {
                HVX_Vector *w = reinterpret_cast<HVX_Vector *>(wb + n * 6 * TILE);
                w[p] = pack(ld(V + (2 * p) * HD + 32 * n), ld(V + (2 * p + 1) * HD + 32 * n));
                for (unsigned d = 0; d < 4; ++d) {
                    const unsigned i0 = 32 * d + 2 * p;
                    w[(1 + d) * 16 + p] = pack(S[i0 * NV + n], S[(i0 + 1) * NV + n]);
                }
            }
        for (unsigned d = 0; d < 4; ++d) {
            HVX_Vector r[32];  // block d of K, transposed: r[i] = column 32d + i over the tokens
            for (unsigned c = 0; c < C; ++c) r[c] = ld(K + c * HD + 32 * d);
            transpose32(r);
            for (unsigned p = 0; p < 16; ++p) {
                reinterpret_cast<HVX_Vector *>(pkt + d * TILE)[p] = pack(r[2 * p], r[2 * p + 1]);
                reinterpret_cast<HVX_Vector *>(pktr + d * TILE)[p] = pack(vmul(r[2 * p], Rv), vmul(r[2 * p + 1], Rv));
            }
        }
        // Q K^T and K K^T
        hexkl_micro_hmx_acc_clear_f16();
        mm(pq, pkt, 4);
        if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(qko - base))) __builtin_trap();
        hexkl_micro_hmx_acc_clear_f16();
        mm(pk, pkt, 4);
        if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(kko - base))) __builtin_trap();
        // rows: M . QK^T (packed into ao[4]) and A (FP32)
        for (unsigned q = 0; q < 16; ++q) {
            const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(qko)[q]);
            const HVX_VectorPair wk = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(kko)[q]);
            HVX_Vector mq[2];
            for (unsigned par = 0; par < 2; ++par) {
                const unsigned t = 2 * q + par;
                const HVX_Vector x = Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(g[t]), G), floor_arg);
                const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t)), zero, hvx_exp(x));
                mq[par] = vmul(m, par ? Q6_V_hi_W(wq) : Q6_V_lo_W(wq));
                const HVX_Vector arow = vmul(vmul(m, par ? Q6_V_hi_W(wk) : Q6_V_lo_W(wk)), hvx_f32(bb[t]));
                *reinterpret_cast<HVX_Vector *>(am + t * C) =
                    Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t) - 1)), zero, arow);
            }
            reinterpret_cast<HVX_Vector *>(ao + 4 * TILE)[q] = pack(mq[0], mq[1]);
        }
        // T = (I + A)^-1 by forward substitution, columns scaled by b
        HVX_Vector tv[C];
        for (unsigned t = 0; t < C; ++t) {
            HVX_Vector r = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(lanes, Q6_V_vsplat_R(t)), one, zero);
            for (unsigned j = 0; j < t; ++j) r = vsub(r, vmul(hvx_f32(am[t * C + j]), tv[j]));
            tv[t] = r;
        }
        for (unsigned q = 0; q < 16; ++q)
            reinterpret_cast<HVX_Vector *>(ptb)[q] = pack(vmul(tv[2 * q], Bv), vmul(tv[2 * q + 1], Bv));
        // E, Delta, O
        for (unsigned n = 0; n < 4; ++n) {
            hexkl_micro_hmx_acc_clear_f16();
            mm(ae, wb + n * 6 * TILE, 5);
            if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(pe + n * TILE - base))) __builtin_trap();
        }
        for (unsigned n = 0; n < 4; ++n) {
            hexkl_micro_hmx_acc_clear_f16();
            mm(ptb, pe + n * TILE, 1);
            if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(wb + (n * 6 + 5) * TILE - base))) __builtin_trap();
        }
        for (unsigned n = 0; n < 4; ++n) {
            hexkl_micro_hmx_acc_clear_f16();
            mm(ao, wb + (n * 6 + 1) * TILE, 5);
            if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(tmp - base))) __builtin_trap();
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(tmp)[q]);
                st(a.out + (2 * q) * a.out_stride + h * HD + 32 * n, Q6_V_lo_W(w));
                st(a.out + (2 * q + 1) * a.out_stride + h * HD + 32 * n, Q6_V_hi_W(w));
            }
        }
        // S = gamma_31 S + K^T diag(r) Delta
        const HVX_Vector gl = hvx_f32(glast);
        for (unsigned it = 0; it < 4; ++it)
            for (unsigned n = 0; n < 4; ++n) {
                hexkl_micro_hmx_acc_clear_f16();
                mm(pktr + it * TILE, wb + (n * 6 + 5) * TILE, 1);
                if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(tmp - base))) __builtin_trap();
                for (unsigned q = 0; q < 16; ++q) {
                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(tmp)[q]);
                    const unsigned i0 = 32 * it + 2 * q;
                    S[i0 * NV + n] = vadd(vmul(S[i0 * NV + n], gl), Q6_V_lo_W(w));
                    S[(i0 + 1) * NV + n] = vadd(vmul(S[(i0 + 1) * NV + n], gl), Q6_V_hi_W(w));
                }
            }
        if (a.last) store_state(S, a.state + size_t(h) * HD * HD);
    }
}


// ---- phased form: the same per-head operations, HVX phases over the pool ----
// Per head a VTCM area of HEAD_TILES tiles: [wb 24 | ae 5 | ao 5 | pk 4 | pq 4 |
// pkt 4 | pktr 4 | ptb 1 | pe 4 | qko 1 | kko 1 | o 4 | supd 16].
constexpr uint32_t HEAD_TILES = 77;
inline uint32_t phased_area_bytes(uint32_t config, unsigned heads) {
    return TILE + config + STATES + heads * HEAD_TILES * TILE;
}
struct head_tiles {
    uint8_t *wb, *ae, *ao, *pk, *pq, *pkt, *pktr, *ptb, *pe, *qko, *kko, *o, *supd;
};
inline head_tiles tiles_of(uint8_t *work, unsigned h) {
    uint8_t *t = work + size_t(h) * HEAD_TILES * TILE;
    head_tiles r;
    r.wb = t; t += 24 * TILE;
    r.ae = t; t += 5 * TILE;
    r.ao = t; t += 5 * TILE;
    r.pk = t; t += 4 * TILE;
    r.pq = t; t += 4 * TILE;
    r.pkt = t; t += 4 * TILE;
    r.pktr = t; t += 4 * TILE;
    r.ptb = t; t += TILE;
    r.pe = t; t += 4 * TILE;
    r.qko = t; t += TILE;
    r.kko = t; t += TILE;
    r.o = t; t += 4 * TILE;
    r.supd = t;
    return r;
}
// Per head values carried between phases.
struct head_gates {
    alignas(128) float g[C];
    alignas(128) float bb[C];
    float glast;
};
inline head_gates g_head_gates[MAX_HEADS];

inline const uint16_t *identity_tile() {
    alignas(128) static uint16_t identity[TILE / 2];
    static bool ready;
    if (!ready) {
        for (unsigned p = 0; p < 16; ++p)
            for (unsigned c = 0; c < 32; ++c)
                for (unsigned r = 0; r < 2; ++r) identity[(p * 32 + c) * 2 + r] = (c == 2 * p + r) ? 0x3C00 : 0;
        ready = true;
    }
    return identity;
}

// Phase A, head h: gates, the state load (first block), packs and transposes.
inline void phase_gates_packs(const run_args &a, uint8_t *sarea, uint8_t *work, unsigned h, bool share = false,
                              unsigned prev = 0, int64_t next = -1, const float *const *staged = nullptr) {
    // The head's block inputs (into the part's VTCM rows); the next head's rows into L2 (unless staged).
    if (!staged) prep_prefetch(g_prep, next < 0 ? int64_t(h) + 1 : next);
    if (staged) prep_head(g_prep, h, share, staged[0], staged[1], staged[2]);
    else prep_head(g_prep, h, share);
    const block &b = g_block;
    const head_tiles T = tiles_of(work, h);
    head_gates &hg = g_head_gates[h];
    const float *K = g_rows.k[h], *Q = g_rows.q[h], *V = g_rows.v[h];
    const float *lg = b.log_decay + h * C, *bet = b.beta + h * C;
    const HVX_Vector floor_arg = hvx_f32(-87.0f);
    HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(h) * HD * HD * 4);
    if (a.first) load_state(a.state + size_t(h) * HD * HD, S);
    const uint16_t *identity = identity_tile();
    for (unsigned i = 0; i < TILE / 128; ++i)
        reinterpret_cast<HVX_Vector *>(T.ae)[i] = reinterpret_cast<const HVX_Vector *>(identity)[i];
    alignas(128) float gam[C];
    float sum = 0.0f;
    for (unsigned t = 0; t < C; ++t) { sum += lg[t]; hg.g[t] = sum; hg.bb[t] = bet[t]; }
    const HVX_Vector G = *reinterpret_cast<const HVX_Vector *>(hg.g);
    *reinterpret_cast<HVX_Vector *>(gam) = hvx_exp(Q6_Vsf_vmax_VsfVsf(G, floor_arg));
    const HVX_Vector Rv = hvx_exp(Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[C - 1]), G), floor_arg));
    hg.glast = gam[C - 1];
    if (share) {  // pk, pq and pkt of the previous head (same key head): the same tiles
        const head_tiles P = tiles_of(work, prev);
        for (unsigned i = 0; i < 4 * TILE / 128; ++i) {
            reinterpret_cast<HVX_Vector *>(T.pk)[i] = reinterpret_cast<const HVX_Vector *>(P.pk)[i];
            reinterpret_cast<HVX_Vector *>(T.pq)[i] = reinterpret_cast<const HVX_Vector *>(P.pq)[i];
            reinterpret_cast<HVX_Vector *>(T.pkt)[i] = reinterpret_cast<const HVX_Vector *>(P.pkt)[i];
        }
    }
    for (unsigned d = 0; d < 4; ++d)
        for (unsigned p = 0; p < 16; ++p) {
            const unsigned t0 = 2 * p, t1 = t0 + 1;
            const HVX_Vector k0 = ld(K + t0 * HD + 32 * d), k1 = ld(K + t1 * HD + 32 * d);
            const HVX_Vector q0 = ld(Q + t0 * HD + 32 * d), q1 = ld(Q + t1 * HD + 32 * d);
            if (!share) {
                reinterpret_cast<HVX_Vector *>(T.pk + d * TILE)[p] = pack(k0, k1);
                reinterpret_cast<HVX_Vector *>(T.pq + d * TILE)[p] = pack(q0, q1);
            }
            reinterpret_cast<HVX_Vector *>(T.ae + (1 + d) * TILE)[p] =
                pack(vmul(k0, hvx_f32(-gam[t0])), vmul(k1, hvx_f32(-gam[t1])));
            reinterpret_cast<HVX_Vector *>(T.ao + d * TILE)[p] =
                pack(vmul(q0, hvx_f32(gam[t0])), vmul(q1, hvx_f32(gam[t1])));
        }
    for (unsigned n = 0; n < 4; ++n)
        for (unsigned p = 0; p < 16; ++p) {
            HVX_Vector *w = reinterpret_cast<HVX_Vector *>(T.wb + n * 6 * TILE);
            w[p] = pack(ld(V + (2 * p) * HD + 32 * n), ld(V + (2 * p + 1) * HD + 32 * n));
            for (unsigned d = 0; d < 4; ++d) {
                const unsigned i0 = 32 * d + 2 * p;
                w[(1 + d) * 16 + p] = pack(S[i0 * NV + n], S[(i0 + 1) * NV + n]);
            }
        }
    for (unsigned d = 0; d < 4; ++d) {
        HVX_Vector r[32];
        for (unsigned c = 0; c < C; ++c) r[c] = ld(K + c * HD + 32 * d);
        transpose32(r);
        for (unsigned p = 0; p < 16; ++p) {
            if (!share) reinterpret_cast<HVX_Vector *>(T.pkt + d * TILE)[p] = pack(r[2 * p], r[2 * p + 1]);
            reinterpret_cast<HVX_Vector *>(T.pktr + d * TILE)[p] = pack(vmul(r[2 * p], Rv), vmul(r[2 * p + 1], Rv));
        }
    }
}

// Phase C, head h: M . QK^T, A, the forward substitution and diag(b).
inline void phase_solve(uint8_t *work, unsigned h) {
    const head_tiles T = tiles_of(work, h);
    const head_gates &hg = g_head_gates[h];
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b), zero = Q6_V_vzero(),
                     one = hvx_f32(1.0f), floor_arg = hvx_f32(-87.0f);
    const HVX_Vector G = *reinterpret_cast<const HVX_Vector *>(hg.g), Bv = *reinterpret_cast<const HVX_Vector *>(hg.bb);
    alignas(128) float am[C * C];
    for (unsigned q = 0; q < 16; ++q) {
        const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.qko)[q]);
        const HVX_VectorPair wk = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.kko)[q]);
        HVX_Vector mq[2];
        for (unsigned par = 0; par < 2; ++par) {
            const unsigned t = 2 * q + par;
            const HVX_Vector x = Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[t]), G), floor_arg);
            const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t)), zero, hvx_exp(x));
            mq[par] = vmul(m, par ? Q6_V_hi_W(wq) : Q6_V_lo_W(wq));
            const HVX_Vector arow = vmul(vmul(m, par ? Q6_V_hi_W(wk) : Q6_V_lo_W(wk)), hvx_f32(hg.bb[t]));
            *reinterpret_cast<HVX_Vector *>(am + t * C) =
                Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t) - 1)), zero, arow);
        }
        reinterpret_cast<HVX_Vector *>(T.ao + 4 * TILE)[q] = pack(mq[0], mq[1]);
    }
    HVX_Vector tv[C];
    for (unsigned t = 0; t < C; ++t) {
        HVX_Vector r = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(lanes, Q6_V_vsplat_R(t)), one, zero);
        for (unsigned j = 0; j < t; ++j) r = vsub(r, vmul(hvx_f32(am[t * C + j]), tv[j]));
        tv[t] = r;
    }
    for (unsigned q = 0; q < 16; ++q)
        reinterpret_cast<HVX_Vector *>(T.ptb)[q] = pack(vmul(tv[2 * q], Bv), vmul(tv[2 * q + 1], Bv));
}

// Phase E, head h: the output rows and the state update (state store on the last block).
inline void phase_outputs(const run_args &a, uint8_t *sarea, uint8_t *work, unsigned h) {
    const head_tiles T = tiles_of(work, h);
    HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(h) * HD * HD * 4);
    for (unsigned n = 0; n < 4; ++n)
        for (unsigned q = 0; q < 16 && 2 * q < a.rows; ++q) {
            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.o + n * TILE)[q]);
            st(a.out + (2 * q) * a.out_stride + h * HD + 32 * n, Q6_V_lo_W(w));
            if (2 * q + 1 < a.rows) st(a.out + (2 * q + 1) * a.out_stride + h * HD + 32 * n, Q6_V_hi_W(w));
        }
    const HVX_Vector gl = hvx_f32(g_head_gates[h].glast);
    for (unsigned it = 0; it < 4; ++it)
        for (unsigned n = 0; n < 4; ++n)
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.supd + (it * 4 + n) * TILE)[q]);
                const unsigned i0 = 32 * it + 2 * q;
                S[i0 * NV + n] = vadd(vmul(S[i0 * NV + n], gl), Q6_V_lo_W(w));
                S[(i0 + 1) * NV + n] = vadd(vmul(S[(i0 + 1) * NV + n], gl), Q6_V_hi_W(w));
            }
    if (a.last) store_state(S, a.state + size_t(h) * HD * HD);
}

// HMX phases on the calling thread (HVX and HMX locked meanwhile).
template <class Body>
inline void with_hmx(uint8_t *base, uint32_t cfg_offset, Body &&body) {
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (!hmx_lock()) __builtin_trap();
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
    body();
    hmx_unlock();
    if (hvx_locked) qurt_hvx_unlock();
}

inline void acc_to(uint8_t *base, uint32_t cfg_offset, uint8_t *dst) {
    if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(dst - base))) __builtin_trap();
}

// One block of every head: HVX phases over the pool, HMX phases here.
// Per pool part: a ring of UDMA descriptors for the staged rows (a head stages up to three transfers and the
// next head's are issued before the current ones are waited for).
struct stage_ring {
    udma_descriptor d[8];
    udma_descriptor *tail;
    unsigned next;
};
alignas(128) inline stage_ring g_stage_rings[pool_parts];
inline udma_descriptor *stage_rows(stage_ring &r, const float *src, float *dst, unsigned rows, int64_t src_stride) {
    if (!r.tail) r.tail = &r.d[7];
    udma_descriptor *x = &r.d[r.next++ % 8];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;  // 2D through L2 (coherent with the HVX stores that wrote the rows)
    x->src = src;
    x->dst = dst;
    x->row_size = HD * 4;
    x->nrows = rows;
    x->src_stride = unsigned(src_stride * 4);
    x->dst_stride = HD * 4;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

// ---- the dataflow form of run_phased (default; FTT_GDN_SERIAL_PHASES: the serial phases) ----
struct gdn_flow {
    unsigned heads;
    alignas(64) unsigned a_done[MAX_HEADS];   // phase A of head h written
    alignas(64) unsigned c_done[MAX_HEADS];   // phase C (solve) of head h written
    alignas(64) unsigned q1[MAX_HEADS];       // heads whose QK^T / KK^T are read back, in that order
    alignas(64) unsigned q1_pub, q1_claim;
    alignas(64) unsigned q2[MAX_HEADS];       // heads whose block products are read back
    alignas(64) unsigned q2_pub, q2_claim;
    alignas(64) unsigned e_done;              // heads whose outputs and state are written
};
inline gdn_flow g_flow;
inline void flow_reset(unsigned heads) {
    gdn_flow &f = g_flow;
    for (unsigned h = 0; h < heads; ++h) f.a_done[h] = f.c_done[h] = 0;
    f.q1_pub = f.q1_claim = f.q2_pub = f.q2_claim = f.e_done = 0;
}
inline void flow_spin() { __asm__ __volatile__("pause(#16)" ::: "memory"); }
// Claim the next published entry of a queue (false: none waiting).
inline bool flow_claim(unsigned *claim, const unsigned *pub, unsigned &index) {
    unsigned c = __atomic_load_n(claim, __ATOMIC_RELAXED);
    while (c < __atomic_load_n(pub, __ATOMIC_ACQUIRE))
        if (__atomic_compare_exchange_n(claim, &c, c + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            index = c;
            return true;
        }
    return false;
}
// One HVX phase if one is ready: a head's outputs first (they end the block), else a solve.
inline bool flow_hvx_one(const run_args &a, uint8_t *sarea, uint8_t *work) {
    gdn_flow &f = g_flow;
    unsigned i;
    if (flow_claim(&f.q2_claim, &f.q2_pub, i)) {
        phase_outputs(a, sarea, work, f.q2[i]);
        __atomic_fetch_add(&f.e_done, 1u, __ATOMIC_RELEASE);
        return true;
    }
    if (flow_claim(&f.q1_claim, &f.q1_pub, i)) {
        const unsigned h = f.q1[i];
        phase_solve(work, h);
        __atomic_store_n(&f.c_done[h], 1u, __ATOMIC_RELEASE);
        return true;
    }
    return false;
}
inline void flow_hvx(const run_args &a, uint8_t *sarea, uint8_t *work) {
    gdn_flow &f = g_flow;
    while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < f.heads)
        if (!flow_hvx_one(a, sarea, work)) flow_spin();
}
// A read of the tile HMX wrote last before its readers are told (as hmx2_consume's publish).
inline void flow_probe(const uint8_t *tile) {
    const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(tile);
    (void)probe;
}
inline void flow_hmx(const run_args &a, uint8_t *base, uint32_t cfg_offset, uint8_t *sarea, uint8_t *work) {
    gdn_flow &f = g_flow;
    const unsigned heads = f.heads;
    bool h1[MAX_HEADS] = {}, h2[MAX_HEADS] = {};
    unsigned n1 = 0, n2 = 0;
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (!hmx_lock()) __builtin_trap();
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
    while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < heads) {
        bool issued = false;
        for (unsigned h = 0; n1 < heads && h < heads && !issued; ++h) {  // QK^T and KK^T of a prepared head
            if (h1[h] || !__atomic_load_n(&f.a_done[h], __ATOMIC_ACQUIRE)) continue;
            const head_tiles T = tiles_of(work, h);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pq, T.pkt, 4);
            acc_to(base, cfg_offset, T.qko);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pk, T.pkt, 4);
            acc_to(base, cfg_offset, T.kko);
            flow_probe(T.kko);
            h1[h] = true;
            f.q1[n1] = h;
            __atomic_store_n(&f.q1_pub, ++n1, __ATOMIC_RELEASE);
            issued = true;
        }
        for (unsigned h = 0; n2 < heads && h < heads && !issued; ++h) {  // the block products of a solved head
            if (h2[h] || !__atomic_load_n(&f.c_done[h], __ATOMIC_ACQUIRE)) continue;
            const head_tiles T = tiles_of(work, h);
            for (unsigned n = 0; n < 4; ++n) {  // E
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ae, T.wb + n * 6 * TILE, 5);
                acc_to(base, cfg_offset, T.pe + n * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // Delta
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ptb, T.pe + n * TILE, 1);
                acc_to(base, cfg_offset, T.wb + (n * 6 + 5) * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // O
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ao, T.wb + (n * 6 + 1) * TILE, 5);
                acc_to(base, cfg_offset, T.o + n * TILE);
            }
            for (unsigned it = 0; it < 4; ++it)  // K^T diag(r) Delta
                for (unsigned n = 0; n < 4; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    mm(T.pktr + it * TILE, T.wb + (n * 6 + 5) * TILE, 1);
                    acc_to(base, cfg_offset, T.supd + (it * 4 + n) * TILE);
                }
            flow_probe(T.supd + 15 * TILE);
            h2[h] = true;
            f.q2[n2] = h;
            __atomic_store_n(&f.q2_pub, ++n2, __ATOMIC_RELEASE);
            issued = true;
        }
        if (!issued && !flow_hvx_one(a, sarea, work)) flow_spin();
    }
    hmx_unlock();
    if (hvx_locked) qurt_hvx_unlock();
}

inline void run_phased(const run_args &a) {
    uint8_t *base = a.area, *cfg = base + TILE;
    uint8_t *sarea = cfg + a.config, *work = sarea + STATES;
    const uint32_t cfg_offset = uint32_t(cfg - base);
    const unsigned heads = a.heads;
    // Visiting order of phase A: tiled key heads in value-head pairs (h, h + key_heads), so both value
    // heads of a key head fall on one part one after the other.
    const prep_args &gp = g_prep;
    const bool pairs = gp.tiled && gp.key_heads * 2 == int64_t(heads);
    auto order = [&](int64_t i) -> int64_t { return pairs ? (i >> 1) + (i & 1) * gp.key_heads : i; };
#if defined(FTT_GDN_SERIAL_PHASES)
    parallel_for(heads, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t h = order(i);
            if (i == begin) prep_prefetch(g_prep, h);
            if (a.scratch) {  // this part's VTCM rows (part = the range starting at begin)
                const int64_t part = (begin * pool_parts + heads - 1) / heads;
                float *rows = reinterpret_cast<float *>(a.scratch + part * SCRATCH_PART);
                g_rows.k[h] = rows;
                g_rows.q[h] = rows + C * HD;
                g_rows.v[h] = rows + 2 * C * HD;
            }
#if !defined(FTT_GDN_NO_STAGE)
            // The raw rows of head h are in this part's stage buffer (i - begin) % 2 (issued one head ahead).
            const float *staged[3] = {nullptr, nullptr, nullptr};
            const int64_t part_s = (begin * pool_parts + heads - 1) / heads;
            const prep_args &pa = g_prep;
            const int64_t rows_s = pa.tokens - pa.start < int64_t(C) ? pa.tokens - pa.start : int64_t(C);
            const bool staging = a.stage && rows_s > 0 && pa.qkv_stride * 4 <= 0xffff;
            auto shared_of = [&](int64_t idx) {  // whether visit idx reuses the previous head's k/q
#if defined(FTT_GDN_NO_SHARE)
                return false;
#endif
                if (idx <= begin || !a.scratch) return false;
                const int64_t hh = order(idx), hq = order(idx - 1);
                return (pa.tiled ? hh % pa.key_heads : hh / pa.repeats) == (pa.tiled ? hq % pa.key_heads : hq / pa.repeats);
            };
            udma_descriptor *const *pending = nullptr;
            static udma_descriptor *g_pending[pool_parts][2][3];
            auto issue = [&](int64_t idx) {
                const int64_t hh = order(idx), kk = pa.tiled ? hh % pa.key_heads : hh / pa.repeats;
                float *buf = reinterpret_cast<float *>(a.stage + (part_s * 2 + (idx - begin) % 2) * SCRATCH_PART);
                const float *row = pa.qkv + pa.start * pa.qkv_stride;
                udma_descriptor **slot = g_pending[part_s][(idx - begin) % 2];
                const bool sh = shared_of(idx);
                slot[0] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + kk * HD, buf, unsigned(rows_s), pa.qkv_stride);
                slot[1] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + pa.key_heads * HD + kk * HD, buf + C * HD, unsigned(rows_s), pa.qkv_stride);
                slot[2] = stage_rows(g_stage_rings[part_s], row + 2 * pa.key_heads * HD + hh * HD, buf + 2 * C * HD, unsigned(rows_s), pa.qkv_stride);
            };
            if (staging) {
                if (i == begin) issue(i);
                if (i + 1 < end) issue(i + 1);
                udma_descriptor **slot = g_pending[part_s][(i - begin) % 2];
                for (int k = 0; k < 3; ++k) if (slot[k]) udma_wait(slot[k]);
                const float *buf = reinterpret_cast<const float *>(a.stage + (part_s * 2 + (i - begin) % 2) * SCRATCH_PART);
                staged[0] = buf; staged[1] = buf + C * HD; staged[2] = buf + 2 * C * HD;
            }
            (void)pending;
#endif
            bool share = false;
            const int64_t hp = i > begin ? order(i - 1) : -1;
#if !defined(FTT_GDN_NO_SHARE)
            if (a.scratch && hp >= 0) {
                const prep_args &p = g_prep;
                const int64_t kh = p.tiled ? h % p.key_heads : h / p.repeats;
                const int64_t kp = p.tiled ? hp % p.key_heads : hp / p.repeats;
                share = kh == kp && g_rows.k[h] == g_rows.k[hp] && g_rows.q[h] == g_rows.q[hp];
            }
#endif
#if !defined(FTT_GDN_NO_STAGE)
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads), staged[2] ? staged : nullptr);
#else
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads));
#endif
        }
    });
    with_hmx(base, cfg_offset, [&] {
        for (unsigned h = 0; h < heads; ++h) {
            const head_tiles T = tiles_of(work, h);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pq, T.pkt, 4);
            acc_to(base, cfg_offset, T.qko);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pk, T.pkt, 4);
            acc_to(base, cfg_offset, T.kko);
        }
    });
    parallel_for(heads, [&](int64_t begin, int64_t end) {
        for (int64_t h = begin; h < end; ++h) phase_solve(work, unsigned(h));
    });
    with_hmx(base, cfg_offset, [&] {
        for (unsigned h = 0; h < heads; ++h) {
            const head_tiles T = tiles_of(work, h);
            for (unsigned n = 0; n < 4; ++n) {  // E
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ae, T.wb + n * 6 * TILE, 5);
                acc_to(base, cfg_offset, T.pe + n * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // Delta
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ptb, T.pe + n * TILE, 1);
                acc_to(base, cfg_offset, T.wb + (n * 6 + 5) * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // O
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ao, T.wb + (n * 6 + 1) * TILE, 5);
                acc_to(base, cfg_offset, T.o + n * TILE);
            }
            for (unsigned it = 0; it < 4; ++it)  // K^T diag(r) Delta
                for (unsigned n = 0; n < 4; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    mm(T.pktr + it * TILE, T.wb + (n * 6 + 5) * TILE, 1);
                    acc_to(base, cfg_offset, T.supd + (it * 4 + n) * TILE);
                }
        }
    });
    parallel_for(heads, [&](int64_t begin, int64_t end) {
        for (int64_t h = begin; h < end; ++h) phase_outputs(a, sarea, work, unsigned(h));
    });
#else
    // Phase A of the visits [begin, end): one pool part's contiguous range, as in the serial form
    // (its k/q sharing and staging run one head ahead within the range).
    auto phase_a = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t h = order(i);
            if (i == begin) prep_prefetch(g_prep, h);
            if (a.scratch) {  // this part's VTCM rows (part = the range starting at begin)
                const int64_t part = (begin * pool_parts + heads - 1) / heads;
                float *rows = reinterpret_cast<float *>(a.scratch + part * SCRATCH_PART);
                g_rows.k[h] = rows;
                g_rows.q[h] = rows + C * HD;
                g_rows.v[h] = rows + 2 * C * HD;
            }
#if !defined(FTT_GDN_NO_STAGE)
            // The raw rows of head h are in this part's stage buffer (i - begin) % 2 (issued one head ahead).
            const float *staged[3] = {nullptr, nullptr, nullptr};
            const int64_t part_s = (begin * pool_parts + heads - 1) / heads;
            const prep_args &pa = g_prep;
            const int64_t rows_s = pa.tokens - pa.start < int64_t(C) ? pa.tokens - pa.start : int64_t(C);
            const bool staging = a.stage && rows_s > 0 && pa.qkv_stride * 4 <= 0xffff;
            auto shared_of = [&](int64_t idx) {  // whether visit idx reuses the previous head's k/q
#if defined(FTT_GDN_NO_SHARE)
                return false;
#endif
                if (idx <= begin || !a.scratch) return false;
                const int64_t hh = order(idx), hq = order(idx - 1);
                return (pa.tiled ? hh % pa.key_heads : hh / pa.repeats) == (pa.tiled ? hq % pa.key_heads : hq / pa.repeats);
            };
            udma_descriptor *const *pending = nullptr;
            static udma_descriptor *g_pending[pool_parts][2][3];
            auto issue = [&](int64_t idx) {
                const int64_t hh = order(idx), kk = pa.tiled ? hh % pa.key_heads : hh / pa.repeats;
                float *buf = reinterpret_cast<float *>(a.stage + (part_s * 2 + (idx - begin) % 2) * SCRATCH_PART);
                const float *row = pa.qkv + pa.start * pa.qkv_stride;
                udma_descriptor **slot = g_pending[part_s][(idx - begin) % 2];
                const bool sh = shared_of(idx);
                slot[0] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + kk * HD, buf, unsigned(rows_s), pa.qkv_stride);
                slot[1] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + pa.key_heads * HD + kk * HD, buf + C * HD, unsigned(rows_s), pa.qkv_stride);
                slot[2] = stage_rows(g_stage_rings[part_s], row + 2 * pa.key_heads * HD + hh * HD, buf + 2 * C * HD, unsigned(rows_s), pa.qkv_stride);
            };
            if (staging) {
                if (i == begin) issue(i);
                if (i + 1 < end) issue(i + 1);
                udma_descriptor **slot = g_pending[part_s][(i - begin) % 2];
                for (int k = 0; k < 3; ++k) if (slot[k]) udma_wait(slot[k]);
                const float *buf = reinterpret_cast<const float *>(a.stage + (part_s * 2 + (i - begin) % 2) * SCRATCH_PART);
                staged[0] = buf; staged[1] = buf + C * HD; staged[2] = buf + 2 * C * HD;
            }
            (void)pending;
#endif
            bool share = false;
            const int64_t hp = i > begin ? order(i - 1) : -1;
#if !defined(FTT_GDN_NO_SHARE)
            if (a.scratch && hp >= 0) {
                const prep_args &p = g_prep;
                const int64_t kh = p.tiled ? h % p.key_heads : h / p.repeats;
                const int64_t kp = p.tiled ? hp % p.key_heads : hp / p.repeats;
                share = kh == kp && g_rows.k[h] == g_rows.k[hp] && g_rows.q[h] == g_rows.q[hp];
            }
#endif
#if !defined(FTT_GDN_NO_STAGE)
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads), staged[2] ? staged : nullptr);
#else
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads));
#endif
            __atomic_store_n(&g_flow.a_done[h], 1u, __ATOMIC_RELEASE);  // its tiles are written
        }
    };
    // Then a dataflow over the heads instead of four pool-wide phases: per head the same operations
    // in the same order (so the same results). Part 0 holds HMX and runs a head's products as soon
    // as the HVX phase before them is done, and HVX phases in between; the other parts take the
    // solve of a head whose QK^T / KK^T are read back and the outputs of a head whose products are.
    gdn_flow &f = g_flow;
    f.heads = heads;
    if (!pool_start()) {  // no workers (jobs run serially): phase A of every head, then the rest here
        phase_a(0, heads);
        flow_hmx(a, base, cfg_offset, sarea, work);
        flow_reset(heads);
        return;
    }
    struct job_t {
        decltype(phase_a) *pa;
        const run_args *a;
        uint8_t *base, *sarea, *work;
        uint32_t cfg_offset;
    } job{&phase_a, &a, base, sarea, work, cfg_offset};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &j = *static_cast<job_t *>(opaque);
        const int64_t n = g_flow.heads;
        (*j.pa)(n * part / parts, n * (part + 1) / parts);
        if (part == 0) flow_hmx(*j.a, j.base, j.cfg_offset, j.sarea, j.work);
        else flow_hvx(*j.a, j.sarea, j.work);
    }, &job);
    flow_reset(heads);
#endif
}
}  // namespace gdn_chunk

// The recurrence over `tokens` (a multiple of 32) prefill tokens of a 128 x 128
// head geometry on HMX. qkv row t (q of the key heads, k of the key heads, v of
// the value heads) at qkv + t * qkv_stride; gates[t * 2 * value_heads + 2h]
// beta and log decay of head h at token t; core row t at core + t * core_stride.
// Returns false (nothing done) when the geometry or VTCM does not fit.
template <int KeyDim>
inline bool gdn_chunk_rule(const float *qkv, int64_t qkv_stride, float *state, float *core, int64_t core_stride,
                           const float *gates, int64_t tokens, int64_t value_heads, int64_t key_heads,
                           int64_t repeats, int64_t value_dim, bool tiled, float epsilon, bool norm_add,
                           float query_scale) {
    using namespace gdn_chunk;
    if (KeyDim != int(HD) || value_dim != HD || tokens < 1 || value_heads > MAX_HEADS) return false;
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    const bool phased = phased_area_bytes(config, unsigned(value_heads)) <= hmx_vtcm_bytes;
    if (!phased && (tokens % C || area_bytes(config) > hmx_vtcm_bytes)) return false;  // padding: phased only
    act_handoff_drop();  // this call uses the whole VTCM
    // One lease for the call: the states stay in VTCM from the first block to the last.
    uint8_t *area = hmx_acquire();
    if (!area) __builtin_trap();  // a configuration error, not a slow path: fail loudly
    uint8_t *scratch = nullptr, *stage = nullptr;
    {  // phased form: the prepared rows in VTCM after the work tiles when they fit (else g_block)
        const uint32_t used = (phased_area_bytes(config, unsigned(value_heads)) + 2047u) & ~2047u;
        if (phased && used + pool_parts * SCRATCH_PART <= hmx_vtcm_bytes) scratch = area + used;
#if !defined(FTT_GDN_NO_STAGE)
        if (scratch && used + pool_parts * 3 * SCRATCH_PART <= hmx_vtcm_bytes) stage = area + used + pool_parts * SCRATCH_PART;
#endif
    }
    for (int64_t start = 0; start < tokens; start += C) {
        FTT_ROWS_TICK(_prep_t);
        // Inputs of the block, head-major, on the pool (HMX unlocked: no worker
        // may run HVX under the HMX lock).
        g_prep = prep_args{qkv, qkv_stride, gates, start, tokens, value_heads, key_heads, repeats,
                           tiled, norm_add, epsilon, query_scale};
        for (int64_t h = 0; h < value_heads; ++h) rows_in_block(h);
        if (!phased)  // phased: each head's inputs are prepared in phase A
        parallel_for(value_heads, [&](int64_t begin, int64_t end) {
            for (int64_t h = begin; h < end; ++h) prep_head(g_prep, h);
        });
        FTT_ROWS_ADD(8, _prep_t);
        FTT_ROWS_TICK(_wy_t);
        const run_args args{area, config, unsigned(value_heads), state, core + start * core_stride, core_stride,
                            start == 0, start + C >= tokens,
                            unsigned(tokens - start < int64_t(C) ? tokens - start : int64_t(C)), scratch, stage};
        if (phased) {
            // The heads' HVX work over the pool, their HMX products here.
            run_phased(args);
        } else {
            // The block on HMX: this thread, HVX and HMX locked, the pool idle.
            bool hvx_locked = false;
            if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
            if (!hmx_lock()) __builtin_trap();
            run(args);
            hmx_unlock();
            if (hvx_locked) qurt_hvx_unlock();
        }
        FTT_ROWS_ADD(9, _wy_t);
    }
    hmx_release();
    return true;
}

#else

template <int KeyDim>
inline bool gdn_chunk_rule(const float *, int64_t, float *, float *, int64_t, const float *, int64_t, int64_t, int64_t,
                           int64_t, int64_t, bool, float, bool, float) { return false; }

#endif

}  // namespace hexagon
}  // namespace ftt
