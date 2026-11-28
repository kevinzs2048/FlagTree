/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// Q4_K / Q5_K / Q6_K weights on HVX (v73): the decode matrix-vector products
// (int16_block32 activations, as q8_0_hvx.h) and the FP16 weight tiles of the
// HMX prefill products (hmx_q8_0.h), over one in-place panel layout.
//
// Panel layout. A matrix with N % 32 == 0 rows is rearranged in place, once,
// into panels of 32 rows; a panel is a run of units, a unit the 32 rows'
// blocks over 256 columns (Q4_K, Q5_K: one block per row) or 512 columns
// (Q6_K: two blocks per row), so the matrix keeps its size and offsets:
//   Q4_K (4608 B): [4 x 1024 B nibbles][512 B header]
//   Q5_K (5632 B): [4 x 1024 B nibbles][4 x 256 B fifth bits][512 B header]
//   Q6_K (13440 B): per block [4 x 1024 B nibbles][4 x 512 B high pairs]
//                   [512 B int8 scales], then [128 B FP16 d of both blocks]
// Tile pair t of a block covers its columns [64 t, 64 t + 64): tile 2t is
// [64 t, 64 t + 32), tile 2t + 1 the next 32. Nibble byte p * 64 + 2 c + r
// of pair t holds row c's column 2p + r of tile 2t (low nibble) and of tile
// 2t + 1 (high nibble), so vector v of a pair, split into nibbles, is vector
// v of each tile in the Q8_0 tile order (q8_0_hvx.h): it widens (vunpack)
// to the 32 x 2 halfword pairs of vdmpy and of an HMX FP16 weight tile.
// Q5_K fifth bits: byte i of vector w of pair t, bits 2u and 2u + 1, belong
// to nibble byte i of vector 4w + u (low and high nibble). Q6_K high pairs:
// byte i of vector w, bits 4u..4u+1 and 4u+2..4u+3, to nibble byte i of
// vector 2w + u. Header (Q4_K, Q5_K): halfword lanes 2c, 2c + 1 of vector 0
// are d[c] and dmin[c]; vectors 1..3 hold the 12 GGUF scale bytes as planes:
// byte 32 i + c of the planes is row c's scale byte i. Q6_K scales: byte
// 32 j + c is row c's sub-block (16 columns) j scale; the d vector holds
// d[c] of block b of the unit in halfword lane 2c + b.
//
// Arithmetic. Decode: each 32-column block's exact int32 dot of codes and
// int16 activation codes, scaled in FP32: Q4_K/Q5_K  s * (d sc) dot - (dmin m)
// * (s * sum codes); Q6_K s * (d sc) dot per 16 columns (code - 32), summed
// in FP32 over K (math._block_scaled int16_block32; results differ from the
// scalar reference only by FP32 rounding). HMX tiles (fp16_hmx for these
// encodings, math._quantized.decode_native_rows_fp16_hmx): the sub-block
// scale and offset rounded to FP16 first, S = fp16(d sc), B = fp16(dmin m),
// weight fp16(fp16(code S) - B) (Q6_K fp16((code - 32) S)).
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/quantized_ops.h>

namespace ftt {
namespace hexagon {

using kq_encoding = ::ftt::quantized::encoding;

template <kq_encoding F> struct kq_format;
template <> struct kq_format<kq_encoding::q4_k> {
    static constexpr int64_t block_bytes = 144, unit_blocks = 1, unit_tiles = 8, unit_bytes = 4608, header = 4096;
};
template <> struct kq_format<kq_encoding::q5_k> {
    static constexpr int64_t block_bytes = 176, unit_blocks = 1, unit_tiles = 8, unit_bytes = 5632, header = 5120;
};
template <> struct kq_format<kq_encoding::q6_k> {
    static constexpr int64_t block_bytes = 210, unit_blocks = 2, unit_tiles = 16, unit_bytes = 13440, header = 0;
};
static_assert(kq_format<kq_encoding::q4_k>::unit_bytes == 32 * 144, "Q4_K unit");
static_assert(kq_format<kq_encoding::q5_k>::unit_bytes == 32 * 176, "Q5_K unit");
static_assert(kq_format<kq_encoding::q6_k>::unit_bytes == 64 * 210, "Q6_K unit");

template <kq_encoding F> constexpr int kq_format_id() { return 1 + static_cast<int>(F); }
template <kq_encoding F> constexpr int64_t kq_row_bytes(int64_t k) { return k / 256 * kq_format<F>::block_bytes; }
template <kq_encoding F> constexpr int64_t kq_unit_k() { return 256 * kq_format<F>::unit_blocks; }
template <kq_encoding F> constexpr bool kq_shape(int64_t rows, int64_t k) {
    return rows > 0 && rows % 32 == 0 && k > 0 && k % kq_unit_k<F>() == 0;
}

// ---- layout ownership (the q8_0_hvx.h table, by byte range and format) ----
template <kq_encoding F> inline bool kq_can_prepare(const unsigned char *base, int64_t rows, int64_t k) {
    if (!kq_shape<F>(rows, k)) return false;
    const int64_t bytes = rows * kq_row_bytes<F>(k);
    const q8_0_range *range = panel_find(base, bytes);
    return !range || (range->panels && range->format == kq_format_id<F>() && range->base == base && range->bytes == bytes);
}

template <kq_encoding F> inline bool pin_kq_gguf(const unsigned char *base, int64_t rows, int64_t k) {
    const int64_t bytes = rows * kq_row_bytes<F>(k);
    if (q8_0_range *range = panel_find(base, bytes)) return !range->panels;
    return panel_register(base, rows, k, bytes, kq_format_id<F>(), false);
}

// One unit (`unit` of a panel) from the panel's 32 GGUF rows (`rows`).
template <kq_encoding F>
inline void kq_repack_unit(const unsigned char *rows, int64_t row_bytes, int64_t unit, unsigned char *target) {
    using fmt = kq_format<F>;
    memset(target, 0, fmt::unit_bytes);
    for (int c = 0; c < 32; ++c) {
        const unsigned char *row = rows + c * row_bytes;
        if constexpr (F == kq_encoding::q6_k) {
            for (int b = 0; b < 2; ++b) {
                const unsigned char *block = row + (2 * unit + b) * fmt::block_bytes;
                unsigned char *out = target + b * 6656;
                auto code = [&](int column) -> unsigned {  // the 6-bit code (0..63) of a column of the block
                    const int g = column / 32, l = column % 32;
                    const unsigned low = (block[(g / 4) * 64 + (g % 2) * 32 + l] >> (4 * ((g / 2) % 2))) & 15;
                    const unsigned high = (block[128 + (g / 4) * 32 + l] >> (2 * (g % 4))) & 3;
                    return low | (high << 4);
                };
                for (int t = 0; t < 4; ++t)
                    for (int j = 0; j < 32; ++j) {
                        const unsigned a = code(64 * t + j), h = code(64 * t + 32 + j);
                        const int p = j / 2, r = j % 2, v = p / 2, lane = (p % 2) * 64 + 2 * c + r;
                        out[t * 1024 + v * 128 + lane] = static_cast<unsigned char>((a & 15) | ((h & 15) << 4));
                        out[4096 + t * 512 + (v / 2) * 128 + lane] |=
                            static_cast<unsigned char>(((a >> 4) | ((h >> 4) << 2)) << (4 * (v % 2)));
                    }
                for (int j = 0; j < 16; ++j) out[6144 + j * 32 + c] = block[192 + j];
                target[13312 + (2 * c + b) * 2] = block[208];
                target[13312 + (2 * c + b) * 2 + 1] = block[209];
            }
        } else {
            const unsigned char *block = row + unit * fmt::block_bytes;
            const unsigned char *qs = block + (F == kq_encoding::q5_k ? 48 : 16);
            for (int t = 0; t < 4; ++t)
                for (int j = 0; j < 32; ++j) {
                    const int p = j / 2, r = j % 2, v = p / 2, lane = (p % 2) * 64 + 2 * c + r;
                    // GGUF byte qs[32 t + j]: low nibble column j of group 2t, high of group 2t + 1.
                    target[t * 1024 + v * 128 + lane] = qs[t * 32 + j];
                    if constexpr (F == kq_encoding::q5_k) {
                        const unsigned bits = block[16 + j];
                        target[4096 + t * 256 + (v / 4) * 128 + lane] |= static_cast<unsigned char>(
                            (((bits >> (2 * t)) & 1) | (((bits >> (2 * t + 1)) & 1) << 1)) << (2 * (v % 4)));
                    }
                }
            for (int i = 0; i < 4; ++i) target[fmt::header + 4 * c + i] = block[i];
            for (int i = 0; i < 12; ++i) target[fmt::header + 128 + i * 32 + c] = block[4 + i];
        }
    }
}

template <kq_encoding F> struct kq_prepare_job {
    unsigned char *base;
    int64_t panels, k;
    int failed;
};

template <kq_encoding F> inline void kq_prepare_part(void *opaque, unsigned part, unsigned parts) {
    auto &job = *static_cast<kq_prepare_job<F> *>(opaque);
    const int64_t row_bytes = kq_row_bytes<F>(job.k), panel_bytes = row_bytes * 32;
    auto *scratch = static_cast<unsigned char *>(malloc(static_cast<size_t>(panel_bytes)));
    if (!scratch) {
        __atomic_store_n(&job.failed, 1, __ATOMIC_RELAXED);
        return;
    }
    const int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    const int64_t units = job.k / kq_unit_k<F>();
    for (int64_t panel = first; panel < last; ++panel) {
        unsigned char *target = job.base + panel * panel_bytes;
        memcpy(scratch, target, static_cast<size_t>(panel_bytes));
        for (int64_t unit = 0; unit < units; ++unit)
            kq_repack_unit<F>(scratch, row_bytes, unit, target + unit * kq_format<F>::unit_bytes);
    }
    free(scratch);
}

// Rearrange a GGUF matrix into panel layout in place (once). False when the
// shape has no panel layout or the range is pinned or overlaps another.
template <kq_encoding F> inline bool prepare_kq(const unsigned char *base, int64_t rows, int64_t k) {
    if (!kq_shape<F>(rows, k)) return false;
    const int64_t bytes = rows * kq_row_bytes<F>(k);
    if (q8_0_range *range = panel_find(base, bytes))
        return range->panels && range->format == kq_format_id<F>() && range->base == base && range->bytes == bytes;
    kq_prepare_job<F> job{const_cast<unsigned char *>(base), rows / 32, k, 0};
    parallel_parts(kq_prepare_part<F>, &job);
    if (job.failed) __builtin_trap();
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(base), static_cast<qurt_size_t>(bytes), QURT_MEM_CACHE_FLUSH,
                         QURT_MEM_DCACHE);
    return panel_register(base, rows, k, bytes, kq_format_id<F>(), true);
}

// ---- unit decoding helpers ------------------------------------------------------
inline HVX_Vector kq_load(const unsigned char *p) { return *reinterpret_cast<const HVX_UVector *>(p); }


// Bytes 32 g + c (g = 0..3) -> four word vectors, lane c of vector g.
inline void kq_bytes_to_words(HVX_Vector bytes, HVX_Vector *words) {
    const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(bytes);
    const HVX_VectorPair lo = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h)), hi = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
    words[0] = Q6_V_lo_W(lo);
    words[1] = Q6_V_hi_W(lo);
    words[2] = Q6_V_lo_W(hi);
    words[3] = Q6_V_hi_W(hi);
}
inline void kq_sbytes_to_words(HVX_Vector bytes, HVX_Vector *words) {  // signed
    const HVX_VectorPair h = Q6_Wh_vunpack_Vb(bytes);
    const HVX_VectorPair lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), hi = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
    words[0] = Q6_V_lo_W(lo);
    words[1] = Q6_V_hi_W(lo);
    words[2] = Q6_V_lo_W(hi);
    words[3] = Q6_V_hi_W(hi);
}
// Halfwords 32 g + c (g = 0, 1 of `half`) -> two halfword vectors, lanes 2c and 2c + 1 of vector g.
inline void kq_dup_halves(HVX_Vector half, HVX_Vector *out) {
    const HVX_VectorPair d = Q6_W_vshuff_VVR(half, half, -2);
    out[0] = Q6_V_lo_W(d);
    out[1] = Q6_V_hi_W(d);
}
// Bytes 32 g + c (g = 0..3) -> four HF vectors, lanes 2c, 2c + 1 of vector g (unsigned or signed bytes).
template <bool Signed> inline void kq_bytes_to_hf_dup(HVX_Vector bytes, HVX_Vector *out) {
    const HVX_VectorPair h = Signed ? Q6_Wh_vunpack_Vb(bytes) : Q6_Wuh_vunpack_Vub(bytes);
    kq_dup_halves(Q6_V_lo_W(h), out);
    kq_dup_halves(Q6_V_hi_W(h), out + 2);
    for (int i = 0; i < 4; ++i) out[i] = Q6_Vhf_vcvt_Vh(out[i]);
}

// Q4_K/Q5_K: the four scale/min byte vectors of a unit header (groups 0-3, 4-7).
struct kq_scale_bytes {
    HVX_Vector sc_lo, sc_hi, m_lo, m_hi;
};
inline kq_scale_bytes kq_scales(const unsigned char *header) {
    const HVX_Vector a = kq_load(header + 128), b = kq_load(header + 256), c = kq_load(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
    kq_scale_bytes s;
    s.sc_lo = Q6_V_vand_VV(a, six);
    s.m_lo = Q6_V_vand_VV(b, six);
    s.sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top));
    s.m_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top));
    return s;
}

// Byte shift of every lane left by s (s < 0: right by -s); only bits that do
// not cross a byte are read afterwards (the caller masks them).
inline HVX_Vector kq_shift(HVX_Vector v, int s) {
    return s >= 0 ? Q6_Vh_vasl_VhR(v, s) : Q6_Vub_vlsr_VubR(v, -s);
}

// Nibble vector `v` of pair `t` of a unit block, split into the codes of tile
// 2t (low) and 2t + 1 (high) as bytes (Q6_K: code - 32, signed).
template <bool Aligned> __attribute__((always_inline)) inline HVX_Vector kq_vload(const unsigned char *p) {
    if constexpr (Aligned) return *reinterpret_cast<const HVX_Vector *>(p);
    else return *reinterpret_cast<const HVX_UVector *>(p);
}

// Nibble vector `v` of pair `t` of a unit block, split into the codes of tile
// 2t (low) and 2t + 1 (high) as bytes (Q6_K: code - 32, signed). Aligned: the
// block is 128-byte aligned (VTCM stream buffers).
template <kq_encoding F, bool Aligned = false>
__attribute__((always_inline)) inline void kq_codes(const unsigned char *block, int t, int v, HVX_Vector &low,
                                                    HVX_Vector &high) {
    const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v * 128);
    low = Q6_V_vand_VV(n, Q6_Vb_vsplat_R(15));
    high = Q6_Vub_vlsr_VubR(n, 4);
    if constexpr (F == kq_encoding::q5_k) {
        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 256 + (v / 4) * 128), bit = Q6_Vb_vsplat_R(16);
        const int u = v % 4;
        low = Q6_V_vor_VV(low, Q6_V_vand_VV(kq_shift(x, 4 - 2 * u), bit));
        high = Q6_V_vor_VV(high, Q6_V_vand_VV(kq_shift(x, 3 - 2 * u), bit));
    } else if constexpr (F == kq_encoding::q6_k) {
        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + (v / 2) * 128), bits = Q6_Vb_vsplat_R(48);
        const int u = v % 2;
        low = Q6_V_vor_VV(low, Q6_V_vand_VV(kq_shift(x, 4 - 4 * u), bits));
        high = Q6_V_vor_VV(high, Q6_V_vand_VV(kq_shift(x, 2 - 4 * u), bits));
        low = Q6_Vb_vsub_VbVb(low, Q6_Vb_vsplat_R(32));
        high = Q6_Vb_vsub_VbVb(high, Q6_Vb_vsplat_R(32));
    }
}

// ---- matrix-vector product (int16_block32 activations) ---------------------------
struct kq_matvec_job {
    const unsigned char *base;
    int64_t panels, k;
    const uint32_t *words;  // int16 codes, two per word
    const float *scales;    // activation scale per 32-block
    const float *sums;      // scale * sum of codes per 32-block
    float *out;
    unsigned char *vtcm;    // pool_parts slots of q8_0_slot_bytes, or null
};

// The int32 dot of 32 rows x 32 columns of one tile, as four independent
// vdmpy chains (the vector multiply latency, not its throughput, bounds one chain).
struct kq_dots {
    HVX_Vector a0, a1, b0, b1;
};

// acc += one unit (columns [unit * unit_k, ...)) of a panel against the activation.
template <kq_encoding F, bool Aligned = false>
__attribute__((always_inline)) inline HVX_Vector kq_unit_dot(const kq_matvec_job &job, const unsigned char *unit,
                                                            int64_t index, HVX_Vector acc) {
    using fmt = kq_format<F>;
    const int64_t block0 = index * fmt::unit_tiles;  // the unit's first 32-column block
    if constexpr (F == kq_encoding::q6_k) {
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(unit + 13312));
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const unsigned char *block = unit + b * 6656;
            const HVX_Vector db = b ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
#pragma unroll
            for (int q = 0; q < 4; ++q) {  // pair t = q: sub-blocks 4q .. 4q + 3 (tiles 2q, 2q + 1)
                HVX_Vector ds[4];
                kq_sbytes_to_words(kq_vload<Aligned>(block + 6144 + q * 128), ds);
                const int t = q;
                HVX_Vector dot[2][2][2];  // tile, 16-column half, chain
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int h = 0; h < 2; ++h) dot[e][h][0] = dot[e][h][1] = Q6_V_vzero();
                const int64_t ba = block0 + b * 8 + 2 * t, bb = ba + 1;
                const uint64_t *wa = reinterpret_cast<const uint64_t *>(job.words + ba * 16);
                const uint64_t *wb = reinterpret_cast<const uint64_t *>(job.words + bb * 16);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    HVX_Vector low, high;
                    kq_codes<F, Aligned>(block, t, v, low, high);
                    const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), w = Q6_Wh_vunpack_Vb(high);
                    const int half = v / 4, c = v % 2;
                    const uint64_t xa = wa[v], xb = wb[v];
                    dot[0][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[0][half][c], Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                    dot[1][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[1][half][c], Q6_V_lo_W(w), static_cast<int>(uint32_t(xb)));
                    dot[0][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[0][half][c], Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                    dot[1][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[1][half][c], Q6_V_hi_W(w), static_cast<int>(uint32_t(xb >> 32)));
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(db, Q6_Vsf_equals_Vw(ds[2 * e]));
                    const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(db, Q6_Vsf_equals_Vw(ds[2 * e + 1]));
                    const HVX_Vector lo = Q6_Vw_vadd_VwVw(dot[e][0][0], dot[e][0][1]);
                    const HVX_Vector hi = Q6_Vw_vadd_VwVw(dot[e][1][0], dot[e][1][1]);
                    const HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo), s0),
                                                              Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi), s1));
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(sum, hvx_f32(job.scales[e ? bb : ba])));
                }
            }
        }
        return acc;
    } else {
        const unsigned char *header = unit + fmt::header;
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(header));  // lo: d[c], hi: dmin[c]
        const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256),
                         c = kq_vload<Aligned>(header + 384);
        const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
#pragma unroll
        for (int half = 0; half < 2; ++half) {  // groups 0-3 (pairs 0, 1), then 4-7 (pairs 2, 3)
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
                kq_dots dots{Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                const int64_t ba = block0 + 2 * t, bb = ba + 1;
                // Activation code pairs two words at a time (8-byte aligned: 64-byte blocks).
                const uint64_t *wa = reinterpret_cast<const uint64_t *>(job.words + ba * 16);
                const uint64_t *wb = reinterpret_cast<const uint64_t *>(job.words + bb * 16);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    HVX_Vector low, high;
                    kq_codes<F, Aligned>(unit, t, v, low, high);
                    const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), h = Q6_Wh_vunpack_Vb(high);
                    const uint64_t xa = wa[v], xb = wb[v];
                    dots.a0 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.a0, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                    dots.b0 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.b0, Q6_V_lo_W(h), static_cast<int>(uint32_t(xb)));
                    dots.a1 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.a1, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                    dots.b1 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.b1, Q6_V_hi_W(h), static_cast<int>(uint32_t(xb >> 32)));
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int g = 2 * p + e;  // group within this half
                    const int64_t blk = e ? bb : ba;
                    const HVX_Vector dot = e ? Q6_Vw_vadd_VwVw(dots.b0, dots.b1) : Q6_Vw_vadd_VwVw(dots.a0, dots.a1);
                    const HVX_Vector ds = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[g]));
                    const HVX_Vector dmn = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[g]));
                    const HVX_Vector term = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot),
                                                               Q6_Vsf_vmpy_VsfVsf(ds, hvx_f32(job.scales[blk])));
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vsub_VsfVsf(term, Q6_Vsf_vmpy_VsfVsf(dmn, hvx_f32(job.sums[blk]))));
                }
            }
        }
        return acc;
    }
}

// Units of one UDMA chunk: the largest divisor of a panel's units within a
// Q8_0 chunk's bytes (udma_in_flight chunks fill one part's VTCM slot).
template <kq_encoding F> inline int64_t kq_chunk_units(int64_t units) {
    int64_t chunk = int64_t(q8_0_chunk_pairs_max * q8_0_pair_bytes) / kq_format<F>::unit_bytes;
    if (chunk < 1) chunk = 1;
    while (units % chunk) --chunk;
    return chunk;
}

template <kq_encoding F> inline void kq_matvec_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const kq_matvec_job *>(opaque);
    using fmt = kq_format<F>;
    const int64_t units = job.k / kq_unit_k<F>(), panel_bytes = kq_row_bytes<F>(job.k) * 32;
    const int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    if (first >= last) return;
    if (job.vtcm) {  // the part's panels streamed by UDMA through its VTCM slot (q8_0_matvec_stream)
        const int64_t chunk_units = kq_chunk_units<F>(units);
        const unsigned chunk_bytes = unsigned(chunk_units * fmt::unit_bytes);
        const unsigned char *source = job.base + first * panel_bytes;
        const int64_t chunks = (last - first) * units / chunk_units;
        unsigned char *slots = job.vtcm + part * q8_0_slot_bytes;
        udma_ring &ring = g_udma_rings[part];
        udma_descriptor *pending[udma_in_flight] = {};
        for (int64_t u = 0; u < udma_in_flight && u < chunks; ++u)
            pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
        HVX_Vector acc = Q6_V_vzero();
        int64_t panel = first, unit = 0;
        for (int64_t u = 0; u < chunks; ++u) {
            unsigned char *buffer = slots + (u % udma_in_flight) * chunk_bytes;
            udma_wait(pending[u % udma_in_flight]);
#if defined(FTT_KQ_DMA_ONLY)
            unit += chunk_units;  // measurement builds only: weight streaming without arithmetic
#else
            for (int64_t i = 0; i < chunk_units; ++i, ++unit)
                acc = kq_unit_dot<F, true>(job, buffer + i * fmt::unit_bytes, unit, acc);
#endif
            if (u + udma_in_flight < chunks)  // the chunk was consumed: refill its slot
                pending[u % udma_in_flight] =
                    udma_push(ring, source + (u + udma_in_flight) * chunk_bytes, buffer, chunk_bytes);
            if (unit == units) {
                *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
                acc = Q6_V_vzero();
                ++panel;
                unit = 0;
            }
        }
        return;
    }
    const uint64_t fetch = (uint64_t(fmt::unit_bytes) << 32) | (uint64_t(fmt::unit_bytes) << 16) | uint64_t(units);
    Q6_l2fetch_AP(const_cast<unsigned char *>(job.base + first * panel_bytes), fetch);
    for (int64_t panel = first; panel < last; ++panel) {
        const unsigned char *units_at = job.base + panel * panel_bytes;
        if (panel + 1 < last) Q6_l2fetch_AP(const_cast<unsigned char *>(units_at + panel_bytes), fetch);
        HVX_Vector acc = Q6_V_vzero();
        for (int64_t unit = 0; unit < units; ++unit)
            acc = kq_unit_dot<F>(job, units_at + unit * fmt::unit_bytes, unit, acc);
        *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
    }
}

// The int16_block32 activation (q8_0_activation) and, per block, scale * sum of codes.
template <int64_t K, class T>
inline void kq_activation(const T *source, const uint32_t *&words, const float *&scales_out, const float *&sums_out) {
    alignas(128) static int16_t codes[K];
    alignas(128) static float scales[K / 32];
    alignas(128) static float sums[K / 32];
    quantize_int16_block32<K>(source, codes, scales);
    for (int64_t b = 0; b < K / 32; ++b) {
        int32_t total = 0;
        for (int i = 0; i < 32; ++i) total += codes[b * 32 + i];
        sums[b] = scales[b] * static_cast<float>(total);
    }
    words = reinterpret_cast<const uint32_t *>(codes);
    scales_out = scales;
    sums_out = sums;
}

// The dense rows of a call (q8_0_plan's rule, K-quant row bytes), or null.
template <kq_encoding F, int64_t K, class RowAt, class Active>
inline const unsigned char *kq_plan(RowAt row_at, Active active, int64_t capacity, int64_t &rows) {
    if (K % kq_unit_k<F>()) return nullptr;
    static int64_t planned_rows;  // 0 unchecked, -1 no panel rows, else the dense row count
    if (planned_rows == 0) {
        int64_t count = 0;
        while (count < capacity && active(count)) ++count;
        bool dense = count > 0 && count % 32 == 0;
        for (int64_t n = count; dense && n < capacity; ++n) dense = !active(n);
        const unsigned char *first = row_at(0);
        for (int64_t n = 1; dense && n < count; ++n) dense = row_at(n) == first + n * kq_row_bytes<F>(K);
        planned_rows = dense ? count : -1;
    }
    if (planned_rows < 0) return nullptr;
    rows = planned_rows;
    const unsigned char *base = row_at(0);
    return kq_can_prepare<F>(base, rows, K) ? base : nullptr;
}

// out[n] = row n . source on HVX (q8_0_rows for K-quant weights); false: nothing written.
template <kq_encoding F, int64_t K, class T, class RowAt, class Active>
inline bool kq_rows(const T *source, RowAt row_at, Active active, int64_t capacity, float *out) {
    int64_t rows;
    const unsigned char *base = kq_plan<F, K>(row_at, active, capacity, rows);
    if (!base || !prepare_kq<F>(base, rows, K)) return false;
    const uint32_t *words;
    const float *scales, *sums;
    kq_activation<K>(source, words, scales, sums);
    kq_matvec_job job{base, rows / 32, K, words, scales, sums, out, q8_0_vtcm()};
    parallel_parts(kq_matvec_part<F>, &job);
    return true;
}

// A GLU's gate and up (both K-quant of format F) against one activation (q8_0_rows_pair).
template <kq_encoding F, int64_t K, class T, class RowAtA, class RowAtB, class Active>
inline bool kq_rows_pair(const T *source, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity, float *out_a,
                         float *out_b) {
    int64_t rows_a, rows_b;
    const unsigned char *a = kq_plan<F, K>(a_at, active, capacity, rows_a);
    const unsigned char *b = kq_plan<F, K>(b_at, active, capacity, rows_b);
    if (!a || !b || rows_a != rows_b || a == b) return false;
    if (!prepare_kq<F>(a, rows_a, K) || !prepare_kq<F>(b, rows_b, K)) __builtin_trap();
    const uint32_t *words;
    const float *scales, *sums;
    kq_activation<K>(source, words, scales, sums);
    unsigned char *vtcm = q8_0_vtcm();
    struct pair_job {
        kq_matvec_job first, second;
    } job{{a, rows_a / 32, K, words, scales, sums, out_a, vtcm}, {b, rows_b / 32, K, words, scales, sums, out_b, vtcm}};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &pair = *static_cast<pair_job *>(opaque);
        kq_matvec_part<F>(&pair.first, part, parts);
        kq_matvec_part<F>(&pair.second, part, parts);
    }, &job);
    return true;
}

// ---- FP16 HMX weight tiles (the prefill producers) --------------------------------
// `count` units at `units` -> count * unit_tiles FP16 weight tiles (K order) at `target`.
template <kq_encoding F>
inline void kq_dequantize_units(const unsigned char *units, int64_t count, unsigned char *target) {
    using fmt = kq_format<F>;
    auto *dst = reinterpret_cast<HVX_Vector *>(target);
    for (int64_t u = 0; u < count; ++u) {
        const unsigned char *unit = units + u * fmt::unit_bytes;
        HVX_Vector *const tiles = dst + u * fmt::unit_tiles * 16;
        if constexpr (F == kq_encoding::q6_k) {
            const HVX_Vector dv = kq_load(unit + 13312);
            for (int b = 0; b < 2; ++b) {
                const unsigned char *block = unit + b * 6656;
                const HVX_Vector d = b ? Q6_Vh_vshuffo_VhVh(dv, dv) : Q6_Vh_vshuffe_VhVh(dv, dv);
                HVX_Vector s[16];
                for (int q = 0; q < 4; ++q) kq_bytes_to_hf_dup<true>(kq_load(block + 6144 + q * 128), s + 4 * q);
                for (int j = 0; j < 16; ++j) s[j] = Q6_Vhf_vmpy_VhfVhf(s[j], d);
                for (int t = 0; t < 4; ++t) {
                    HVX_Vector *a = tiles + (b * 8 + 2 * t) * 16, *h = a + 16;
                    for (int v = 0; v < 8; ++v) {
                        HVX_Vector low, high;
                        kq_codes<F>(block, t, v, low, high);
                        const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), w = Q6_Wh_vunpack_Vb(high);
                        const HVX_Vector sa = s[4 * t + v / 4], sb = s[4 * t + 2 + v / 4];
                        a[2 * v] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l)), sa);
                        a[2 * v + 1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l)), sa);
                        h[2 * v] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w)), sb);
                        h[2 * v + 1] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w)), sb);
                    }
                }
            }
        } else {
            const unsigned char *header = unit + fmt::header;
            const HVX_Vector h0 = kq_load(header);
            const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
            const kq_scale_bytes sb = kq_scales(header);
            HVX_Vector s[8], o[8];
            kq_bytes_to_hf_dup<false>(sb.sc_lo, s);
            kq_bytes_to_hf_dup<false>(sb.sc_hi, s + 4);
            kq_bytes_to_hf_dup<false>(sb.m_lo, o);
            kq_bytes_to_hf_dup<false>(sb.m_hi, o + 4);
            for (int g = 0; g < 8; ++g) {
                s[g] = Q6_Vhf_vmpy_VhfVhf(s[g], d);
                o[g] = Q6_Vhf_vmpy_VhfVhf(o[g], dmin);
            }
            for (int t = 0; t < 4; ++t) {
                HVX_Vector *a = tiles + (2 * t) * 16, *h = a + 16;
                for (int v = 0; v < 8; ++v) {
                    HVX_Vector low, high;
                    kq_codes<F>(unit, t, v, low, high);
                    const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), w = Q6_Wh_vunpack_Vb(high);
                    a[2 * v] = Q6_Vhf_vsub_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l)), s[2 * t]), o[2 * t]);
                    a[2 * v + 1] = Q6_Vhf_vsub_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l)), s[2 * t]), o[2 * t]);
                    h[2 * v] = Q6_Vhf_vsub_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w)), s[2 * t + 1]), o[2 * t + 1]);
                    h[2 * v + 1] = Q6_Vhf_vsub_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w)), s[2 * t + 1]), o[2 * t + 1]);
                }
            }
        }
    }
}

// Per-format dequantizer of hmx_call (units -> FP16 tiles).
template <kq_encoding F> inline void kq_dequantize_entry(const unsigned char *units, int64_t count, unsigned char *target) {
    kq_dequantize_units<F>(units, count, target);
}

} // namespace hexagon
} // namespace ftt
