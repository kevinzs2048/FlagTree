"""CPY kernels with ggml semantics, for the llama.cpp HIP backend (AOT-compiled by build_cpyops.py).

All shapes / strides are by-value scalar arguments: ggml-hip captures HIP graphs, and a
device-resident struct would have to be uploaded per call (see report).

GEMV  y[n] = sum_k W[n, k] * x[k]   (ggml MUL_MAT with ne11 == 1, W quantized, x / y f32)
  Q4_0   block = 18 B (fp16 d, 16 B nibbles), 2-byte aligned -> read as u16 words (9 per block)
  Q8_0   block = 34 B (fp16 d, 32 int8),       2-byte aligned -> u16 words (17 per block)
  IQ4_XS block = 136 B / 256 values (fp16 d, u16 scales_h, u8 scales_l[4], 128 B nibbles),
         4-byte aligned -> u32 words (34 per block); one wave lane per qs word.
  ggml's mmvq quantizes x to q8_1 and uses int8 dot products; here x stays f32 (more precise).
RMS_NORM (optionally fused with MUL by a weight row, ggml's RMS_NORM+MUL fusion).
"""
import triton
import triton.language as tl

# kvalues_iq4nl packed as bytes of two u64 words (entries 0..7 and 8..15)
_KV = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
KV_LO = sum((v & 0xFF) << (8 * i) for i, v in enumerate(_KV[:8]))
KV_HI = sum((v & 0xFF) << (8 * i) for i, v in enumerate(_KV[8:]))


@triton.jit
def _f16bits_to_f32(u):
    return u.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _dot_q4_0(w, x, rows, rm, nblk, row_u16, BN: tl.constexpr, BKB: tl.constexpr):
    """[BN] dot products of block_q4_0 rows (u16 view, row_u16 = nb01 / 2) with f32 x."""
    rbase = rows.to(tl.int64) * row_u16
    t = tl.arange(0, 8)
    acc = tl.zeros([BN], tl.float32)
    for kb in range(0, nblk, BKB):
        blk = kb + tl.arange(0, BKB)
        bm = blk < nblk
        m2 = rm[:, None] & bm[None, :]
        boff = rbase[:, None] + blk[None, :] * 9  # [BN, BKB]
        d = _f16bits_to_f32(tl.load(w + boff, mask=m2, other=0))
        q = tl.load(w + boff[:, :, None] + 1 + t[None, None, :], mask=m2[:, :, None], other=0).to(tl.int32)
        xb = (blk * 32)[:, None] + 2 * t[None, :]  # [BKB, 8]
        xm = bm[:, None]
        x0 = tl.load(x + xb, mask=xm, other=0.0)
        x1 = tl.load(x + xb + 1, mask=xm, other=0.0)
        x2 = tl.load(x + xb + 16, mask=xm, other=0.0)
        x3 = tl.load(x + xb + 17, mask=xm, other=0.0)
        s = (((q & 0xF) - 8).to(tl.float32) * x0[None] + (((q >> 8) & 0xF) - 8).to(tl.float32) * x1[None] +
             (((q >> 4) & 0xF) - 8).to(tl.float32) * x2[None] + (((q >> 12) & 0xF) - 8).to(tl.float32) * x3[None])
        acc += tl.sum(tl.sum(s, axis=2) * d, axis=1)
    return acc


@triton.jit
def _dot_q8_0(w, x, rows, rm, nblk, row_u16, BN: tl.constexpr, BKB: tl.constexpr):
    """[BN] dot products of block_q8_0 rows (u16 view) with f32 x."""
    rbase = rows.to(tl.int64) * row_u16
    t = tl.arange(0, 16)
    acc = tl.zeros([BN], tl.float32)
    for kb in range(0, nblk, BKB):
        blk = kb + tl.arange(0, BKB)
        bm = blk < nblk
        m2 = rm[:, None] & bm[None, :]
        boff = rbase[:, None] + blk[None, :] * 17
        d = _f16bits_to_f32(tl.load(w + boff, mask=m2, other=0))
        q = tl.load(w + boff[:, :, None] + 1 + t[None, None, :], mask=m2[:, :, None], other=0).to(tl.int32)
        lo = ((q << 24) >> 24).to(tl.float32)  # sign-extend byte 0
        hi = ((q << 16) >> 24).to(tl.float32)  # sign-extend byte 1
        xb = (blk * 32)[:, None] + 2 * t[None, :]
        xm = bm[:, None]
        x0 = tl.load(x + xb, mask=xm, other=0.0)
        x1 = tl.load(x + xb + 1, mask=xm, other=0.0)
        s = lo * x0[None] + hi * x1[None]
        acc += tl.sum(tl.sum(s, axis=2) * d, axis=1)
    return acc


@triton.jit
def _iq4_lut(q, KV_LO: tl.constexpr, KV_HI: tl.constexpr):
    """q in [0, 16) -> kvalues_iq4nl[q] as f32 (byte select from two u64 constants)."""
    tab = tl.where(q < 8, tl.full(q.shape, KV_LO, tl.uint64), tl.full(q.shape, KV_HI, tl.uint64))
    b = ((tab >> ((q & 7) * 8).to(tl.uint64)) & 0xFF).to(tl.int32)
    return ((b << 24) >> 24).to(tl.float32)


@triton.jit
def _dot_iq4_xs(w, x, rows, rm, nblk, row_u32, BN: tl.constexpr, BKB: tl.constexpr, KV_LO: tl.constexpr,
                KV_HI: tl.constexpr):
    """[BN] dot products of block_iq4_xs rows (u32 view, row_u32 = nb01 / 4, nblk = K / 256) with f32 x.
    Word layout per block: [0] = d | scales_h << 16, [1] = scales_l[0..3], [2..33] = qs."""
    rbase = rows.to(tl.int64) * row_u32
    wi = tl.arange(0, 32)  # qs word within the block
    ib = wi // 4  # 32-value sub-block
    tt = wi % 4
    acc = tl.zeros([BN, 32], tl.float32)
    for kb in range(0, nblk, BKB):
        for bb in tl.static_range(BKB):
            blk = kb + bb
            valid = rm & (blk < nblk)
            boff = rbase + blk * 34  # [BN]
            h0 = tl.load(w + boff, mask=valid, other=0)  # [BN]
            h1 = tl.load(w + boff + 1, mask=valid, other=0)
            q = tl.load(w + boff[:, None] + 2 + wi[None, :], mask=valid[:, None], other=0)  # [BN, 32] u32
            d = _f16bits_to_f32(h0 & 0xFFFF)
            sh = (h0 >> 16).to(tl.uint32)
            ls_lo = (h1[:, None] >> ((ib // 2) * 8 + (ib % 2) * 4)[None, :].to(tl.uint32)) & 0xF
            ls_hi = (sh[:, None] >> (2 * ib)[None, :].to(tl.uint32)) & 3
            dl = d[:, None] * ((ls_lo | (ls_hi << 4)).to(tl.int32) - 32).to(tl.float32)  # [BN, 32]
            xbase = blk * 256 + ib * 32 + tt * 4  # [32]
            xok = blk < nblk
            part = tl.zeros([BN, 32], tl.float32)
            for b in tl.static_range(4):
                qlo = ((q >> (8 * b)) & 0xF).to(tl.int32)
                qhi = ((q >> (8 * b + 4)) & 0xF).to(tl.int32)
                xlo = tl.load(x + xbase + b, mask=xok, other=0.0)
                xhi = tl.load(x + xbase + 16 + b, mask=xok, other=0.0)
                part += _iq4_lut(qlo, KV_LO, KV_HI) * xlo[None, :] + _iq4_lut(qhi, KV_LO, KV_HI) * xhi[None, :]
            acc += dl * part
    return tl.sum(acc, axis=1)


@triton.jit
def _silu(g):
    return g / (1.0 + tl.exp(-g))


@triton.jit
def gemv_q4_0(w, x, y, nblk, N, row_u16, BN: tl.constexpr, BKB: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    tl.store(y + rows, _dot_q4_0(w, x, rows, rm, nblk, row_u16, BN, BKB), mask=rm)


@triton.jit
def gemv_q8_0(w, x, y, nblk, N, row_u16, BN: tl.constexpr, BKB: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    tl.store(y + rows, _dot_q8_0(w, x, rows, rm, nblk, row_u16, BN, BKB), mask=rm)


@triton.jit
def gemv_iq4_xs(w, x, y, nblk, N, row_u32, BN: tl.constexpr, BKB: tl.constexpr, KV_LO: tl.constexpr,
                KV_HI: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    tl.store(y + rows, _dot_iq4_xs(w, x, rows, rm, nblk, row_u32, BN, BKB, KV_LO, KV_HI), mask=rm)


# ggml's MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU) fusion: y = silu(Wg x) * (Wu x), one pass over x
@triton.jit
def gemv_glu_q4_0(wg, wu, x, y, nblk, N, row_u16, BN: tl.constexpr, BKB: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    g = _dot_q4_0(wg, x, rows, rm, nblk, row_u16, BN, BKB)
    u = _dot_q4_0(wu, x, rows, rm, nblk, row_u16, BN, BKB)
    tl.store(y + rows, _silu(g) * u, mask=rm)


@triton.jit
def gemv_glu_q8_0(wg, wu, x, y, nblk, N, row_u16, BN: tl.constexpr, BKB: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    g = _dot_q8_0(wg, x, rows, rm, nblk, row_u16, BN, BKB)
    u = _dot_q8_0(wu, x, rows, rm, nblk, row_u16, BN, BKB)
    tl.store(y + rows, _silu(g) * u, mask=rm)


@triton.jit
def gemv_glu_iq4_xs(wg, wu, x, y, nblk, N, row_u32, BN: tl.constexpr, BKB: tl.constexpr, KV_LO: tl.constexpr,
                    KV_HI: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    g = _dot_iq4_xs(wg, x, rows, rm, nblk, row_u32, BN, BKB, KV_LO, KV_HI)
    u = _dot_iq4_xs(wu, x, rows, rm, nblk, row_u32, BN, BKB, KV_LO, KV_HI)
    tl.store(y + rows, _silu(g) * u, mask=rm)


@triton.jit
def rms_norm_f32(x, wt, y, ncols, nrows, sx_row, sy_row, sw_row, w_rows, eps, BLOCK: tl.constexpr,
                 HAS_W: tl.constexpr):
    """y[r] = x[r] / sqrt(mean(x[r]^2) + eps) (* wt[r % w_rows] if HAS_W). Strides in elements."""
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    cm = c < ncols
    v = tl.load(x + r.to(tl.int64) * sx_row + c, mask=cm, other=0.0)
    scale = tl.math.rsqrt(tl.sum(v * v, axis=0) / ncols + eps)  # as ggml: rsqrtf(mean + eps)
    o = scale * v
    if HAS_W:
        o = o * tl.load(wt + (r % w_rows).to(tl.int64) * sw_row + c, mask=cm, other=0.0)
    tl.store(y + r.to(tl.int64) * sy_row + c, o, mask=cm)


# ---------------------------------------------------------------------------------------------
# v2: ggml's algorithm in the DSL -- x quantized to int8 per 32 values (q8_1: d = amax / 127,
# s = d * sum(q)), then int8 dot products (v_dot4_i32_iu8) and byte-select table lookups
# (v_perm_b32), both emitted with tl.inline_asm_elementwise. Same math as ggml's mmvq.
# ---------------------------------------------------------------------------------------------
@triton.jit
def _perm(a, b, sel):
    """v_perm_b32: byte k of result = byte sel[k] of the 8-byte value {a (bytes 4..7), b (bytes 0..3)}."""
    return tl.inline_asm_elementwise("v_perm_b32 $0, $1, $2, $3", "=v,v,v,v", [a, b, sel], dtype=tl.uint32,
                                     is_pure=True, pack=1)


@triton.jit
def _dot4(a, b, c):
    """signed int8x4 . int8x4 + c (v_dot4_i32_iu8 with both operands signed, as ggml's dp4a on RDNA3)."""
    return tl.inline_asm_elementwise("v_dot4_i32_iu8 $0, $1, $2, $3 neg_lo:[1,1,0]", "=v,v,v,v", [a, b, c],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def quantize_x_q8(x, xq, xd, xs, K, NB: tl.constexpr):
    """x f32 [K] -> xq int8 [K], xd f32 [K/32] (scale), xs f32 [K/32] (scale * sum of quants)."""
    b = tl.program_id(0) * NB + tl.arange(0, NB)
    e = tl.arange(0, 32)
    off = b[:, None] * 32 + e[None, :]
    m = off < K
    v = tl.load(x + off, mask=m, other=0.0)
    amax = tl.max(tl.abs(v), axis=1)
    d = tl.math.div_rn(amax, tl.full(amax.shape, 127.0, tl.float32))  # as ggml: d = amax / 127.0f
    dd = tl.where(d > 0, d, 1.0)
    # as ggml: q = amax == 0 ? 0 : roundf(xi / d), correctly rounded division, round half away from zero
    q = tl.where(d[:, None] > 0, tl.extra.hip.libdevice.round(tl.math.div_rn(v, dd[:, None])), 0.0).to(tl.int32)
    tl.store(xq + off, q.to(tl.int8), mask=m)
    bm = b * 32 < K
    tl.store(xd + b, d, mask=bm)
    tl.store(xs + b, d * tl.sum(q, axis=1).to(tl.float32), mask=bm)


@triton.jit
def _lut16(q, T0: tl.constexpr, T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr):
    """ggml get_int_from_table_16 (HIP): 4 nibble indices per byte lane -> 4 table bytes, for the low (even)
    and the high (odd) nibbles of each byte of q."""
    t0 = tl.full(q.shape, T0, tl.uint32)
    t1 = tl.full(q.shape, T1, tl.uint32)
    t2 = tl.full(q.shape, T2, tl.uint32)
    t3 = tl.full(q.shape, T3, tl.uint32)
    qe = q
    qo = q >> 4
    se = qe & 0x07070707
    so = qo & 0x07070707
    ve_lo = _perm(t1, t0, se)
    vo_lo = _perm(t1, t0, so)
    ve_hi = _perm(t3, t2, se)
    vo_hi = _perm(t3, t2, so)
    me = 0x03020100 | ((qe & 0x08080808) >> 1)
    mo = 0x03020100 | ((qo & 0x08080808) >> 1)
    return _perm(ve_hi, ve_lo, me), _perm(vo_hi, vo_lo, mo)


@triton.jit
def _dot_iq4_xs_i8(w, xq32, xd, rows, rm, nblk, row_u32, BN: tl.constexpr, T0: tl.constexpr, T1: tl.constexpr,
                   T2: tl.constexpr, T3: tl.constexpr):
    """one wave lane per qs word (32 per block); xq32 = int8 x viewed as int32 words."""
    rbase = rows.to(tl.int64) * row_u32
    wi = tl.arange(0, 32)
    ib = wi // 4
    tt = wi % 4
    acc = tl.zeros([BN, 32], tl.float32)
    for blk in range(0, nblk):
        boff = rbase + blk * 34
        h0 = tl.load(w + boff, mask=rm, other=0)
        h1 = tl.load(w + boff + 1, mask=rm, other=0)
        q = tl.load(w + boff[:, None] + 2 + wi[None, :], mask=rm[:, None], other=0).to(tl.uint32)
        xlo = tl.load(xq32 + blk * 64 + ib * 8 + tt)
        xhi = tl.load(xq32 + blk * 64 + ib * 8 + 4 + tt)
        ve, vo = _lut16(q, T0, T1, T2, T3)
        sumi = _dot4(ve.to(tl.int32, bitcast=True), xlo[None, :], tl.zeros([BN, 32], tl.int32))
        sumi = _dot4(vo.to(tl.int32, bitcast=True), xhi[None, :], sumi)
        d = _f16bits_to_f32(h0 & 0xFFFF)
        sh = (h0 >> 16).to(tl.uint32)
        ls_lo = (h1[:, None].to(tl.uint32) >> ((ib // 2) * 8 + (ib % 2) * 4)[None, :].to(tl.uint32)) & 0xF
        ls_hi = (sh[:, None] >> (2 * ib)[None, :].to(tl.uint32)) & 3
        ls = (ls_lo | (ls_hi << 4)).to(tl.int32) - 32
        dx = tl.load(xd + blk * 8 + ib)
        acc += (d[:, None] * dx[None, :]) * (sumi * ls).to(tl.float32)
    return tl.sum(acc, axis=1)


@triton.jit
def gemv_iq4_xs_i8(w, xq32, xd, y, nblk, N, row_u32, BN: tl.constexpr, T0: tl.constexpr, T1: tl.constexpr,
                   T2: tl.constexpr, T3: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    tl.store(y + rows, _dot_iq4_xs_i8(w, xq32, xd, rows, rm, nblk, row_u32, BN, T0, T1, T2, T3), mask=rm)


# ggml's MUL_MAT + ADD fusion (bias, or the residual add right after a projection): y = W x + b
@triton.jit
def gemv_add_iq4_xs_i8(w, xq32, xd, b, y, nblk, N, row_u32, BN: tl.constexpr, T0: tl.constexpr, T1: tl.constexpr,
                       T2: tl.constexpr, T3: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    acc = _dot_iq4_xs_i8(w, xq32, xd, rows, rm, nblk, row_u32, BN, T0, T1, T2, T3)
    tl.store(y + rows, acc + tl.load(b + rows, mask=rm, other=0.0), mask=rm)


@triton.jit
def gemv_glu_iq4_xs_i8(wg, wu, xq32, xd, y, nblk, N, row_u32, BN: tl.constexpr, T0: tl.constexpr, T1: tl.constexpr,
                       T2: tl.constexpr, T3: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    g = _dot_iq4_xs_i8(wg, xq32, xd, rows, rm, nblk, row_u32, BN, T0, T1, T2, T3)
    u = _dot_iq4_xs_i8(wu, xq32, xd, rows, rm, nblk, row_u32, BN, T0, T1, T2, T3)
    tl.store(y + rows, _silu(g) * u, mask=rm)


# kvalues_iq4nl as four little-endian u32 words
_KVB = bytes((v & 0xFF) for v in _KV)
KVW = [int.from_bytes(_KVB[4 * i:4 * i + 4], "little") for i in range(4)]


# ---------------------------------------------------------------------------------------------
# FLASH_ATTN_EXT, decode (one query token): ggml layout, f16 K/V (token stride / head stride in
# elements), optional f16 mask row, any GQA group G <= 16 (padded to 16 rows for tl.dot).
# Same algorithm as the CPY paged decode: grid (kv_head, split); tl.dot + online softmax over
# T-token tiles; split partials merged in-kernel by the last workgroup (acq_rel ticket), which
# resets its counter. Scratch (partials, counters) comes from the caller (ggml pool + memset).
# ---------------------------------------------------------------------------------------------
@triton.jit
def fa_decode_f16(q, k, v, mask, out, part_o, part_ml, counters, n_kv, split_tok, nsplit, q_head_stride, k_tok,
                  k_head, v_tok, v_head, scale_log2, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                  T: tl.constexpr, HAS_MASK: tl.constexpr, GM: tl.constexpr, CH: tl.constexpr = 8,
                  ABL_NOMERGE: tl.constexpr = False):
    """GM = next_pow2(G) <= GP: partials keep GM rows only (the padding rows of tl.dot are not stored)."""
    LOG2E: tl.constexpr = 1.4426950408889634
    h = tl.program_id(0)
    s = tl.program_id(1)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    gm = g < G
    qt = tl.load(q + (h * G + g).to(tl.int64)[:, None] * q_head_stride + d[None, :], mask=gm[:, None], other=0.0)
    qt = (qt * scale_log2).to(tl.float16)
    t0 = s * split_tok
    t1 = tl.minimum(t0 + split_tok, n_kv)
    m_i = tl.full([GP], -float("inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    tt = tl.arange(0, T)
    kb = k + h.to(tl.int64) * k_head
    vb = v + h.to(tl.int64) * v_head
    for tb in range(t0, t1, T):
        t = tb + tt
        tm = t < t1
        kt = tl.load(kb + t.to(tl.int64)[:, None] * k_tok + d[None, :], mask=tm[:, None], other=0.0)
        sc = tl.dot(qt, tl.trans(kt))  # [GP, T], log2 units
        if HAS_MASK:
            sc += tl.load(mask + t, mask=tm, other=0.0).to(tl.float32)[None, :] * LOG2E
        sc = tl.where(tm[None, :], sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)  # a tile fully masked by -inf so far
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(sc - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vt = tl.load(vb + t.to(tl.int64)[:, None] * v_tok + d[None, :], mask=tm[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt)
        m_i = m_new
    o_off = (h * G + g)[:, None] * D + d[None, :]
    if nsplit == 1:
        tl.store(out + o_off, acc / l_i[:, None], mask=gm[:, None])
    else:
        po = part_o + ((h * nsplit + s) * GM).to(tl.int64) * D
        pml = part_ml + (h * nsplit + s) * 2 * GM
        keep = g < GM
        tl.store(po + g[:, None] * D + d[None, :], acc, mask=keep[:, None])
        tl.store(pml + g, m_i, mask=keep)
        tl.store(pml + GM + g, l_i, mask=keep)
        ticket = tl.atomic_add(counters + h, 1, sem="acq_rel")
        if ABL_NOMERGE:  # ablation only (wrong result): every split resets the counter, nobody merges
            if ticket == nsplit - 1:
                tl.store(counters + h, 0)
        elif ticket == nsplit - 1:
            gg = tl.arange(0, GM)
            bo = part_o + (h * nsplit * GM).to(tl.int64) * D
            bml = part_ml + h * nsplit * 2 * GM
            cj = tl.arange(0, CH)
            M = tl.full([GM], -float("inf"), tl.float32)
            for i0 in range(0, nsplit, CH):
                mm = tl.load(bml + (i0 + cj)[:, None] * 2 * GM + gg[None, :], mask=(i0 + cj)[:, None] < nsplit,
                             other=-float("inf"))
                M = tl.maximum(M, tl.max(mm, axis=0))
            Ms = tl.where(M == -float("inf"), 0.0, M)
            S = tl.zeros([GM], tl.float32)
            O = tl.zeros([GM, D], tl.float32)
            for i0 in range(0, nsplit, CH):
                im = (i0 + cj) < nsplit
                mm = tl.load(bml + (i0 + cj)[:, None] * 2 * GM + gg[None, :], mask=im[:, None], other=-float("inf"))
                ll = tl.load(bml + (i0 + cj)[:, None] * 2 * GM + GM + gg[None, :], mask=im[:, None], other=0.0)
                w = tl.exp2(mm - Ms[None, :])
                S += tl.sum(w * ll, axis=0)
                pt = tl.load(bo + ((i0 + cj)[:, None, None] * GM + gg[None, :, None]).to(tl.int64) * D + d[None, None, :],
                             mask=im[:, None, None], other=0.0)
                O += tl.sum(w[:, :, None] * pt, axis=0)
            oo = (h * G + gg)[:, None] * D + d[None, :]
            tl.store(out + oo, O / S[:, None], mask=(gg < G)[:, None])
            tl.store(counters + h, 0)


# FA decode v2: the split kernel only writes partials (no ticket, no in-kernel merge); a separate combine
# kernel merges them with one program per (kv_head, query row) -- the in-kernel merge by the last
# workgroup was a serial, latency-bound tail (ablation: 30% of the time at n_kv = 512).
@triton.jit
def fa_decode_f16_split(q, k, v, mask, out, part_o, part_ml, n_kv, split_tok, nsplit, q_head_stride, k_tok, k_head,
                        v_tok, v_head, scale_log2, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, T: tl.constexpr,
                        HAS_MASK: tl.constexpr, GM: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    h = tl.program_id(0)
    s = tl.program_id(1)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    gm = g < G
    qt = tl.load(q + (h * G + g).to(tl.int64)[:, None] * q_head_stride + d[None, :], mask=gm[:, None], other=0.0)
    qt = (qt * scale_log2).to(tl.float16)
    t0 = s * split_tok
    t1 = tl.minimum(t0 + split_tok, n_kv)
    m_i = tl.full([GP], -float("inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    tt = tl.arange(0, T)
    kb = k + h.to(tl.int64) * k_head
    vb = v + h.to(tl.int64) * v_head
    for tb in range(t0, t1, T):
        t = tb + tt
        tm = t < t1
        if HAS_MASK:
            mrow = tl.load(mask + t, mask=tm, other=float("-inf")).to(tl.float32)
            live = tl.max(mrow, axis=0) > float("-inf")  # llama.cpp pads n_kv; skip tiles masked out entirely
        else:
            mrow = tl.zeros([T], tl.float32)
            live = tb < t1
        if live:
            kt = tl.load(kb + t.to(tl.int64)[:, None] * k_tok + d[None, :], mask=tm[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt)) + mrow[None, :] * LOG2E
            sc = tl.where(tm[None, :], sc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(sc - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(vb + t.to(tl.int64)[:, None] * v_tok + d[None, :], mask=tm[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt)
            m_i = m_new
    if nsplit == 1:
        tl.store(out + (h * G + g)[:, None] * D + d[None, :], acc / l_i[:, None], mask=gm[:, None])
    else:
        keep = g < GM
        po = part_o + ((h * nsplit + s) * GM).to(tl.int64) * D
        pml = part_ml + (h * nsplit + s) * 2 * GM
        tl.store(po + g[:, None] * D + d[None, :], acc, mask=keep[:, None])
        tl.store(pml + g, m_i, mask=keep)
        tl.store(pml + GM + g, l_i, mask=keep)


@triton.jit
def fa_combine(part_o, part_ml, out, nsplit, G: tl.constexpr, GM: tl.constexpr, D: tl.constexpr, CH: tl.constexpr):
    """program (kv_head h, row g): out[h*G+g] = sum_s w_s O_s / sum_s w_s l_s, w_s = exp2(m_s - max m)."""
    h = tl.program_id(0) // G
    g = tl.program_id(0) % G
    d = tl.arange(0, D)
    c = tl.arange(0, CH)
    mbase = part_ml + h * nsplit * 2 * GM + g
    M = tl.full([CH], -float("inf"), tl.float32)
    for i0 in range(0, nsplit, CH):
        M = tl.maximum(M, tl.load(mbase + (i0 + c) * 2 * GM, mask=(i0 + c) < nsplit, other=-float("inf")))
    Mx = tl.max(M, axis=0)
    Mx = tl.where(Mx == -float("inf"), 0.0, Mx)
    S = tl.zeros([CH], tl.float32)
    O = tl.zeros([CH, D], tl.float32)
    obase = part_o + (h * nsplit * GM + g).to(tl.int64) * D
    for i0 in range(0, nsplit, CH):
        im = (i0 + c) < nsplit
        w = tl.exp2(tl.load(mbase + (i0 + c) * 2 * GM, mask=im, other=-float("inf")) - Mx)
        S += w * tl.load(mbase + (i0 + c) * 2 * GM + GM, mask=im, other=0.0)
        O += w[:, None] * tl.load(obase + ((i0 + c) * GM).to(tl.int64)[:, None] * D + d[None, :], mask=im[:, None], other=0.0)
    tl.store(out + (h * G + g) * D + d, tl.sum(O, axis=0) / tl.sum(S, axis=0))


# ---------------------------------------------------------------------------------------------
# Prefill GEMM: Y[t, n] = sum_k W[n, k] X[t, k], W IQ4_XS, X quantized to int8 per 32 (as for the
# GEMV; ggml's mmq does the same with q8_1). Per 32-value sub-block: int8 W tile [BN, 32] (LUT via
# v_perm) . int8 X tile [32, BT] with tl.dot (WMMA iu8 on gfx11) -> int32, rescaled by
# d_w * (ls - 32) * d_x and accumulated in f32 -- the structure of ggml's mmq.
# Byte layout of a sub-block: byte j holds element j (low nibble) and j + 16 (high nibble); the W tile
# is built as [lo bytes | hi bytes] interleaved per element pair, and X is loaded with the same order.
# ---------------------------------------------------------------------------------------------
@triton.jit
def _bytes4(u):
    """u32 [R, C] -> int8 [R, 4C] in little-endian byte order (byte j of word c at column 4c + j)."""
    b0 = (u & 0xFF).to(tl.int8)
    b1 = ((u >> 8) & 0xFF).to(tl.int8)
    b2 = ((u >> 16) & 0xFF).to(tl.int8)
    b3 = ((u >> 24) & 0xFF).to(tl.int8)
    # tl.join adds a trailing axis: join(join(b0, b2), join(b1, b3))[.., k, m] = byte 2k + m
    j = tl.join(tl.join(b0, b2), tl.join(b1, b3))
    return tl.reshape(j, [u.shape[0], u.shape[1] * 4])


@triton.jit
def gemm_iq4_xs_i8(w, xq, xd, y, nblk, N, M, row_u32, x_row, y_row, BN: tl.constexpr, BT: tl.constexpr,
                   T0: tl.constexpr, T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr):
    """w: u32 view of IQ4_XS rows; xq: int8 [M, x_row] activations; xd: f32 [M, K/32] scales; y f32 [M, y_row]."""
    pn = tl.program_id(0)
    pt = tl.program_id(1)
    rows = pn * BN + tl.arange(0, BN)
    rm = rows < N
    toks = pt * BT + tl.arange(0, BT)
    tm = toks < M
    rbase = rows.to(tl.int64) * row_u32
    t4 = tl.arange(0, 4)
    # position p in the 32-wide tile <-> element: p = 2 i + c, c = 0 -> i (low nibbles), c = 1 -> 16 + i
    p = tl.arange(0, 32)
    elem = (p // 2) + 16 * (p % 2)
    nkb = x_row // 32
    acc = tl.zeros([BN, BT], tl.float32)
    for blk in range(0, nblk):
        boff = rbase + blk * 34
        h0 = tl.load(w + boff, mask=rm, other=0)
        h1 = tl.load(w + boff + 1, mask=rm, other=0).to(tl.uint32)
        d = _f16bits_to_f32(h0 & 0xFFFF)
        sh = (h0 >> 16).to(tl.uint32)
        for ib in tl.static_range(8):
            q = tl.load(w + boff[:, None] + 2 + ib * 4 + t4[None, :], mask=rm[:, None], other=0).to(tl.uint32)  # [BN, 4]
            ve, vo = _lut16(q, T0, T1, T2, T3)
            wlo = _bytes4(ve)  # [BN, 16]: elements 0..15 of the sub-block
            whi = _bytes4(vo)  # [BN, 16]: elements 16..31
            wt = tl.reshape(tl.join(wlo, whi), [BN, 32])  # column 2i + c
            kidx = blk * 256 + ib * 32 + elem
            xt = tl.load(xq + toks.to(tl.int64)[None, :] * x_row + kidx[:, None], mask=tm[None, :], other=0)  # [32, BT]
            prod = tl.dot(wt, xt, out_dtype=tl.int32)
            ls = (((h1 >> ((ib // 2) * 8 + (ib % 2) * 4)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)).to(tl.int32) - 32
            dx = tl.load(xd + toks * nkb + blk * 8 + ib, mask=tm, other=0.0)
            acc += prod.to(tl.float32) * ((d * ls.to(tl.float32))[:, None] * dx[None, :])
    tl.store(y + toks.to(tl.int64)[None, :] * y_row + rows[:, None], acc, mask=rm[:, None] & tm[None, :])


@triton.jit
def quantize_rows_q8(x, xq, xd, K, x_row, xq_row, NB: tl.constexpr):
    """x f32 [M, x_row] -> xq int8 [M, xq_row] and xd [M, K/32] (ggml q8 rounding), program = (row, NB blocks)."""
    r = tl.program_id(1)
    b = tl.program_id(0) * NB + tl.arange(0, NB)
    e = tl.arange(0, 32)
    off = b[:, None] * 32 + e[None, :]
    m = off < K
    v = tl.load(x + r.to(tl.int64) * x_row + off, mask=m, other=0.0)
    amax = tl.max(tl.abs(v), axis=1)
    d = tl.math.div_rn(amax, tl.full(amax.shape, 127.0, tl.float32))
    dd = tl.where(d > 0, d, 1.0)
    q = tl.where(d[:, None] > 0, tl.extra.hip.libdevice.round(tl.math.div_rn(v, dd[:, None])), 0.0).to(tl.int32)
    tl.store(xq + r.to(tl.int64) * xq_row + off, q.to(tl.int8), mask=m)
    tl.store(xd + r * (K // 32) + b, d, mask=b * 32 < K)


# Prefill GEMM v2: dequantize a whole IQ4_XS block (256 values) of BN rows to f16 in registers and use
# f16 WMMA with f32 accumulation (activations f16). No per-32 rescaling of the accumulator, no nibble
# permutation: element order is restored by building the tile as [sub-block, lo|hi, 16] -> reshape.
@triton.jit
def gemm_iq4_xs_f16(w, x, y, nblk, N, M, row_u32, x_row, y_row, BN: tl.constexpr, BT: tl.constexpr,
                    KV_LO: tl.constexpr, KV_HI: tl.constexpr):
    """w: u32 view of IQ4_XS rows; x: f16 [M, x_row]; y: f32 [M, y_row] (ggml dst layout: token-major)."""
    pn = tl.program_id(0)
    pt = tl.program_id(1)
    rows = pn * BN + tl.arange(0, BN)
    rm = rows < N
    toks = pt * BT + tl.arange(0, BT)
    tm = toks < M
    rbase = rows.to(tl.int64) * row_u32
    # one u32 word per (sub-block ib, word t): 4 bytes -> elements 32ib + 4t + j (lo) and 32ib + 16 + 4t + j (hi)
    wi = tl.arange(0, 32)
    ib = wi // 4
    kk = tl.arange(0, 256)
    acc = tl.zeros([BN, BT], tl.float32)
    for blk in range(0, nblk):
        boff = rbase + blk * 34
        h0 = tl.load(w + boff, mask=rm, other=0)
        h1 = tl.load(w + boff + 1, mask=rm, other=0).to(tl.uint32)
        q = tl.load(w + boff[:, None] + 2 + wi[None, :], mask=rm[:, None], other=0).to(tl.uint32)  # [BN, 32]
        d = _f16bits_to_f32(h0 & 0xFFFF)
        sh = (h0 >> 16).to(tl.uint32)
        ls = (((h1[:, None] >> ((ib // 2) * 8 + (ib % 2) * 4)[None, :].to(tl.uint32)) & 0xF) |
              (((sh[:, None] >> (2 * ib)[None, :].to(tl.uint32)) & 3) << 4)).to(tl.int32) - 32
        dl = d[:, None] * ls.to(tl.float32)  # [BN, 32] per word
        v0 = dl * _iq4_lut(((q >> 0) & 0xF).to(tl.int32), KV_LO, KV_HI)
        v1 = dl * _iq4_lut(((q >> 8) & 0xF).to(tl.int32), KV_LO, KV_HI)
        v2 = dl * _iq4_lut(((q >> 16) & 0xF).to(tl.int32), KV_LO, KV_HI)
        v3 = dl * _iq4_lut(((q >> 24) & 0xF).to(tl.int32), KV_LO, KV_HI)
        u0 = dl * _iq4_lut(((q >> 4) & 0xF).to(tl.int32), KV_LO, KV_HI)
        u1 = dl * _iq4_lut(((q >> 12) & 0xF).to(tl.int32), KV_LO, KV_HI)
        u2 = dl * _iq4_lut(((q >> 20) & 0xF).to(tl.int32), KV_LO, KV_HI)
        u3 = dl * _iq4_lut(((q >> 28) & 0xF).to(tl.int32), KV_LO, KV_HI)
        # lo[BN, 32 words, 4 j] -> element 32ib + 4t + j ; hi -> + 16
        lo4 = tl.join(tl.join(v0, v2), tl.join(v1, v3))  # [BN, 32, 2, 2] -> j = 2a + b
        hi4 = tl.join(tl.join(u0, u2), tl.join(u1, u3))
        lo16 = tl.reshape(lo4, [BN, 8, 16])  # [BN, ib, 4t + j]
        hi16 = tl.reshape(hi4, [BN, 8, 16])
        wt = tl.reshape(tl.join(lo16, hi16), [BN, 8, 16, 2])  # [BN, ib, i, half]
        wt = tl.reshape(tl.permute(wt, (0, 1, 3, 2)), [BN, 256]).to(tl.float16)  # element 32ib + 16half + i
        xt = tl.load(x + toks.to(tl.int64)[None, :] * x_row + (blk * 256 + kk)[:, None], mask=tm[None, :], other=0.0)
        acc = tl.dot(wt, xt, acc)
    tl.store(y + toks.to(tl.int64)[None, :] * y_row + rows[:, None], acc, mask=rm[:, None] & tm[None, :])


# Prefill GEMM v3: as v2, but the table lookup is ggml's v_perm byte select (4 values per instruction,
# _lut16) instead of a per-value 64-bit shift + select (v2 spent ~15 VALU per weight on dequant).
@triton.jit
def gemm_iq4_xs_f16p(w, x, y, nblk, N, M, row_u32, x_row, y_row, BN: tl.constexpr, BT: tl.constexpr,
                     T0: tl.constexpr, T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr):
    pn = tl.program_id(0)
    pt = tl.program_id(1)
    rows = pn * BN + tl.arange(0, BN)
    rm = rows < N
    toks = pt * BT + tl.arange(0, BT)
    tm = toks < M
    rbase = rows.to(tl.int64) * row_u32
    wi = tl.arange(0, 32)
    ib = wi // 4
    kk = tl.arange(0, 256)
    acc = tl.zeros([BN, BT], tl.float32)
    for blk in range(0, nblk):
        boff = rbase + blk * 34
        h0 = tl.load(w + boff, mask=rm, other=0)
        h1 = tl.load(w + boff + 1, mask=rm, other=0).to(tl.uint32)
        q = tl.load(w + boff[:, None] + 2 + wi[None, :], mask=rm[:, None], other=0).to(tl.uint32)  # [BN, 32]
        d = _f16bits_to_f32(h0 & 0xFFFF)
        sh = (h0 >> 16).to(tl.uint32)
        ls = (((h1[:, None] >> ((ib // 2) * 8 + (ib % 2) * 4)[None, :].to(tl.uint32)) & 0xF) |
              (((sh[:, None] >> (2 * ib)[None, :].to(tl.uint32)) & 3) << 4)).to(tl.int32) - 32
        dl = (d[:, None] * ls.to(tl.float32)).to(tl.float16)  # [BN, 32]
        ve, vo = _lut16(q, T0, T1, T2, T3)  # 4 int8 table values per word (lo nibbles / hi nibbles)
        lo = _bytes4(ve).to(tl.float16)  # [BN, 128]: word t -> columns 4t .. 4t + 3
        hi = _bytes4(vo).to(tl.float16)
        lo = tl.reshape(tl.reshape(lo, [BN, 32, 4]) * dl[:, :, None], [BN, 8, 16])  # [BN, ib, 4t + j]
        hi = tl.reshape(tl.reshape(hi, [BN, 32, 4]) * dl[:, :, None], [BN, 8, 16])
        wt = tl.reshape(tl.permute(tl.reshape(tl.join(lo, hi), [BN, 8, 16, 2]), (0, 1, 3, 2)), [BN, 256])
        xt = tl.load(x + toks.to(tl.int64)[None, :] * x_row + (blk * 256 + kk)[:, None], mask=tm[None, :], other=0.0)
        acc = tl.dot(wt, xt, acc)
    tl.store(y + toks.to(tl.int64)[None, :] * y_row + rows[:, None], acc, mask=rm[:, None] & tm[None, :])


# int8 (ggml-algorithm) GEMV for Q8_0 / Q4_0: blocks are 2-byte aligned, so qs words are assembled
# from two u16 loads (ggml get_int_b2); one wave lane per qs word.
@triton.jit
def _dot_q8_0_i8(w, xq32, xd, rows, rm, nblk, row_u16, BN: tl.constexpr):
    rbase = rows.to(tl.int64) * row_u16
    wi = tl.arange(0, 32)
    bo = wi // 8  # 4 blocks per step, 8 words each
    t = wi % 8
    acc = tl.zeros([BN, 32], tl.float32)
    for b0 in range(0, nblk, 4):
        blk = b0 + bo
        ok = blk < nblk
        m2 = rm[:, None] & ok[None, :]
        base = rbase[:, None] + (blk * 17)[None, :]
        lo = tl.load(w + base + 1 + 2 * t[None, :], mask=m2, other=0).to(tl.uint32)
        hi = tl.load(w + base + 2 + 2 * t[None, :], mask=m2, other=0).to(tl.uint32)
        q = (lo | (hi << 16)).to(tl.int32, bitcast=True)
        dw = _f16bits_to_f32(tl.load(w + base, mask=m2, other=0))
        xw = tl.load(xq32 + blk * 8 + t, mask=ok, other=0)
        dx = tl.load(xd + blk, mask=ok, other=0.0)
        sumi = _dot4(q, xw[None, :], tl.zeros([BN, 32], tl.int32))
        acc += (dw * dx[None, :]) * sumi.to(tl.float32)
    return tl.sum(acc, axis=1)


@triton.jit
def _dot_q4_0_i8(w, xq32, xd, xs, rows, rm, nblk, row_u16, BN: tl.constexpr):
    rbase = rows.to(tl.int64) * row_u16
    wi = tl.arange(0, 32)
    bo = wi // 4  # 8 blocks per step, 4 words each
    t = wi % 4
    acc = tl.zeros([BN, 32], tl.float32)
    for b0 in range(0, nblk, 8):
        blk = b0 + bo
        ok = blk < nblk
        m2 = rm[:, None] & ok[None, :]
        base = rbase[:, None] + (blk * 9)[None, :]
        lo = tl.load(w + base + 1 + 2 * t[None, :], mask=m2, other=0).to(tl.uint32)
        hi = tl.load(w + base + 2 + 2 * t[None, :], mask=m2, other=0).to(tl.uint32)
        q = lo | (hi << 16)
        vlo = (q & 0x0F0F0F0F).to(tl.int32, bitcast=True)  # elements 4t + j, values 0..15
        vhi = ((q >> 4) & 0x0F0F0F0F).to(tl.int32, bitcast=True)  # elements 16 + 4t + j
        dw = _f16bits_to_f32(tl.load(w + base, mask=m2, other=0))
        xlo = tl.load(xq32 + blk * 8 + t, mask=ok, other=0)
        xhi = tl.load(xq32 + blk * 8 + 4 + t, mask=ok, other=0)
        dx = tl.load(xd + blk, mask=ok, other=0.0)
        sx = tl.load(xs + blk, mask=ok & (t == 0), other=0.0)  # the -8 offset correction once per block
        sumi = _dot4(vlo, xlo[None, :], tl.zeros([BN, 32], tl.int32))
        sumi = _dot4(vhi, xhi[None, :], sumi)
        acc += dw * (dx[None, :] * sumi.to(tl.float32) - 8.0 * sx[None, :])
    return tl.sum(acc, axis=1)


@triton.jit
def gemv_q8_0_i8(w, xq32, xd, y, nblk, N, row_u16, BN: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    tl.store(y + rows, _dot_q8_0_i8(w, xq32, xd, rows, rm, nblk, row_u16, BN), mask=rm)


@triton.jit
def gemv_q4_0_i8(w, xq32, xd, xs, y, nblk, N, row_u16, BN: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    tl.store(y + rows, _dot_q4_0_i8(w, xq32, xd, xs, rows, rm, nblk, row_u16, BN), mask=rm)


# ---------------------------------------------------------------------------------------------
# GATED_DELTA_NET, one token per sequence, scalar gate (ggml semantics, state stored transposed:
# M[col][i] = S[i][col], row `col` contiguous):  kv = S^T k ; delta = (v - g kv) beta ;
# S' = g S + k delta^T ; out = (S'^T q) * scale, g = exp(gate). One program = (head, seq, BC columns).
# ---------------------------------------------------------------------------------------------
@triton.jit
def gdn_decode(q, k, v, gate, beta, s_in, out, s_out, H, neqk1, rq3, sq1, sq3, sv1, sv3, sb1, sb3, scale,
               S: tl.constexpr, BC: tl.constexpr):
    h = tl.program_id(0)
    seq = tl.program_id(1)
    cb = tl.program_id(2)
    cols = cb * BC + tl.arange(0, BC)
    i = tl.arange(0, S)
    iq1 = h % neqk1
    iq3 = seq // rq3
    kt = tl.load(k + iq3.to(tl.int64) * sq3 + iq1 * sq1 + i)
    qt = tl.load(q + iq3.to(tl.int64) * sq3 + iq1 * sq1 + i)
    base = (seq * H + h).to(tl.int64) * S * S
    st = tl.load(s_in + base + cols[:, None] * S + i[None, :])  # [BC, S]
    gb = seq.to(tl.int64) * sb3 + h * sb1
    g = tl.exp(tl.load(gate + gb))
    b = tl.load(beta + gb)
    vv = tl.load(v + seq.to(tl.int64) * sv3 + h * sv1 + cols)
    kv = tl.sum(st * kt[None, :], axis=1)
    delta = (vv - g * kv) * b
    st = g * st + kt[None, :] * delta[:, None]
    tl.store(out + (seq * H + h).to(tl.int64) * S + cols, tl.sum(st * qt[None, :], axis=1) * scale)
    tl.store(s_out + base + cols[:, None] * S + i[None, :], st)


# ---------------------------------------------------------------------------------------------
# Prefill GEMM v4. Lessons from the plain f16 GEMM ceiling (30.4 TFLOPS = 93% of hipBLAS when written
# right, 10.7 when the addresses were recomputed with int64 multiplies every iteration):
#  * pointers advance by increments (W += 34 words, X += 256 per block), grouped 1-D grid;
#  * X is converted to f16 once and stored in the IQ4 nibble order (pair (lo_i, hi_i) of a sub-block
#    adjacent), so the dequantized W tile is join(lo, hi) -> reshape, no permute, and X loads stay
#    contiguous; the dot over the permuted K axis gives the same result.
# ---------------------------------------------------------------------------------------------
@triton.jit
def x_to_f16_iq4order(x, xp, K, x_row, BK: tl.constexpr):
    """x f32 [M, x_row] -> xp f16 [M, K]: within every 32 values, position 2i + c holds element 16c + i."""
    r = tl.program_id(1)
    p = tl.program_id(0) * BK + tl.arange(0, BK)
    src = (p // 32) * 32 + (p % 2) * 16 + (p % 32) // 2
    v = tl.load(x + r.to(tl.int64) * x_row + src, mask=p < K, other=0.0)
    tl.store(xp + r.to(tl.int64) * K + p, v.to(tl.float16), mask=p < K)


@triton.jit
def gemm_iq4_xs_v4(w, xp, y, nblk, N, M, row_u32, y_row, BN: tl.constexpr, BT: tl.constexpr, GROUP: tl.constexpr,
                   T0: tl.constexpr, T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    nt = tl.cdiv(M, BT)
    per = GROUP * nt
    first = (pid // per) * GROUP
    gs = tl.minimum(nn - first, GROUP)
    pn = first + (pid % per) % gs
    pt = (pid % per) // gs
    rows = pn * BN + tl.arange(0, BN)
    rm = rows < N
    rows_c = tl.where(rm, rows, 0)  # clamp instead of masking the loads (cheaper addressing)
    toks = pt * BT + tl.arange(0, BT)
    tm = toks < M
    toks_c = tl.where(tm, toks, 0)
    wi = tl.arange(0, 32)
    ib = wi // 4
    kk = tl.arange(0, 256)
    wq = w + rows_c.to(tl.int64)[:, None] * row_u32 + 2 + wi[None, :]  # qs words of block 0
    wh = w + rows_c.to(tl.int64) * row_u32  # header words of block 0
    xq = xp + toks_c.to(tl.int64)[None, :] * (nblk * 256) + kk[:, None]
    sh_lo = ((ib // 2) * 8 + (ib % 2) * 4).to(tl.uint32)
    sh_hi = (2 * ib).to(tl.uint32)
    acc = tl.zeros([BN, BT], tl.float32)
    for blk in range(0, nblk):
        q = tl.load(wq).to(tl.uint32)  # [BN, 32]
        h0 = tl.load(wh)
        h1 = tl.load(wh + 1).to(tl.uint32)
        xt = tl.load(xq)  # [256, BT] f16
        d = _f16bits_to_f32(h0 & 0xFFFF)
        sh = (h0 >> 16).to(tl.uint32)
        ls = (((h1[:, None] >> sh_lo[None, :]) & 0xF) | (((sh[:, None] >> sh_hi[None, :]) & 3) << 4)).to(tl.int32) - 32
        dl = (d[:, None] * ls.to(tl.float32)).to(tl.float16)  # [BN, 32]
        ve, vo = _lut16(q, T0, T1, T2, T3)
        lo = tl.reshape(_bytes4(ve).to(tl.float16), [BN, 32, 4]) * dl[:, :, None]
        hi = tl.reshape(_bytes4(vo).to(tl.float16), [BN, 32, 4]) * dl[:, :, None]
        wt = tl.reshape(tl.join(tl.reshape(lo, [BN, 128]), tl.reshape(hi, [BN, 128])), [BN, 256])
        acc = tl.dot(wt, xt, acc)
        wq += 34
        wh += 34
        xq += 256
    tl.store(y + toks.to(tl.int64)[None, :] * y_row + rows[:, None], acc, mask=rm[:, None] & tm[None, :])


@triton.jit
def dequant_iq4_xs_f16(w, out, nblk, N, row_u32, BN: tl.constexpr, T0: tl.constexpr, T1: tl.constexpr,
                       T2: tl.constexpr, T3: tl.constexpr):
    """IQ4_XS rows -> f16 [N, K] in the IQ4 nibble order of x_to_f16_iq4order (dequant once, then a plain GEMM)."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    blk = tl.program_id(1)
    rm = rows < N
    wi = tl.arange(0, 32)
    ib = wi // 4
    base = rows.to(tl.int64) * row_u32 + blk * 34
    q = tl.load(w + base[:, None] + 2 + wi[None, :], mask=rm[:, None], other=0).to(tl.uint32)
    h0 = tl.load(w + base, mask=rm, other=0)
    h1 = tl.load(w + base + 1, mask=rm, other=0).to(tl.uint32)
    d = _f16bits_to_f32(h0 & 0xFFFF)
    sh = (h0 >> 16).to(tl.uint32)
    ls = (((h1[:, None] >> ((ib // 2) * 8 + (ib % 2) * 4)[None, :].to(tl.uint32)) & 0xF) |
          (((sh[:, None] >> (2 * ib)[None, :].to(tl.uint32)) & 3) << 4)).to(tl.int32) - 32
    dl = (d[:, None] * ls.to(tl.float32)).to(tl.float16)
    ve, vo = _lut16(q, T0, T1, T2, T3)
    lo = tl.reshape(_bytes4(ve).to(tl.float16), [BN, 32, 4]) * dl[:, :, None]
    hi = tl.reshape(_bytes4(vo).to(tl.float16), [BN, 32, 4]) * dl[:, :, None]
    wt = tl.reshape(tl.join(tl.reshape(lo, [BN, 128]), tl.reshape(hi, [BN, 128])), [BN, 256])
    kk = tl.arange(0, 256)
    tl.store(out + rows.to(tl.int64)[:, None] * (nblk * 256) + blk * 256 + kk[None, :], wt, mask=rm[:, None])


@triton.jit
def gemm_f16_tn(w, x, y, N, M, K, y_row, BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    """Y[t, n] = sum_k W[n, k] X[t, k] (both f16, K contiguous), incremental pointers, grouped grid."""
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    nt = tl.cdiv(M, BT)
    per = GROUP * nt
    first = (pid // per) * GROUP
    gs = tl.minimum(nn - first, GROUP)
    pn = first + (pid % per) % gs
    pt = (pid % per) // gs
    rows = pn * BN + tl.arange(0, BN)
    toks = pt * BT + tl.arange(0, BT)
    rows_c = tl.where(rows < N, rows, 0)
    toks_c = tl.where(toks < M, toks, 0)
    kk = tl.arange(0, BK)
    wp = w + rows_c.to(tl.int64)[:, None] * K + kk[None, :]
    xp = x + toks_c.to(tl.int64)[None, :] * K + kk[:, None]
    acc = tl.zeros([BN, BT], tl.float32)
    for k0 in range(0, K, BK):
        acc = tl.dot(tl.load(wp), tl.load(xp), acc)
        wp += BK
        xp += BK
    tl.store(y + toks.to(tl.int64)[None, :] * y_row + rows[:, None], acc, mask=(rows < N)[:, None] & (toks < M)[None, :])


@triton.jit
def dequant_iq4_xs_f16_v2(w, out, nblk, N, row_u32, BN: tl.constexpr, NB: tl.constexpr, T0: tl.constexpr,
                          T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr):
    """as dequant_iq4_xs_f16, NB blocks per program, incremental pointers (pure streaming kernel)."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = rows < N
    rows_c = tl.where(rm, rows, 0)
    b0 = tl.program_id(1) * NB
    wi = tl.arange(0, 32)
    ib = wi // 4
    kk = tl.arange(0, 256)
    sh_lo = ((ib // 2) * 8 + (ib % 2) * 4).to(tl.uint32)
    sh_hi = (2 * ib).to(tl.uint32)
    wq = w + rows_c.to(tl.int64)[:, None] * row_u32 + b0 * 34 + 2 + wi[None, :]
    wh = w + rows_c.to(tl.int64) * row_u32 + b0 * 34
    op = out + rows_c.to(tl.int64)[:, None] * (nblk * 256) + b0 * 256 + kk[None, :]
    for j in range(0, NB):
        if b0 + j < nblk:
            q = tl.load(wq).to(tl.uint32)
            h0 = tl.load(wh)
            h1 = tl.load(wh + 1).to(tl.uint32)
            d = _f16bits_to_f32(h0 & 0xFFFF)
            sh = (h0 >> 16).to(tl.uint32)
            ls = (((h1[:, None] >> sh_lo[None, :]) & 0xF) | (((sh[:, None] >> sh_hi[None, :]) & 3) << 4)).to(tl.int32) - 32
            dl = (d[:, None] * ls.to(tl.float32)).to(tl.float16)
            ve, vo = _lut16(q, T0, T1, T2, T3)
            lo = tl.reshape(_bytes4(ve).to(tl.float16), [BN, 32, 4]) * dl[:, :, None]
            hi = tl.reshape(_bytes4(vo).to(tl.float16), [BN, 32, 4]) * dl[:, :, None]
            wt = tl.reshape(tl.join(tl.reshape(lo, [BN, 128]), tl.reshape(hi, [BN, 128])), [BN, 256])
            tl.store(op, wt, mask=rm[:, None])
        wq += 34
        wh += 34
        op += 256


# =============================================================================================
# SOFT_MAX (ggml_soft_max_ext): y = softmax(x * scale + slope * mask) per row, optional sinks.
# x / y contiguous rows; mask indexed by (i01, i02 % ne12, i03 % ne13) with element strides;
# ALiBi slope: h < n_head_log2 ? m0^(h+1) : m1^(2(h - n_head_log2) + 1)  (max_bias = 0 -> 1).
# Single pass with the whole row in registers (BLOCK >= ncols).
# =============================================================================================
@triton.jit
def soft_max_f32(x, mask, sinks, y, ncols, ne01, ne02, ne12, ne13, sm1, sm2, sm3, scale, max_bias, m0, m1,
                 n_head_log2, BLOCK: tl.constexpr, HAS_MASK: tl.constexpr, MASK_F16: tl.constexpr,
                 HAS_SINK: tl.constexpr):
    r = tl.program_id(0)
    i01 = r % ne01
    i02 = (r // ne01) % ne02
    i03 = r // (ne01 * ne02)
    c = tl.arange(0, BLOCK)
    cm = c < ncols
    v = tl.load(x + r.to(tl.int64) * ncols + c, mask=cm, other=-float("inf")) * scale
    if HAS_MASK:
        slope = 1.0
        if max_bias > 0.0:
            hf = i02.to(tl.float32)
            slope = tl.where(i02 < n_head_log2, tl.math.exp2(tl.math.log2(m0) * (hf + 1.0)),
                             tl.math.exp2(tl.math.log2(m1) * (2.0 * (hf - n_head_log2) + 1.0)))
        mo = i01.to(tl.int64) * sm1 + (i02 % ne12).to(tl.int64) * sm2 + (i03 % ne13).to(tl.int64) * sm3
        mv = tl.load(mask + mo + c, mask=cm, other=0.0).to(tl.float32)
        v = tl.where(cm, v + slope * mv, -float("inf"))
    mx = tl.max(v, axis=0)
    if HAS_SINK:
        sk = tl.load(sinks + i02)
        mx = tl.maximum(mx, sk)
    e = tl.exp(v - mx)
    s = tl.sum(e, axis=0)
    if HAS_SINK:
        s += tl.exp(sk - mx)
    tl.store(y + r.to(tl.int64) * ncols + c, e * (1.0 / s), mask=cm)


# =============================================================================================
# GET_ROWS: dst[:, i10, i11, i12] = dequant(src0[:, ids[i10, i11, i12], i11, i12]) -> f32
# (row strides in bytes for src0 as a byte pointer view, element strides for ids / dst)
# =============================================================================================
@triton.jit
def get_rows_f32(src, ids, dst, ne00, ne10, ne11, s01, s02, s03, si0, si1, si2, sd1, sd2, sd3, BLOCK: tl.constexpr,
                 F16: tl.constexpr):
    """float rows: src element type f32 (F16=False) or f16; strides in elements."""
    r = tl.program_id(0)
    cb = tl.program_id(1)
    i10 = r % ne10
    i11 = (r // ne10) % ne11
    i12 = r // (ne10 * ne11)
    row = tl.load(ids + i10.to(tl.int64) * si0 + i11.to(tl.int64) * si1 + i12.to(tl.int64) * si2).to(tl.int64)
    c = cb * BLOCK + tl.arange(0, BLOCK)
    cm = c < ne00
    v = tl.load(src + row * s01 + i11.to(tl.int64) * s02 + i12.to(tl.int64) * s03 + c, mask=cm, other=0.0)
    tl.store(dst + i10.to(tl.int64) * sd1 + i11.to(tl.int64) * sd2 + i12.to(tl.int64) * sd3 + c, v.to(tl.float32),
             mask=cm)


@triton.jit
def get_rows_q8_0(src, ids, dst, ne00, ne10, ne11, s01, s02, s03, si0, si1, si2, sd1, sd2, sd3, BLOCK: tl.constexpr):
    """src: u16 view of block_q8_0 rows (strides in u16); BLOCK values (multiple of 32) per program."""
    r = tl.program_id(0)
    cb = tl.program_id(1)
    i10 = r % ne10
    i11 = (r // ne10) % ne11
    i12 = r // (ne10 * ne11)
    row = tl.load(ids + i10.to(tl.int64) * si0 + i11.to(tl.int64) * si1 + i12.to(tl.int64) * si2).to(tl.int64)
    base = src + row * s01 + i11.to(tl.int64) * s02 + i12.to(tl.int64) * s03
    c = cb * BLOCK + tl.arange(0, BLOCK)
    cm = c < ne00
    b = c // 32
    j = c % 32
    w = tl.load(base + b * 17 + 1 + j // 2, mask=cm, other=0).to(tl.int32)
    q = tl.where(j % 2 == 0, (w << 24) >> 24, (w << 16) >> 24)
    d = _f16bits_to_f32(tl.load(base + b * 17, mask=cm, other=0))
    tl.store(dst + i10.to(tl.int64) * sd1 + i11.to(tl.int64) * sd2 + i12.to(tl.int64) * sd3 + c, d * q.to(tl.float32),
             mask=cm)


@triton.jit
def get_rows_q4_0(src, ids, dst, ne00, ne10, ne11, s01, s02, s03, si0, si1, si2, sd1, sd2, sd3, BLOCK: tl.constexpr):
    """src: u16 view of block_q4_0 rows; element j of a block: byte j % 16, low nibble if j < 16."""
    r = tl.program_id(0)
    cb = tl.program_id(1)
    i10 = r % ne10
    i11 = (r // ne10) % ne11
    i12 = r // (ne10 * ne11)
    row = tl.load(ids + i10.to(tl.int64) * si0 + i11.to(tl.int64) * si1 + i12.to(tl.int64) * si2).to(tl.int64)
    base = src + row * s01 + i11.to(tl.int64) * s02 + i12.to(tl.int64) * s03
    c = cb * BLOCK + tl.arange(0, BLOCK)
    cm = c < ne00
    b = c // 32
    j = c % 32
    by = j % 16
    w = tl.load(base + b * 9 + 1 + by // 2, mask=cm, other=0).to(tl.int32)
    byte = (w >> ((by % 2) * 8)) & 0xFF
    nib = tl.where(j < 16, byte & 0xF, byte >> 4)
    d = _f16bits_to_f32(tl.load(base + b * 9, mask=cm, other=0))
    tl.store(dst + i10.to(tl.int64) * sd1 + i11.to(tl.int64) * sd2 + i12.to(tl.int64) * sd3 + c,
             d * (nib - 8).to(tl.float32), mask=cm)


@triton.jit
def get_rows_iq4_xs(src, ids, dst, ne00, ne10, ne11, s01, s02, s03, si0, si1, si2, sd1, sd2, sd3, BLOCK: tl.constexpr,
                    KV_LO: tl.constexpr, KV_HI: tl.constexpr):
    """src: u32 view of block_iq4_xs rows (strides in u32); BLOCK values (multiple of 256) per program."""
    r = tl.program_id(0)
    cb = tl.program_id(1)
    i10 = r % ne10
    i11 = (r // ne10) % ne11
    i12 = r // (ne10 * ne11)
    row = tl.load(ids + i10.to(tl.int64) * si0 + i11.to(tl.int64) * si1 + i12.to(tl.int64) * si2).to(tl.int64)
    base = src + row * s01 + i11.to(tl.int64) * s02 + i12.to(tl.int64) * s03
    c = cb * BLOCK + tl.arange(0, BLOCK)
    cm = c < ne00
    b = c // 256
    e = c % 256
    ib = e // 32
    j = e % 32
    by = j % 16  # byte within the sub-block's 16 qs bytes
    w = tl.load(base + b * 34 + 2 + ib * 4 + by // 4, mask=cm, other=0).to(tl.uint32)
    byte = ((w >> ((by % 4) * 8).to(tl.uint32)) & 0xFF).to(tl.int32)
    nib = tl.where(j < 16, byte & 0xF, byte >> 4)
    h0 = tl.load(base + b * 34, mask=cm, other=0)
    h1 = tl.load(base + b * 34 + 1, mask=cm, other=0).to(tl.uint32)
    d = _f16bits_to_f32(h0 & 0xFFFF)
    sh = (h0 >> 16).to(tl.uint32)
    ls = (((h1 >> ((ib // 2) * 8 + (ib % 2) * 4).to(tl.uint32)) & 0xF) | (((sh >> (2 * ib).to(tl.uint32)) & 3) << 4)).to(tl.int32) - 32
    tl.store(dst + i10.to(tl.int64) * sd1 + i11.to(tl.int64) * sd2 + i12.to(tl.int64) * sd3 + c,
             d * ls.to(tl.float32) * _iq4_lut(nib, KV_LO, KV_HI), mask=cm)


# =============================================================================================
# ROPE (forward, f32): MODE 0 = NORM (pairs i0, i0+1), 2 = NEOX (pairs a, a + n_dims/2), 8 = MROPE, 40 = IMROPE
# (NEOX pairing, per-section positions). Channels outside [n_offs, n_offs + n_dims) are copied.
# theta = pos * theta_scale^(iw/2) / freq_factor, YaRN as ggml rope_yarn; precise pow / cos / sin.
# One program = one (row = head, token) of ne00 channels; rows ordered (i1 fastest, i2 = token, i3).
# =============================================================================================
@triton.jit
def _rope_yarn(theta_extrap, freq_scale, c0, c1, iw, ext_factor, mscale):
    theta_interp = freq_scale * theta_extrap
    theta = theta_interp
    if ext_factor != 0.0:
        y = ((iw // 2).to(tl.float32) - c0) / tl.maximum(0.001, c1 - c0)
        ramp = (1.0 - tl.minimum(1.0, tl.maximum(0.0, y))) * ext_factor
        theta = theta_interp * (1.0 - ramp) + theta_extrap * ramp
        mscale = mscale * (1.0 + 0.1 * tl.log(1.0 / freq_scale))
    return tl.extra.hip.libdevice.cos(theta) * mscale, tl.extra.hip.libdevice.sin(theta) * mscale


@triton.jit
def rope_f32(x, pos, ff, y, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, freq_scale, ext_factor,
             attn_factor, c0, c1, theta_scale, sec0, sec1, sec2, sec3, MODE: tl.constexpr, HAS_FF: tl.constexpr,
             P: tl.constexpr):
    r = tl.program_id(0)
    i1 = r % ne01
    i2 = (r // ne01) % ne02
    i3 = r // (ne01 * ne02)
    xb = x + i1.to(tl.int64) * s01 + i2.to(tl.int64) * s02 + i3.to(tl.int64) * s03
    yb = y + i1.to(tl.int64) * s1 + i2.to(tl.int64) * s2 + i3.to(tl.int64) * s3
    p = tl.arange(0, P)  # pair index
    i0 = 2 * p
    valid = i0 < ne00
    rot = valid & (i0 >= n_offs) & (i0 < n_offs + n_dims)
    iw = tl.where(rot, i0 - n_offs, 0)
    if MODE == 0 or MODE == 2:
        pv = tl.load(pos + i2).to(tl.float32)
        th = pv * tl.extra.hip.libdevice.pow(theta_scale, (iw // 2).to(tl.float32))
    else:
        sect_dims = sec0 + sec1 + sec2 + sec3
        sector = (iw // 2) % sect_dims
        if MODE == 40:  # IMROPE: interleaved t, h, w
            sel = tl.where((sector % 3 == 1) & (sector < 3 * sec1), 1,
                           tl.where((sector % 3 == 2) & (sector < 3 * sec2), 2,
                                    tl.where((sector % 3 == 0) & (sector < 3 * sec0), 0, 3)))
        else:
            sec_w = sec0 + sec1
            sel = tl.where(sector < sec0, 0, tl.where(sector < sec_w, 1, tl.where(sector < sec_w + sec2, 2, 3)))
        pv = tl.load(pos + i2 + ne02 * sel).to(tl.float32)
        th = pv * tl.extra.hip.libdevice.pow(theta_scale, (iw // 2).to(tl.float32))
    if HAS_FF:
        th = th / tl.load(ff + iw // 2, mask=rot, other=1.0)
    cs, sn = _rope_yarn(th, freq_scale, c0, c1, iw, ext_factor, attn_factor)
    if MODE == 0:
        a = i0
        b = i0 + 1
    else:
        a = tl.where(rot, n_offs + iw // 2, i0)
        b = tl.where(rot, a + n_dims // 2, i0 + 1)
    x0 = tl.load(xb + a, mask=valid, other=0.0)
    x1 = tl.load(xb + b, mask=valid, other=0.0)
    o0 = tl.where(rot, x0 * cs - x1 * sn, x0)
    o1 = tl.where(rot, x0 * sn + x1 * cs, x1)
    tl.store(yb + a, o0, mask=valid)
    tl.store(yb + b, o1, mask=valid)


# GATED_DELTA_NET, general: n_tokens >= 1 (state tile kept in registers across tokens), scalar gate or KDA
# (per-row gate g[i]), K snapshot slots (slot s = state s tokens back; only slots < n_tokens written).
@triton.jit
def gdn_seq(q, k, v, gate, beta, s_in, out, s_out, H, n_tokens, neqk1, rq3, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            scale, slot_stride, KS, S: tl.constexpr, BC: tl.constexpr, KDA: tl.constexpr):
    h = tl.program_id(0)
    seq = tl.program_id(1)
    cb = tl.program_id(2)
    cols = cb * BC + tl.arange(0, BC)
    i = tl.arange(0, S)
    iq1 = h % neqk1
    iq3 = seq // rq3
    base = (seq * H + h).to(tl.int64) * S * S
    st = tl.load(s_in + base + cols[:, None] * S + i[None, :])
    for t in range(0, n_tokens):
        qk_off = iq3.to(tl.int64) * sq3 + t.to(tl.int64) * sq2 + iq1 * sq1
        kt = tl.load(k + qk_off + i)
        qt = tl.load(q + qk_off + i)
        vv = tl.load(v + seq.to(tl.int64) * sv3 + t.to(tl.int64) * sv2 + h * sv1 + cols)
        gb = seq.to(tl.int64) * sb3 + t.to(tl.int64) * sb2 + h * sb1
        b = tl.load(beta + gb)
        if KDA:
            gi = tl.exp(tl.load(gate + gb * S + i))  # [S] per row i
            gs = st * gi[None, :]
            kv = tl.sum(gs * kt[None, :], axis=1)
            delta = (vv - kv) * b
            st = gs + kt[None, :] * delta[:, None]
        else:
            g = tl.exp(tl.load(gate + gb))
            kv = tl.sum(st * kt[None, :], axis=1)
            delta = (vv - g * kv) * b
            st = g * st + kt[None, :] * delta[:, None]
        tl.store(out + ((seq.to(tl.int64) * n_tokens + t) * H + h) * S + cols, tl.sum(st * qt[None, :], axis=1) * scale)
        slot = n_tokens - 1 - t
        if slot < KS:
            tl.store(s_out + slot.to(tl.int64) * slot_stride + base + cols[:, None] * S + i[None, :], st)


# =============================================================================================
# FLASH_ATTN_EXT prefill (n_q > 1): program = (query head h, BM queries). Q f32 -> f16 scaled by
# scale*log2e; KV tiles of BN tokens, tl.dot for QK^T and PV, online softmax; a [BM, BN] mask tile that is
# entirely -inf (causal upper triangle, padding) is skipped. Heads fastest in the grid: the G query heads
# of one KV head run together and share K/V in L2. out[(q * H + h) * D + d] (ggml dst [D, H, n_q]).
# =============================================================================================
@triton.jit
def fa_prefill_f16(q, k, v, mask, out, n_q, n_kv, H, G, q_tok, q_head, k_tok, k_head, v_tok, v_head, m_row, scale_log2,
                   D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, HAS_MASK: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    h = tl.program_id(0)
    mb = tl.program_id(1)
    hk = h // G
    qi = mb * BM + tl.arange(0, BM)
    qm = qi < n_q
    d = tl.arange(0, D)
    qt = tl.load(q + qi.to(tl.int64)[:, None] * q_tok + h.to(tl.int64) * q_head + d[None, :], mask=qm[:, None], other=0.0)
    qt = (qt * scale_log2).to(tl.float16)
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    tn = tl.arange(0, BN)
    # pointers advance by increments (no per-iteration 64-bit address recomputation)
    kp = k + hk.to(tl.int64) * k_head + tn.to(tl.int64)[:, None] * k_tok + d[None, :]
    vp = v + hk.to(tl.int64) * v_head + tn.to(tl.int64)[:, None] * v_tok + d[None, :]
    mp = mask + tl.where(qm, qi, 0).to(tl.int64)[:, None] * m_row + tn[None, :]
    for t0 in range(0, n_kv, BN):
        t = t0 + tn
        tm = t < n_kv
        if HAS_MASK:
            mt = tl.load(mp, mask=qm[:, None] & tm[None, :], other=float("-inf")).to(tl.float32)
            live = tl.max(tl.max(mt, axis=1), axis=0) > float("-inf")
        else:
            mt = tl.zeros([BM, BN], tl.float32)
            live = t0 < n_kv
        if live:
            kt = tl.load(kp, mask=tm[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(kt)) + mt * LOG2E
            sc = tl.where(tm[None, :], sc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(sc - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(vp, mask=tm[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt)
            m_i = m_new
        kp += BN * k_tok
        vp += BN * v_tok
        mp += BN
    o = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    tl.store(out + (qi.to(tl.int64)[:, None] * H + h) * D + d[None, :], o, mask=qm[:, None])
