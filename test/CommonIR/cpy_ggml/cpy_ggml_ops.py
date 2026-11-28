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
