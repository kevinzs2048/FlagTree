"""CPY top-k over the vocabulary (sorted, descending), C-layout descriptor.

Stage 1, grid (chunks, rows): each workgroup loads its chunk once into
registers as order-preserving integer keys and runs an exact radix select in
LDS (per-digit histogram with LDS atomics, suffix scan picks the digit),
then writes its local top-K (strict winners + the first ties) at positions
given by a prefix sum -- deterministic, no output atomics.
Stage 2, grid (rows,): pack (key, ~idx) into 64 bits, sort the chunk
candidates once, keep the first K, convert keys back to the input bits.
"""
import ctypes as C
import json as _json
import os as _os

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


def _args_type(bits_ctype, name):
    fields = [
        # static per-shape part of the call (C API shape: topk(x, out_v, out_i, &args));
        # x and the outputs change every call and are plain kernel arguments
        ("cand_key", C.POINTER(bits_ctype)),  # [rows, chunks*K] keys
        ("cand_idx", C.POINTER(C.c_int32)),  # [rows, chunks*K]
        ("n_cols", C.c_int32),
        ("stride", C.c_int32),
        ("k", C.c_int32),
        ("n_chunks", C.c_int32),
    ]
    return tl.struct_type(type(name, (C.Structure, ), {"_fields_": fields}))


TopkArgs32 = _args_type(C.c_uint32, "TopkArgs32")
TopkArgs16 = _args_type(C.c_uint16, "TopkArgs16")


@triton.jit
def _to_key(b, NBITS: tl.constexpr, INF: tl.constexpr):
    """Order-preserving key of float bits; every NaN (either sign) maps to the
    largest key, matching torch.topk, which ranks NaN above +inf."""
    top = tl.full(b.shape, 1 << (NBITS - 1), b.dtype)
    full = tl.full(b.shape, (1 << NBITS) - 1, b.dtype)
    key = b ^ tl.where((b & top) != 0, full, top)
    return tl.where((b & (full ^ top)) > INF, full, key)


@triton.jit
def _from_key(key, NBITS: tl.constexpr):
    top = tl.full(key.shape, 1 << (NBITS - 1), key.dtype)
    full = tl.full(key.shape, (1 << NBITS) - 1, key.dtype)
    return key ^ tl.where((key & top) != 0, top, full)


@triton.jit
def _radix_select(key, K: tl.constexpr, RADIX_BITS: tl.constexpr, NBITS: tl.constexpr, HIST: tl.constexpr,
                  PLACE: tl.constexpr = 0):
    """Exact top-K selection on integer keys held in registers. Returns the
    output slot of every element (< K) and the keep mask; ties broken by
    position (prefix sum), so the result is deterministic."""
    utype = key.dtype
    RADIX: tl.constexpr = 1 << RADIX_BITS
    N: tl.constexpr = key.shape[0]
    bins = tl.arange(0, RADIX)
    hist = tle.gpu.alloc([RADIX], dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    hist_all = tle.gpu.local_ptr(hist, (bins, ))
    one = tl.full([N], 1, tl.int32)

    desired = tl.full((), 0, utype)
    dmask = tl.full((), 0, utype)
    k_rem = tl.full((), K, tl.int32)
    for pos in tl.static_range(NBITS - RADIX_BITS, -1, -RADIX_BITS):
        match = (key & dmask) == desired
        digit = ((key >> pos) & (RADIX - 1)).to(tl.int32)
        if HIST == 0:
            # LDS histogram with LDS atomics
            tl.store(hist_all, tl.zeros([RADIX], tl.int32))
            tl.atomic_add(tle.gpu.local_ptr(hist, (digit, )), one, mask=match, sem="relaxed", scope="cta")
            cnt = tl.load(hist_all)
        else:
            # compiler histogram; non-matching lanes are parked in bin 0 and subtracted
            h = tl.histogram(tl.where(match, digit, 0), RADIX)
            cnt = h - tl.where(bins == 0, tl.sum((~match).to(tl.int32), axis=0), 0)
        ge = tl.cumsum(cnt, axis=0, reverse=True)  # elements with digit >= d
        # one reduction for both: #bins with ge >= k_rem (low 13 bits) and the
        # elements in higher digits (= sum of cnt where ge < k_rem)
        packed = tl.sum(tl.where(ge >= k_rem, 1, cnt << 13), axis=0)
        d_sel = (packed & 8191) - 1
        above = packed >> 13
        k_rem = k_rem - above
        desired = desired | (d_sel.to(utype) << pos)
        dmask = dmask | (tl.full((), RADIX - 1, utype) << pos)

    # desired == key of the K-th largest; K - k_rem strict winners, then k_rem ties
    gt = key > desired
    eq = key == desired
    if PLACE == 0:
        # deterministic: prefix sums over the chunk
        p_gt = tl.cumsum(gt.to(tl.int32), axis=0) - 1
        p_eq = (K - k_rem) + tl.cumsum(eq.to(tl.int32), axis=0) - 1
        p = tl.where(gt, p_gt, p_eq)
        keep = gt | (eq & (p_eq < K))
    else:
        # C-style: two LDS counters hand out slots (only the ~K selected lanes are active)
        ctr = tle.gpu.alloc([2], dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
        two = tl.arange(0, 2)
        tl.store(tle.gpu.local_ptr(ctr, (two, )), tl.zeros([2], tl.int32))
        zero_i = tl.zeros([N], tl.int32)
        r_gt = tl.atomic_add(tle.gpu.local_ptr(ctr, (zero_i, )), one, mask=gt, sem="relaxed", scope="cta")
        r_eq = tl.atomic_add(tle.gpu.local_ptr(ctr, (zero_i + 1, )), one, mask=eq, sem="relaxed", scope="cta")
        p = tl.where(gt, r_gt, (K - k_rem) + r_eq)
        keep = gt | (eq & (r_eq < k_rem))
    return p, keep


@triton.jit
def cpy_topk_stage1(args, x, K: tl.constexpr, CHUNK: tl.constexpr, RADIX_BITS: tl.constexpr, HIST: tl.constexpr,
                    INF: tl.constexpr, PLACE: tl.constexpr = 0):
    cand_key = args.cand_key
    cand_idx = args.cand_idx
    n_cols = args.n_cols
    stride = args.stride
    n_chunks = args.n_chunks
    c = tl.program_id(0)
    row = tl.program_id(1)
    NBITS: tl.constexpr = x.dtype.element_ty.primitive_bitwidth
    offs = c * CHUNK + tl.arange(0, CHUNK)
    valid = offs < n_cols
    bits = tl.load(x + row.to(tl.int64) * stride + offs, mask=valid, other=0)
    key = tl.where(valid, _to_key(bits, NBITS, INF), tl.zeros_like(bits))  # padding sorts below everything

    p, keep = _radix_select(key, K, RADIX_BITS, NBITS, HIST, PLACE)
    base = (row * n_chunks + c) * K
    tl.store(cand_key + base + p, key, mask=keep)
    tl.store(cand_idx + base + p, c * CHUNK + tl.arange(0, CHUNK), mask=keep)


@triton.jit
def cpy_topk_stage1_stream(args, x, K: tl.constexpr, CHUNK: tl.constexpr, SUB: tl.constexpr, RADIX_BITS: tl.constexpr,
                           INF: tl.constexpr):
    """Stage 1 with the chunk streamed in SUB-element tiles every pass (L2-resident
    after the first pass) instead of held in registers: small register footprint,
    higher occupancy. Same radix select; output slots from LDS counters."""
    cand_key = args.cand_key
    cand_idx = args.cand_idx
    n_cols = args.n_cols
    stride = args.stride
    n_chunks = args.n_chunks
    c = tl.program_id(0)
    row = tl.program_id(1)
    NBITS: tl.constexpr = x.dtype.element_ty.primitive_bitwidth
    utype = x.dtype.element_ty
    RADIX: tl.constexpr = 1 << RADIX_BITS
    xr = x + row.to(tl.int64) * stride
    lo = c * CHUNK
    so = tl.arange(0, SUB)
    one = tl.full([SUB], 1, tl.int32)
    bins = tl.arange(0, RADIX)
    hist = tle.gpu.alloc([RADIX], dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    hist_all = tle.gpu.local_ptr(hist, (bins, ))
    desired = tl.full((), 0, utype)
    dmask = tl.full((), 0, utype)
    k_rem = tl.full((), K, tl.int32)
    for pos in tl.static_range(NBITS - RADIX_BITS, -1, -RADIX_BITS):
        tl.store(hist_all, tl.zeros([RADIX], tl.int32))
        for t in tl.static_range(0, CHUNK, SUB):
            o = lo + t + so
            v = o < n_cols
            key = tl.where(v, _to_key(tl.load(xr + o, mask=v, other=0), NBITS, INF), 0).to(utype)
            match = (key & dmask) == desired
            digit = ((key >> pos) & (RADIX - 1)).to(tl.int32)
            tl.atomic_add(tle.gpu.local_ptr(hist, (digit, )), one, mask=match, sem="relaxed", scope="cta")
        cnt = tl.load(hist_all)
        ge = tl.cumsum(cnt, axis=0, reverse=True)
        packed = tl.sum(tl.where(ge >= k_rem, 1, cnt << 13), axis=0)
        k_rem = k_rem - (packed >> 13)
        desired = desired | (((packed & 8191) - 1).to(utype) << pos)
        dmask = dmask | (tl.full((), RADIX - 1, utype) << pos)
    ctr = tle.gpu.alloc([2], dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    two = tl.arange(0, 2)
    tl.store(tle.gpu.local_ptr(ctr, (two, )), tl.zeros([2], tl.int32))
    zero_i = tl.zeros([SUB], tl.int32)
    base = (row * n_chunks + c) * K
    for t in tl.static_range(0, CHUNK, SUB):
        o = lo + t + so
        v = o < n_cols
        key = tl.where(v, _to_key(tl.load(xr + o, mask=v, other=0), NBITS, INF), 0).to(utype)
        gt = key > desired
        eq = key == desired
        r_gt = tl.atomic_add(tle.gpu.local_ptr(ctr, (zero_i, )), one, mask=gt, sem="relaxed", scope="cta")
        r_eq = tl.atomic_add(tle.gpu.local_ptr(ctr, (zero_i + 1, )), one, mask=eq, sem="relaxed", scope="cta")
        p = tl.where(gt, r_gt, (K - k_rem) + r_eq)
        keep = gt | (eq & (r_eq < k_rem))
        tl.store(cand_key + base + p, key, mask=keep)
        tl.store(cand_idx + base + p, o, mask=keep)


@triton.jit
def cpy_topk_stage2(args, out_v, out_i, K: tl.constexpr, P: tl.constexpr, K_PAD: tl.constexpr,
                    RADIX_BITS: tl.constexpr, HIST: tl.constexpr, PLACE: tl.constexpr = 0):
    cand_key = args.cand_key
    cand_idx = args.cand_idx
    n_chunks = args.n_chunks
    row = tl.program_id(0)
    NBITS: tl.constexpr = cand_key.dtype.element_ty.primitive_bitwidth
    n = n_chunks * K
    o = tl.arange(0, P)
    m = o < n
    key = tl.load(cand_key + row * n + o, mask=m, other=0)
    idx = tl.load(cand_idx + row * n + o, mask=m, other=0)
    p, keep = _radix_select(key, K, RADIX_BITS, NBITS, HIST, PLACE)
    # survivors -> LDS slots [0, K), then one small sort of K_PAD packed keys
    sel = tle.gpu.alloc([K_PAD], dtype=tl.uint64, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ko = tl.arange(0, K_PAD)
    tl.store(tle.gpu.local_ptr(sel, (ko, )), tl.zeros([K_PAD], tl.uint64))
    packed = (key.to(tl.uint64) << 32) | (0xFFFFFFFF - idx.to(tl.uint32).to(tl.uint64))
    tl.store(tle.gpu.local_ptr(sel, (p, )), packed, mask=keep)
    s = tl.sort(tl.load(tle.gpu.local_ptr(sel, (ko, ))), descending=True)
    kk = (s >> 32).to(cand_key.dtype.element_ty)
    ii = (0xFFFFFFFF - (s & 0xFFFFFFFF)).to(tl.int64)
    w = ko < K
    tl.store(out_v + row * K + ko, _from_key(kk, NBITS), mask=w)
    tl.store(out_i + row * K + ko, ii, mask=w)


# gfx1151 sweep: LDS-counter placement (place=1) halves VGPRs vs prefix-sum placement; few WGs -> more warps each
CFG = {"chunk32": 2048, "chunk16": 2048, "radix_bits": 8, "nw1": 2, "nw1_few": 8, "few_wg": 128, "nw2": 16, "hist": 0,
       "stage2": 1, "place": 1, "place2": 1}
CFG.update(_json.loads(_os.environ.get("CPY_TOPK_CFG", "{}")))
_cache = {}
_INF = {torch.float32: 0x7F800000, torch.bfloat16: 0x7F80, torch.float16: 0x7C00}
_UINT = {4: torch.uint32, 2: torch.uint16}


def _p(t, ct):
    return C.cast(C.c_void_p(t.data_ptr()), C.POINTER(ct))


def topk_cpy(x, k):
    """Sorted descending top-k over the last dim of a 2-D fp32/bf16/fp16 tensor."""
    assert x.ndim == 2 and x.stride(1) == 1 and x.dtype in _INF
    rows, n = x.shape
    if not 0 < k <= n:
        raise RuntimeError(f"selected index k out of range (k={k}, n={n})")
    nbits = x.element_size() * 8
    chunk = CFG["chunk32"] if nbits == 32 else CFG["chunk16"]
    if k > chunk:
        raise NotImplementedError(f"k={k} > chunk={chunk}")
    n_chunks = triton.cdiv(n, chunk)
    P = triton.next_power_of_2(n_chunks * k)
    if P > 16384:
        raise NotImplementedError(f"{n_chunks} chunks x k={k} candidates exceed one stage-2 workgroup")
    key = (rows, n, x.stride(0), k, x.dtype)
    st = _cache.get(key)
    if st is None:  # per-shape scratch + descriptor; never holds x or outputs
        bct = C.c_uint32 if nbits == 32 else C.c_uint16
        cand_key = torch.empty(rows * n_chunks * k, dtype=_UINT[x.element_size()], device=x.device)
        cand_idx = torch.empty(rows * n_chunks * k, dtype=torch.int32, device=x.device)
        A = TopkArgs32 if nbits == 32 else TopkArgs16
        raw = A(_p(cand_key, bct), _p(cand_idx, C.c_int32), n, x.stride(0), k, n_chunks)
        st = _cache[key] = (raw.to_device("cuda"), cand_key, cand_idx)
    view = st[0]
    out_v = torch.empty(rows, k, dtype=x.dtype, device=x.device)
    out_i = torch.empty(rows, k, dtype=torch.int64, device=x.device)
    xb, ovb = x.view(_UINT[x.element_size()]), out_v.view(_UINT[x.element_size()])
    inf = _INF[x.dtype]
    if CFG.get("stream", 0):
        cpy_topk_stage1_stream[(n_chunks, rows)](view, xb, K=k, CHUNK=chunk, SUB=CFG["sub"],
                                                 RADIX_BITS=CFG["radix_bits"], INF=inf, num_warps=CFG["nw1s"])
    else:
        cpy_topk_stage1[(n_chunks, rows)](view, xb, K=k, CHUNK=chunk, RADIX_BITS=CFG["radix_bits"], HIST=CFG["hist"],
                                          INF=inf, PLACE=CFG.get("place", 0),
                                          num_warps=CFG["nw1_few"] if n_chunks * rows < CFG["few_wg"] else CFG["nw1"])
    if CFG["stage2"]:
        cpy_topk_stage2[(rows, )](view, ovb, out_i, K=k, P=P, K_PAD=triton.next_power_of_2(k),
                                  RADIX_BITS=CFG["radix_bits"], HIST=CFG["hist"], PLACE=CFG.get("place2", 0),
                                  num_warps=CFG["nw2"])
    return out_v, out_i
