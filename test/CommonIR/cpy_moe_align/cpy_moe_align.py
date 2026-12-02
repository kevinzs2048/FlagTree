"""CPY moe_align_block_size: C-layout descriptor + TLE/CommonIR LDS primitives.

One workgroup, one launch:
  1. LDS histogram of expert ids (LDS atomics),
  2. per-expert block-aligned counts -> block-wide exclusive scan,
  3. expert_ids written per expert block, tail of expert_ids zero-filled,
  4. padding slots of every expert segment and the tail filled with numel,
  5. scatter: LDS atomic on the per-expert cursor gives each token its slot.
Steps 4 and 5 write disjoint addresses (padding vs. token slots), so no
cross-wave ordering on global memory is needed inside the kernel.
"""
import ctypes as C

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

I32P = C.POINTER(C.c_int32)


@tl.struct_type
class MoeAlignArgs(C.Structure):
    _fields_ = [
        ("topk_ids", I32P),
        ("sorted_ids", I32P),
        ("expert_ids", I32P),
        ("post_pad", I32P),
        ("numel", C.c_int32),
        ("num_experts", C.c_int32),
        ("block_size", C.c_int32),
        ("max_padded", C.c_int32),
        ("num_expert_blocks", C.c_int32),
        ("hist", I32P),  # [NWG, BLOCK_EXPERT] per-workgroup histograms (multi-WG path)
        ("chunk", C.c_int32),  # tokens per workgroup (multi-WG path)
    ]


@triton.jit
def _write_meta(sorted_ids, expert_ids, eo, em, cnt, aligned, starts, total, numel, block_size, max_padded,
                num_expert_blocks, t, part, nparts, MAX_PAD_PER_EXPERT: tl.constexpr, DO_PAD: tl.constexpr = True):
    # Work split across `nparts` workgroups: experts e with e % nparts == part,
    # tail chunks strided by nparts.
    em = em & (eo % nparts == part)
    # expert_ids: blocks [start/B, start/B + nblk) of expert e get e
    start_blk = starts // block_size
    nblk = aligned // block_size
    for k in range(0, tl.max(nblk, axis=0)):
        tl.store(expert_ids + start_blk + k, eo, mask=em & (k < nblk))
    for base in range(total // block_size + part * t.shape[0], num_expert_blocks, nparts * t.shape[0]):
        o = base + t
        tl.store(expert_ids + o, 0, mask=o < num_expert_blocks)
    if DO_PAD:
        # padding slots [start + cnt, start + aligned) as one 2-D store, then the tail
        pad_n = aligned - cnt
        k = tl.arange(0, MAX_PAD_PER_EXPERT)
        tl.store(sorted_ids + (starts + cnt)[:, None] + k[None, :], numel,
                 mask=em[:, None] & (k[None, :] < pad_n[:, None]))
        for base in range(total + part * t.shape[0], max_padded, nparts * t.shape[0]):
            o = base + t
            tl.store(sorted_ids + o, numel, mask=o < max_padded)


@triton.jit
def cpy_moe_align_fused(args, BLOCK_EXPERT: tl.constexpr, BLOCK_T: tl.constexpr, MAX_PAD_PER_EXPERT: tl.constexpr):
    topk = args.topk_ids
    sorted_ids = args.sorted_ids
    expert_ids = args.expert_ids
    post_pad = args.post_pad
    numel = args.numel
    num_experts = args.num_experts
    block_size = args.block_size
    max_padded = args.max_padded
    num_expert_blocks = args.num_expert_blocks

    t = tl.arange(0, BLOCK_T)
    eo = tl.arange(0, BLOCK_EXPERT)
    em = eo < num_experts

    # 1. histogram in LDS
    counts = tle.gpu.alloc([BLOCK_EXPERT], dtype=tl.int32, layout=None, scope=tle.gpu.smem,
                           nv_mma_shared_layout=False)
    counts_all = tle.gpu.local_ptr(counts, (eo, ))
    tl.store(counts_all, 0)
    for base in range(0, numel, BLOCK_T):
        o = base + t
        m = o < numel
        e = tl.load(topk + o, mask=m, other=0)
        tl.atomic_add(tle.gpu.local_ptr(counts, (e, )), 1, mask=m & (e < num_experts), sem="relaxed", scope="cta")

    # 2. aligned counts + exclusive scan
    cnt = tl.load(counts_all)
    aligned = tl.cdiv(cnt, block_size) * block_size
    starts = tl.cumsum(aligned, axis=0) - aligned
    total = tl.sum(aligned, axis=0)
    tl.store(post_pad, total)
    tl.store(counts_all, starts)  # becomes the per-expert scatter cursor

    # 3. expert_ids
    _write_meta(sorted_ids, expert_ids, eo, em, cnt, aligned, starts, total, numel, block_size, max_padded,
                num_expert_blocks, t, 0, 1, MAX_PAD_PER_EXPERT)

    # 5. scatter through the LDS cursor
    for base in range(0, numel, BLOCK_T):
        o = base + t
        m = o < numel
        e = tl.load(topk + o, mask=m, other=0)
        m = m & (e < num_experts)
        pos = tl.atomic_add(tle.gpu.local_ptr(counts, (e, )), 1, mask=m, sem="relaxed", scope="cta")
        tl.store(sorted_ids + pos, o, mask=m)


@triton.jit
def cpy_moe_hist(args, BLOCK_EXPERT: tl.constexpr, BLOCK_T: tl.constexpr):
    """Kernel 1 of the multi-WG path: LDS histogram of this WG's chunk -> hist row."""
    topk = args.topk_ids
    numel = args.numel
    num_experts = args.num_experts
    chunk = args.chunk
    hist = args.hist
    w = tl.program_id(0)
    t = tl.arange(0, BLOCK_T)
    eo = tl.arange(0, BLOCK_EXPERT)
    counts = tle.gpu.alloc([BLOCK_EXPERT], dtype=tl.int32, layout=None, scope=tle.gpu.smem,
                           nv_mma_shared_layout=False)
    counts_all = tle.gpu.local_ptr(counts, (eo, ))
    tl.store(counts_all, 0)
    lo = w * chunk
    hi = tl.minimum(lo + chunk, numel)
    for base in range(lo, hi, BLOCK_T):
        o = base + t
        m = o < hi
        e = tl.load(topk + o, mask=m, other=0)
        tl.atomic_add(tle.gpu.local_ptr(counts, (e, )), 1, mask=m & (e < num_experts), sem="relaxed", scope="cta")
    tl.store(hist + w * BLOCK_EXPERT + eo, tl.load(counts_all))
    # Fill every slot with numel; kernel 2 overwrites the token slots (kernel
    # boundary orders the two writes), so padding needs no separate pass.
    sorted_ids = args.sorted_ids
    max_padded = args.max_padded
    nwg = tl.num_programs(0)
    for base in range(w * BLOCK_T, max_padded, nwg * BLOCK_T):
        o = base + t
        tl.store(sorted_ids + o, numel, mask=o < max_padded)


@triton.jit
def cpy_moe_scatter(args, NWG: tl.constexpr, BLOCK_EXPERT: tl.constexpr, BLOCK_T: tl.constexpr,
                    MAX_PAD_PER_EXPERT: tl.constexpr):
    """Kernel 2: every WG rebuilds the scan from the hist table; WG 0 writes the
    metadata; each WG scatters its chunk through an LDS cursor seeded with
    start[e] + (tokens of expert e in earlier WGs). No global atomics."""
    topk = args.topk_ids
    sorted_ids = args.sorted_ids
    expert_ids = args.expert_ids
    post_pad = args.post_pad
    numel = args.numel
    num_experts = args.num_experts
    block_size = args.block_size
    max_padded = args.max_padded
    num_expert_blocks = args.num_expert_blocks
    chunk = args.chunk
    hist = args.hist
    w = tl.program_id(0)
    t = tl.arange(0, BLOCK_T)
    eo = tl.arange(0, BLOCK_EXPERT)
    em = eo < num_experts
    wo = tl.arange(0, NWG)
    nwg = tl.num_programs(0)
    h = tl.load(hist + wo[:, None] * BLOCK_EXPERT + eo[None, :], mask=(wo < nwg)[:, None], other=0)
    cnt = tl.sum(h, axis=0)
    before = tl.sum(tl.where((wo < w)[:, None], h, 0), axis=0)
    aligned = tl.cdiv(cnt, block_size) * block_size
    starts = tl.cumsum(aligned, axis=0) - aligned
    total = tl.sum(aligned, axis=0)
    if w == 0:
        tl.store(post_pad, total)
    _write_meta(sorted_ids, expert_ids, eo, em, cnt, aligned, starts, total, numel, block_size, max_padded,
                num_expert_blocks, t, w, nwg, MAX_PAD_PER_EXPERT, False)
    cursor = tle.gpu.alloc([BLOCK_EXPERT], dtype=tl.int32, layout=None, scope=tle.gpu.smem,
                           nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(cursor, (eo, )), starts + before)
    lo = w * chunk
    hi = tl.minimum(lo + chunk, numel)
    for base in range(lo, hi, BLOCK_T):
        o = base + t
        m = o < hi
        e = tl.load(topk + o, mask=m, other=0)
        m = m & (e < num_experts)
        pos = tl.atomic_add(tle.gpu.local_ptr(cursor, (e, )), 1, mask=m, sem="relaxed", scope="cta")
        tl.store(sorted_ids + pos, o, mask=m)


_desc = {}
_hist = {}
CFG = dict(num_warps=16, BLOCK_T=1024, multi_wg_min_numel=2048, tokens_per_wg=512, max_wg=64,
           mw_num_warps=8, mw_block_t=512)  # tuned on gfx1151 (40 CUs), see sweep log


import json as _json
import os as _os

CFG.update(_json.loads(_os.environ.get("CPY_MOE_CFG", "{}")))


def _ptr(t):
    return C.cast(C.c_void_p(t.data_ptr()), I32P)


def descriptor(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, nwg=1):
    """Persistent device descriptor, rebuilt only when an address or size changes."""
    key = (topk_ids.data_ptr(), topk_ids.numel(), num_experts, block_size, sorted_ids.data_ptr(), sorted_ids.numel(),
           expert_ids.data_ptr(), expert_ids.numel(), post_pad.data_ptr(), nwg)
    v = _desc.get(key)
    if v is None:
        be = triton.next_power_of_2(num_experts)
        hist = _hist.setdefault((be, nwg), torch.empty(nwg * be, dtype=torch.int32, device="cuda"))
        chunk = triton.cdiv(triton.cdiv(topk_ids.numel(), nwg), CFG["mw_block_t"]) * CFG["mw_block_t"]
        a = MoeAlignArgs(_ptr(topk_ids), _ptr(sorted_ids), _ptr(expert_ids), _ptr(post_pad), topk_ids.numel(),
                         num_experts, block_size, sorted_ids.numel(), expert_ids.numel(), _ptr(hist), chunk)
        v = _desc[key] = a.to_device("cuda")
    return v


def moe_align_cpy(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, cumsum=None):
    numel = topk_ids.numel()
    be = triton.next_power_of_2(num_experts)
    mp = triton.next_power_of_2(block_size)
    if numel >= CFG["multi_wg_min_numel"]:
        nwg = max(2, min(CFG["max_wg"], triton.cdiv(numel, CFG["tokens_per_wg"])))
        view = descriptor(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, nwg)
        cpy_moe_hist[(nwg, )](view, BLOCK_EXPERT=be, BLOCK_T=CFG["mw_block_t"], num_warps=CFG["mw_num_warps"])
        cpy_moe_scatter[(nwg, )](view, NWG=triton.next_power_of_2(nwg), BLOCK_EXPERT=be, BLOCK_T=CFG["mw_block_t"],
                                 MAX_PAD_PER_EXPERT=mp, num_warps=CFG["mw_num_warps"])
        return
    view = descriptor(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad)
    cpy_moe_align_fused[(1, )](view, BLOCK_EXPERT=triton.next_power_of_2(num_experts), BLOCK_T=CFG["BLOCK_T"],
                               MAX_PAD_PER_EXPERT=triton.next_power_of_2(block_size), num_warps=CFG["num_warps"])


def _forced(thr):

    def f(*a, **k):
        old = CFG["multi_wg_min_numel"]
        CFG["multi_wg_min_numel"] = thr
        try:
            moe_align_cpy(*a, **k)
        finally:
            CFG["multi_wg_min_numel"] = old

    return f


moe_align_cpy_1wg = _forced(1 << 62)
moe_align_cpy_mwg = _forced(0)
