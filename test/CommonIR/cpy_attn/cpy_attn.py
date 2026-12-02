"""CPY paged decode attention (one query token per sequence), KV layout [num_blocks, 16, Hkv, D].

Same algorithm as the strong C kernel (pa_strong.hip), written in the Python DSL:
  * grid (kv_head, split, seq) -- kv heads fastest, so the Hkv rows of a token (one DRAM row in this
    layout) are read by neighbouring workgroups at about the same time;
  * one workgroup = one (seq, kv_head, split) and all G query heads sharing that KV head;
  * scores / P.V with tl.dot (WMMA on gfx11; G padded to 16 rows) and an online softmax over tiles;
  * split-KV merged INSIDE the kernel: every workgroup writes (O, m, l), takes an acq_rel ticket;
    the last one of its (seq, kv_head) merges all partials and resets the ticket -> one launch.
Static per-shape state (scratch pointers, strides, split size) travels in a C-layout struct.
"""
import ctypes as C
import json, os

import torch
import triton
import triton.language as tl


@tl.struct_type
class PagedCfg(C.Structure):
    _fields_ = [("part_o", C.POINTER(C.c_float)), ("part_ml", C.POINTER(C.c_float)),
                ("counters", C.POINTER(C.c_int32)), ("bt_stride", C.c_int32), ("split_pages", C.c_int32),
                ("max_splits", C.c_int32), ("scale_log2", C.c_float)]


@triton.jit
def cpy_paged_decode(cfg, q, kc, vc, bt, seq_lens, out, HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                     D: tl.constexpr, PAGES: tl.constexpr, CH1: tl.constexpr = 64,
                     CH2: tl.constexpr = 8):
    h = tl.program_id(0)
    s = tl.program_id(1)
    b = tl.program_id(2)
    L = tl.load(seq_lens + b)
    npages = (L + 15) // 16
    sp = cfg.split_pages
    nsplit = (npages + sp - 1) // sp
    if s < nsplit:
        TILE: tl.constexpr = PAGES * 16
        g = tl.arange(0, GP)
        d = tl.arange(0, D)
        gm = g < G
        HQ: tl.constexpr = HKV * G
        qt = tl.load(q + (b * HQ + h * G + g)[:, None] * D + d[None, :], mask=gm[:, None], other=0.0)
        qt = (qt.to(tl.float32) * cfg.scale_log2).to(qt.dtype)
        p0 = s * sp
        p1 = tl.minimum(p0 + sp, npages)
        t_end = tl.minimum(p1 * 16, L)
        m_i = tl.full([GP], -float("inf"), tl.float32)
        l_i = tl.zeros([GP], tl.float32)
        acc = tl.zeros([GP, D], tl.float32)
        btb = bt + b * cfg.bt_stride
        tt = tl.arange(0, TILE)
        for pg in range(p0, p1, PAGES):
            t = pg * 16 + tt
            tm = t < t_end
            page = tl.load(btb + t // 16, mask=tm, other=0)
            row = ((page.to(tl.int64) * 16 + (t % 16)) * HKV + h) * D
            k = tl.load(kc + row[:, None] + d[None, :], mask=tm[:, None], other=0.0)
            sc = tl.dot(qt, tl.trans(k))  # [GP, TILE], already in log2 units
            sc = tl.where(tm[None, :], sc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(vc + row[:, None] + d[None, :], mask=tm[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        o_off = (b * HQ + h * G + g)[:, None] * D + d[None, :]
        if nsplit == 1:
            tl.store(out + o_off, (acc / l_i[:, None]).to(out.dtype.element_ty), mask=gm[:, None])
        else:
            bh = b * HKV + h
            ms = cfg.max_splits
            po = cfg.part_o + (bh * ms + s) * G * D
            pml = cfg.part_ml + (bh * ms + s) * 2 * G
            tl.store(po + g[:, None] * D + d[None, :], acc, mask=gm[:, None])
            tl.store(pml + g, m_i, mask=gm)
            tl.store(pml + G + g, l_i, mask=gm)
            ticket = tl.atomic_add(cfg.counters + bh, 1, sem="acq_rel")
            if ticket == nsplit - 1:  # last workgroup of this (seq, kv_head): merge, CH splits per step
                base_o = cfg.part_o + bh * ms * G * D
                base_ml = cfg.part_ml + bh * ms * 2 * G
                gg = tl.arange(0, G)
                ci = tl.arange(0, CH1)
                M = tl.full([G], -float("inf"), tl.float32)
                for i0 in range(0, nsplit, CH1):
                    mm = tl.load(base_ml + (i0 + ci)[:, None] * 2 * G + gg[None, :], mask=(i0 + ci)[:, None] < nsplit,
                                 other=-float("inf"))
                    M = tl.maximum(M, tl.max(mm, axis=0))
                S = tl.zeros([G], tl.float32)
                O = tl.zeros([G, D], tl.float32)
                cj = tl.arange(0, CH2)
                for i0 in range(0, nsplit, CH2):
                    im = (i0 + cj) < nsplit
                    mm = tl.load(base_ml + (i0 + cj)[:, None] * 2 * G + gg[None, :], mask=im[:, None],
                                 other=-float("inf"))
                    ll = tl.load(base_ml + (i0 + cj)[:, None] * 2 * G + G + gg[None, :], mask=im[:, None], other=0.0)
                    w = tl.exp2(mm - M[None, :])  # [CH2, G]
                    S += tl.sum(w * ll, axis=0)
                    po_t = tl.load(base_o + (i0 + cj)[:, None, None] * G * D + gg[None, :, None] * D + d[None, None, :],
                                   mask=im[:, None, None], other=0.0)
                    O += tl.sum(w[:, :, None] * po_t, axis=0)
                oo = (b * HQ + h * G + gg)[:, None] * D + d[None, :]
                tl.store(out + oo, (O / S[:, None]).to(out.dtype.element_ty))
                tl.store(cfg.counters + bh, 0)


CFG = {"target_wg": 80, "min_pages": 4, "max_pages": 64, "pages": 1, "num_warps": 4}  # gfx1151 sweep: 1 page / iter, 4 warps
CFG.update(json.loads(os.environ.get("CPY_ATTN_CFG", "{}")))
_state = {}


def plan(B, Hkv, max_seq_len, cfg=None):
    cfg = cfg or CFG
    npages = triton.cdiv(max_seq_len, 16)
    want = max(1, triton.cdiv(cfg["target_wg"], B * Hkv))
    sp = max(min(triton.cdiv(npages, want), cfg["max_pages"]), min(cfg["min_pages"], npages))
    sp = triton.cdiv(sp, cfg["pages"]) * cfg["pages"]  # whole tiles per split
    return sp, triton.cdiv(npages, sp)


def paged_decode_cpy(c, out):
    G = c.Hq // c.Hkv
    assert G & (G - 1) == 0, "G must be a power of two"
    sp, nsplit = plan(c.B, c.Hkv, c.max_seq_len)
    key = (c.B, c.Hkv, G, c.block_tables.stride(0), sp, nsplit, float(c.scale))
    st = _state.get(key)
    if st is None:
        part_o = torch.empty(c.B * c.Hkv * nsplit * G * c.D, device="cuda")
        part_ml = torch.empty(c.B * c.Hkv * nsplit * 2 * G, device="cuda")
        counters = torch.zeros(c.B * c.Hkv, dtype=torch.int32, device="cuda")
        view = PagedCfg(C.cast(C.c_void_p(part_o.data_ptr()), C.POINTER(C.c_float)), C.cast(C.c_void_p(part_ml.data_ptr()),
                                                                               C.POINTER(C.c_float)),
                        C.cast(C.c_void_p(counters.data_ptr()), C.POINTER(C.c_int32)), c.block_tables.stride(0), sp, nsplit,
                        c.scale * 1.4426950408889634).to_device("cuda")
        st = _state[key] = (view, part_o, part_ml, counters)
    cpy_paged_decode[(c.Hkv, nsplit, c.B)](st[0], c.q, c.k_cache, c.v_cache, c.block_tables, c.seq_lens, out,
                                           HKV=c.Hkv, G=G, GP=max(16, G), D=c.D, PAGES=CFG["pages"],
                                           num_warps=CFG["num_warps"])
