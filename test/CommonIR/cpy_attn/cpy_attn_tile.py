"""CPY paged decode attention, tile.* variant: same algorithm as cpy_attn.py, but the K and V
pages go global -> LDS explicitly (tle.gpu.alloc + tle.gpu.copy, i.e. tile.alloc / tile.copy on the
CommonIR path) and tl.dot reads its operands from those buffers.
  NS = 1: one LDS slot per operand.
  NS = 2: two-slot ring, the copy of page i+1 is issued before page i is computed (prefetch).
The merge of split partials is unchanged (cross-workgroup -> global memory)."""
import ctypes as C
import json, os

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

import cpy_attn as base


@triton.jit
def _page_copy(kc, vc, kslot, vslot, btb, pg, t_end, tt, d, HKV: tl.constexpr, D: tl.constexpr, h):
    t = pg * 16 + tt
    tm = t < t_end
    page = tl.load(btb + t // 16, mask=tm, other=0)
    row = ((page.to(tl.int64) * 16 + (t % 16)) * HKV + h) * D
    tle.gpu.copy(kc + row[:, None] + d[None, :], kslot, [16, D], mask=tm[:, None])
    tle.gpu.copy(vc + row[:, None] + d[None, :], vslot, [16, D], mask=tm[:, None])


@triton.jit
def cpy_paged_decode_tile(cfg, q, kc, vc, bt, seq_lens, out, HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                          D: tl.constexpr, BF16: tl.constexpr, NS: tl.constexpr, CH1: tl.constexpr = 64,
                          CH2: tl.constexpr = 8):
    h = tl.program_id(0)
    s = tl.program_id(1)
    b = tl.program_id(2)
    L = tl.load(seq_lens + b)
    npages = (L + 15) // 16
    sp = cfg.split_pages
    nsplit = (npages + sp - 1) // sp
    if s < nsplit:
        DT: tl.constexpr = tl.bfloat16 if BF16 else tl.float16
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
        tt = tl.arange(0, 16)
        kbuf = tle.gpu.alloc([NS, 16, D], dtype=DT, layout=None, scope=tle.gpu.smem)
        vbuf = tle.gpu.alloc([NS, 16, D], dtype=DT, layout=None, scope=tle.gpu.smem)
        if NS > 1:
            _page_copy(kc, vc, kbuf.slot(0), vbuf.slot(0), btb, p0, t_end, tt, d, HKV, D, h)
        for pg in range(p0, p1):
            i = pg - p0
            if NS > 1:
                if pg + 1 < p1:
                    nx = (i + 1) % NS
                    _page_copy(kc, vc, kbuf.slot(nx), vbuf.slot(nx), btb, pg + 1, t_end, tt, d, HKV, D, h)
                cur = i % NS
            else:
                cur = i * 0
                _page_copy(kc, vc, kbuf.slot(cur), vbuf.slot(cur), btb, pg, t_end, tt, d, HKV, D, h)
            tm = pg * 16 + tt < t_end
            k = kbuf.slot(cur).load(writable=False)
            sc = tl.dot(qt, tl.trans(k))
            sc = tl.where(tm[None, :], sc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(sc - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = vbuf.slot(cur).load(writable=False)
            acc = acc * alpha[:, None] + tl.dot(p.to(DT), v)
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
            if ticket == nsplit - 1:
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
                    w = tl.exp2(mm - M[None, :])
                    S += tl.sum(w * ll, axis=0)
                    po_t = tl.load(base_o + (i0 + cj)[:, None, None] * G * D + gg[None, :, None] * D + d[None, None, :],
                                   mask=im[:, None, None], other=0.0)
                    O += tl.sum(w[:, :, None] * po_t, axis=0)
                oo = (b * HQ + h * G + gg)[:, None] * D + d[None, :]
                tl.store(out + oo, (O / S[:, None]).to(out.dtype.element_ty))
                tl.store(cfg.counters + bh, 0)


_state = {}


def paged_decode_tile(c, out, NS=2, num_warps=None):
    G = c.Hq // c.Hkv
    assert G & (G - 1) == 0
    sp, nsplit = base.plan(c.B, c.Hkv, c.max_seq_len, {**base.CFG, "pages": 1})
    key = (c.B, c.Hkv, G, c.block_tables.stride(0), sp, nsplit, float(c.scale))
    st = _state.get(key)
    if st is None:
        part_o = torch.empty(c.B * c.Hkv * nsplit * G * c.D, device="cuda")
        part_ml = torch.empty(c.B * c.Hkv * nsplit * 2 * G, device="cuda")
        counters = torch.zeros(c.B * c.Hkv, dtype=torch.int32, device="cuda")
        F = lambda t, ty: C.cast(C.c_void_p(t.data_ptr()), C.POINTER(ty))
        view = base.PagedCfg(F(part_o, C.c_float), F(part_ml, C.c_float), F(counters, C.c_int32),
                             c.block_tables.stride(0), sp, nsplit, c.scale * 1.4426950408889634).to_device("cuda")
        st = _state[key] = (view, part_o, part_ml, counters)
    cpy_paged_decode_tile[(c.Hkv, nsplit, c.B)](st[0], c.q, c.k_cache, c.v_cache, c.block_tables, c.seq_lens, out,
                                                HKV=c.Hkv, G=G, GP=max(16, G), D=c.D,
                                                BF16=c.q.dtype == torch.bfloat16, NS=NS,
                                                num_warps=num_warps or base.CFG["num_warps"])
