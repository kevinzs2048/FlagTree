"""CPY topk_softmax, tile.* variant.

A workgroup takes ROWS tokens. The [ROWS, E] logits tile is copied global -> LDS with
tle.gpu.copy (tile.alloc / tile.copy on the CommonIR path, coalesced), then read back with
tle.gpu.set_layout in a layout where one row lives on LPR lanes only (E/LPR values per lane):
the k selection steps reduce mostly inside a thread plus log2(LPR) cross-lane steps,
instead of 5 cross-lane steps per reduction with one row per wave.
STAGE=0 is the control: same layout, loaded straight from global (no LDS), so the effect of
the LDS staging and of the layout can be told apart."""
import ctypes as C
import json as _json, os as _os

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from cpy_topk_softmax import GateCfg


@triton.jit
def cpy_topk_softmax_tile_kernel(cfg, gating, weights, indices, token_expert, num_tokens, E_PAD: tl.constexpr,
                                 K: tl.constexpr, ROWS: tl.constexpr, LAYOUT: tl.constexpr, STAGE: tl.constexpr):
    num_experts = cfg.num_experts
    renorm = cfg.renormalize
    pid = tl.program_id(0)
    r = pid * ROWS + tl.arange(0, ROWS)
    rm = r < num_tokens
    e = tl.arange(0, E_PAD)
    em = e < num_experts
    ptrs = gating + r[:, None] * num_experts + e[None, :]
    msk = rm[:, None] & em[None, :]
    if STAGE:
        buf = tle.gpu.alloc([ROWS, E_PAD], dtype=tl.float32, layout=None, scope=tle.gpu.smem,
                            nv_mma_shared_layout=False)
        tle.gpu.copy(ptrs, buf, [ROWS, E_PAD], mask=msk, other=-float("inf"))
        x = tle.gpu.set_layout(buf.load(writable=False), LAYOUT)
    else:
        x = tle.gpu.set_layout(tl.load(ptrs, mask=msk, other=-float("inf")), LAYOUT)
    m = tl.max(x, axis=1)
    s = tl.sum(tl.exp(x - m[:, None]), axis=1)
    inv = 1.0 / s
    jo = tl.arange(0, K)
    w_acc = tl.zeros([ROWS, K], tl.float32)
    i_acc = tl.zeros([ROWS, K], tl.int32)
    b = x.to(tl.uint32, bitcast=True)
    top = tl.full(b.shape, 0x80000000, tl.uint32)
    full = tl.full(b.shape, 0xFFFFFFFF, tl.uint32)
    key = b ^ tl.where((b & top) != 0, full, top)
    lo = tl.full([E_PAD], 0xFFFFFFFF, tl.uint32) - e.to(tl.uint32)
    packed = (key.to(tl.uint64) << 32) | lo[None, :].to(tl.uint64)
    packed = tl.where(em[None, :], packed, tl.zeros_like(packed))
    for j in tl.static_range(K):
        best = tl.max(packed, axis=1)
        idx = (tl.full([ROWS], 0xFFFFFFFF, tl.uint32) - best.to(tl.uint32)).to(tl.int32)
        kb = (best >> 32).to(tl.uint32)
        t1 = tl.full([ROWS], 0x80000000, tl.uint32)
        vb = kb ^ tl.where((kb & t1) != 0, t1, tl.full([ROWS], 0xFFFFFFFF, tl.uint32))
        v = vb.to(tl.float32, bitcast=True)
        w = tl.exp(v - m) * inv
        w_acc = tl.where(jo[None, :] == j, w[:, None], w_acc)
        i_acc = tl.where(jo[None, :] == j, idx[:, None], i_acc)
        packed = tl.where(packed == best[:, None], tl.zeros_like(packed), packed)
    if renorm != 0:
        w_acc = w_acc / tl.sum(w_acc, axis=1)[:, None]
    o = r[:, None] * K + jo[None, :]
    tl.store(weights + o, w_acc, mask=rm[:, None])
    tl.store(indices + o, i_acc, mask=rm[:, None])
    tl.store(token_expert + o, jo[None, :] * num_tokens + r[:, None], mask=rm[:, None])


CFG = {"lpr": 8, "num_warps": 4, "stage": 1}
CFG.update(_json.loads(_os.environ.get("CPY_TS_TILE_CFG", "{}")))
_cfg = {}


def topk_softmax_tile(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False, **over):
    cf = {**CFG, **over}
    T, E = gating_output.shape
    k = topk_weights.shape[-1]
    assert gating_output.dtype == torch.float32 and gating_output.is_contiguous()
    assert k == triton.next_power_of_2(k)
    key = (E, k, bool(renormalize))
    view = _cfg.get(key)
    if view is None:
        view = _cfg[key] = GateCfg(E, k, int(bool(renormalize))).to_device("cuda")
    EP = triton.next_power_of_2(E)
    lpr, nw = cf["lpr"], cf["num_warps"]
    R = (32 // lpr) * nw
    lay = tle.gpu.BlockEncoding([1, EP // lpr], [32 // lpr, lpr], [nw, 1], [1, 0])
    cpy_topk_softmax_tile_kernel[(triton.cdiv(T, R), )](view, gating_output, topk_weights, topk_indices,
                                                         token_expert_indices, T, E_PAD=EP, K=k, ROWS=R, LAYOUT=lay,
                                                         STAGE=cf["stage"], num_warps=nw)
