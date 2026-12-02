"""CPY MoE router top-k softmax (vLLM topk_softmax semantics).

topk_weights[t, j] = softmax(gating[t])[e_j], topk_indices[t, j] = e_j for the k
largest experts in descending order (lower expert index wins ties),
token_expert_indices[t, j] = j * num_tokens + t. Optional renormalize divides
the k weights by their sum.

Static per-shape configuration travels in a C-layout struct (num_experts, k,
renormalize); the tensors are plain kernel arguments (they change every call).
Selection packs (order-preserving key of the logit, ~expert) into 64 bits, so
each of the k steps is ONE row reduction that yields value and index together
(the C kernel does a value shuffle and an index shuffle per step). Selecting on
logits is equivalent to selecting on the softmax (monotonic map).
"""
import ctypes as C

import torch
import triton
import triton.language as tl


@tl.struct_type
class GateCfg(C.Structure):
    _fields_ = [("num_experts", C.c_int32), ("k", C.c_int32), ("renormalize", C.c_int32)]


@triton.jit
def cpy_topk_softmax_kernel(cfg, gating, weights, indices, token_expert, num_tokens, E_PAD: tl.constexpr,
                            K: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr):
    num_experts = cfg.num_experts
    renorm = cfg.renormalize
    pid = tl.program_id(0)
    r = pid * ROWS + tl.arange(0, ROWS)
    rm = r < num_tokens
    e = tl.arange(0, E_PAD)
    em = e < num_experts
    x = tl.load(gating + r[:, None] * num_experts + e[None, :], mask=rm[:, None] & em[None, :], other=-float("inf"))
    m = tl.max(x, axis=1)
    s = tl.sum(tl.exp(x - m[:, None]), axis=1)
    inv = 1.0 / s
    jo = tl.arange(0, K)
    w_acc = tl.zeros([ROWS, K], tl.float32)
    i_acc = tl.zeros([ROWS, K], tl.int32)
    if PACKED:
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
    else:
        # value + index reduction (lower index wins ties), on probabilities like vLLM
        p = tl.where(em[None, :], tl.exp(x - m[:, None]) * inv[:, None], -1.0)
        for j in tl.static_range(K):
            w, idx = tl.max(p, axis=1, return_indices=True, return_indices_tie_break_left=True)
            w_acc = tl.where(jo[None, :] == j, w[:, None], w_acc)
            i_acc = tl.where(jo[None, :] == j, idx[:, None].to(tl.int32), i_acc)
            p = tl.where(e[None, :] == idx[:, None], -1.0, p)
    if renorm != 0:
        w_acc = w_acc / tl.sum(w_acc, axis=1)[:, None]
    o = r[:, None] * K + jo[None, :]
    tl.store(weights + o, w_acc, mask=rm[:, None])
    tl.store(indices + o, i_acc, mask=rm[:, None])
    tl.store(token_expert + o, jo[None, :] * num_tokens + r[:, None], mask=rm[:, None])


import json as _json, os as _os
CFG = {"rows": 1, "num_warps": 1, "packed": 0, "packed_small_T": 512}  # gfx1151 sweep: 1 row x 1 warp per program
CFG.update(_json.loads(_os.environ.get("CPY_TS_CFG", "{}")))
_cfg = {}


def topk_softmax_cpy(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False):
    T, E = gating_output.shape
    k = topk_weights.shape[-1]
    assert gating_output.dtype == torch.float32 and gating_output.is_contiguous()
    assert k == triton.next_power_of_2(k), "k must be a power of two here"
    key = (E, k, bool(renormalize))
    view = _cfg.get(key)
    if view is None:
        view = _cfg[key] = GateCfg(E, k, int(bool(renormalize))).to_device("cuda")
    R = CFG["rows"]
    cpy_topk_softmax_kernel[(triton.cdiv(T, R), )](view, gating_output, topk_weights, topk_indices,
                                                    token_expert_indices, T, E_PAD=triton.next_power_of_2(E), K=k,
                                                    ROWS=R, PACKED=1 if T <= CFG["packed_small_T"] else CFG["packed"],
                                                    num_warps=CFG["num_warps"])
