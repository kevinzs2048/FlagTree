"""Paged decode attention implementations on one interface: fn(c, out) with c = attn_common.Case.

strong*/coop* : hand-written HIP C (pa_strong.hip two-pass v1; pa_strong2.hip single-pass online softmax,
                 _pf = register double buffer, _coop = every wave takes 16/NW tokens of every page), flash layout.
vllm_rocm/v2/v1: vLLM v0.11.0 HIP C (impls_vllm_attn.py), vLLM v0 layout.
triton_vllm    : vLLM v0.11.0 Triton unified attention (third/), flash layout.
gems           : FlagGems Triton flash_attn_varlen_func with block_table, flash layout (needs GEMS_VENDOR=amd).
torch_sdpa     : torch SDPA on KV gathered to contiguous ONCE outside timing (not paged; reference point).
cpy            : cpy_attn.py.
"""
import ctypes as C, glob, json, os, sys
import torch, triton
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third"))
import attn_common as A

CU = torch.cuda.get_device_properties(0).multi_processor_count
_rt = None
_fn = {}
_scratch = {}
SCFG = {"target_wg": 2 * CU, "min_pages": 4, "max_pages": 64}
SCFG.update(json.loads(os.environ.get("STRONG_ATTN_CFG", "{}")))


def _load():
    global _rt
    torch.empty(1, device="cuda")
    _rt = C.CDLL(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0])
    _rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
    mod = C.c_void_p()
    assert _rt.hipModuleLoad(C.byref(mod), os.path.join(HERE, os.environ.get("STRONG_HSACO", "pa_strong.hsaco")).encode()) == 0
    for dt in ("bf16", "f16"):
        for G in (4, 8):
            f = C.c_void_p()
            assert _rt.hipModuleGetFunction(C.byref(f), mod, f"pa_strong_{dt}_g{G}".encode()) == 0
            _fn[dt, G] = f
    mod2 = C.c_void_p()
    assert _rt.hipModuleLoad(C.byref(mod2), os.path.join(HERE, "pa_strong2.hsaco").encode()) == 0
    for dt in ("bf16", "f16"):
        for G in (4, 8):
            for NW in (1, 2, 4, 8):
                for suf in (("_coop",) if NW == 1 else ("", "_pf", "_coop")):
                    f = C.c_void_p()
                    assert _rt.hipModuleGetFunction(C.byref(f), mod2, f"pa2_{dt}_g{G}_w{NW}{suf}".encode()) == 0
                    _fn[dt, G, NW, suf] = f


def split_plan(B, Hkv, max_seq_len, max_pages, cfg=None):
    cfg = cfg or SCFG
    npages = triton.cdiv(max_seq_len, 16)
    want = max(1, triton.cdiv(cfg["target_wg"], B * Hkv))
    sp = triton.cdiv(npages, want)
    sp = max(min(sp, max_pages), min(cfg["min_pages"], npages))
    sp = max(min(sp, max_pages), triton.cdiv(npages, 1024))  # merge keeps <= 1024 split weights in LDS
    return sp, triton.cdiv(npages, sp)


def strong(c, out, NW=0, suf=""):
    if _rt is None:
        _load()
    G = c.Hq // c.Hkv
    dt = "bf16" if c.dtype == torch.bfloat16 else "f16"
    SP = (64 if G == 4 else 32) if NW == 0 else 1 << 20  # v1 keeps the split's logits in LDS
    sp, nsplit = split_plan(c.B, c.Hkv, c.max_seq_len, min(SP, SCFG["max_pages"]))
    key = ("strong", c.B, c.Hkv, G, nsplit)
    if key not in _scratch:
        _scratch[key] = (torch.empty(c.B * c.Hkv * nsplit * G * 128, device="cuda"),
                         torch.empty(c.B * c.Hkv * nsplit * 2 * G, device="cuda"),
                         torch.zeros(c.B * c.Hkv, dtype=torch.int32, device="cuda"))
    po, pml, cnt = _scratch[key]
    P = lambda t: C.c_void_p(t.data_ptr())
    args = [P(c.q), P(c.k_cache), P(c.v_cache), P(c.block_tables), P(c.seq_lens), P(out), P(po), P(pml), P(cnt),
            C.c_int32(c.block_tables.stride(0)), C.c_int32(c.Hkv), C.c_int32(sp), C.c_int32(nsplit),
            C.c_float(c.scale * 1.4426950408889634)]
    params = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
    assert _rt.hipModuleLaunchKernel(_fn[(dt, G) if NW == 0 else (dt, G, NW, suf)], c.Hkv, nsplit, c.B, 32 * (NW or 8), 1, 1, 0,
                                     torch.cuda.current_stream().cuda_stream, params, None) == 0


def triton_vllm(c, out):
    import triton_unified_attention as U
    if not hasattr(c, "_cu_q"):
        c._cu_q = torch.arange(c.B + 1, device="cuda", dtype=torch.int32)
    U.unified_attention(q=c.q, k=c.k_cache, v=c.v_cache, out=out, cu_seqlens_q=c._cu_q, max_seqlen_q=1,
                        seqused_k=c.seq_lens, max_seqlen_k=c.max_seq_len, softmax_scale=c.scale, causal=True,
                        window_size=(-1, -1), block_table=c.block_tables, softcap=0, q_descale=None,
                        k_descale=None, v_descale=None)


def gems(c, out):
    """FlagGems Triton flash_attn_varlen_func with a block table (vLLM V1 calling convention), TLE off tree."""
    import importlib
    importlib.import_module("flag_gems.ops.attention")
    F = sys.modules["flag_gems.ops.attention"].flash_attn_varlen_func
    if not hasattr(c, "_cu_q"):
        c._cu_q = torch.arange(c.B + 1, device="cuda", dtype=torch.int32)
    F(c.q, c.k_cache, c.v_cache, max_seqlen_q=1, cu_seqlens_q=c._cu_q, max_seqlen_k=c.max_seq_len,
      seqused_k=c.seq_lens, softmax_scale=c.scale, causal=True, block_table=c.block_tables, out=out)


def torch_sdpa(c, out):
    """Contiguous KV gathered once outside timing; equal-length batches only."""
    if not hasattr(c, "_kv"):
        L = c.max_seq_len
        pages = c.block_tables[:, :triton.cdiv(L, 16)].long()
        k = c.k_cache[pages].reshape(c.B, -1, c.Hkv, c.D)[:, :L].transpose(1, 2).contiguous()
        v = c.v_cache[pages].reshape(c.B, -1, c.Hkv, c.D)[:, :L].transpose(1, 2).contiguous()
        c._kv = (k, v)
    k, v = c._kv
    o = torch.nn.functional.scaled_dot_product_attention(c.q.unsqueeze(2), k, v, scale=c.scale, enable_gqa=True)
    out.copy_(o.squeeze(2))


IMPLS = {"gems": gems, "strong": strong, "strong2_w2": lambda c, o: strong(c, o, 2), "strong2_w4": lambda c, o: strong(c, o, 4),
         "strong2_w8": lambda c, o: strong(c, o, 8), "strong3_w2": lambda c, o: strong(c, o, 2, "_pf"),
         "strong3_w4": lambda c, o: strong(c, o, 4, "_pf"), "coop_w1": lambda c, o: strong(c, o, 1, "_coop"),
         "coop_w2": lambda c, o: strong(c, o, 2, "_coop"), "coop_w4": lambda c, o: strong(c, o, 4, "_coop"),
         "coop_w8": lambda c, o: strong(c, o, 8, "_coop"), "strong3_w8": lambda c, o: strong(c, o, 8, "_pf"), "triton_vllm": triton_vllm, "torch_sdpa": torch_sdpa}
try:
    import impls_vllm_attn as V
    IMPLS["vllm_rocm"] = lambda c, out: V.vllm_rocm(A.to_vllm_layout(c) and c, out)
    IMPLS["vllm_v2"] = lambda c, out: V.vllm_v2(A.to_vllm_layout(c) and c, out)
    IMPLS["vllm_v1"] = lambda c, out: V.vllm_v1(A.to_vllm_layout(c) and c, out)
except Exception as ex:  # noqa
    print("vllm HIP impls not available:", ex, file=sys.stderr)
try:
    import cpy_attn
    IMPLS[os.environ.get("CPY_NAME", "cpy")] = cpy_attn.paged_decode_cpy
except ImportError as ex:
    print("cpy not available:", ex, file=sys.stderr)
