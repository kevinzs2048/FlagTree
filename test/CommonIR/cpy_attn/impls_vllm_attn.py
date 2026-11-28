"""vLLM v0.11.0 HIP paged decode attention, loaded as standalone code objects through torch's own HIP runtime.

vllm_rocm: csrc/rocm/attention.cu gfx11 (navi) WMMA path, launched like paged_attention_custom_launcher_navi
           (PARTITION_SIZE 256, 256 threads, grid (B, P, Hkv); reduce grid (Hq, B) x HEAD_SIZE, NPAR_LOOPS=ceil(P/32)).
vllm_v2:   csrc/attention generic paged_attention_v2 (PARTITION_SIZE 512, 128 threads, grid (Hq, B, P);
           reduce grid (Hq, B) x 128, dyn smem 2*P*4).
vllm_v1:   generic paged_attention_v1 (grid (Hq, B, 1) x 128, dyn smem max(pad16(max_seq_len)*4, 1024)).
All launches go on torch.cuda.current_stream(), no host sync; scratch is cached per shape (CUDA-graph capturable
once warmed up for that shape).
"""
import ctypes as C, glob, os
import torch
from attn_common import to_vllm_layout

HERE = os.path.dirname(os.path.abspath(__file__))
_rt = None
_fn = {}
_scratch = {}
_TN = {torch.bfloat16: "bf16", torch.float16: "f16"}
NAVI_GQA = (1, 4, 8)
NAVI_NPAR = range(1, 9)  # 8 * 32 partitions * 256 tokens = 64K context


def _load():
    global _rt
    torch.empty(1, device="cuda")
    _rt = C.CDLL(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0])
    _rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3

    def get(mod, name):
        f = C.c_void_p()
        assert _rt.hipModuleGetFunction(C.byref(f), mod, name.encode()) == 0, name
        return f

    for so, names in (("pa_rocm_navi.hsaco", [f"pa_navi_qkv_{t}_g{g}" for t in _TN.values() for g in NAVI_GQA] +
                       [f"pa_navi_reduce_{t}_np{n}" for t in _TN.values() for n in NAVI_NPAR]),
                      ("pa_vllm_v2.hsaco", [f"pa_{k}_{t}" for t in _TN.values() for k in ("v2", "v2_reduce", "v1")])):
        mod = C.c_void_p()
        assert _rt.hipModuleLoad(C.byref(mod), os.path.join(HERE, so).encode()) == 0, so
        for n in names:
            _fn[n] = get(mod, n)


def _launch(name, grid, block, smem, args):
    params = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
    r = _rt.hipModuleLaunchKernel(_fn[name], grid[0], grid[1], grid[2], block, 1, 1, smem,
                                  torch.cuda.current_stream().cuda_stream, params, None)
    assert r == 0, (name, r)


def _scr(kind, B, Hq, D, P, dtype):
    key = (kind, B, Hq, D, P, dtype)
    s = _scratch.get(key)
    if s is None:
        s = (torch.empty(B, Hq, P, device="cuda", dtype=torch.float32),  # exp_sums
             torch.empty(B, Hq, P, device="cuda", dtype=torch.float32),  # max_logits
             torch.empty(B, Hq, P, D, device="cuda", dtype=dtype))  # tmp_out
        _scratch[key] = s
    return s


P_ = lambda t: C.c_void_p(t.data_ptr())
I_ = C.c_int32


def _common(c):
    if _rt is None:
        _load()
    assert c.D == 128 and c.BS == 16 and c.dtype in _TN and c.q.is_contiguous()
    K, V = to_vllm_layout(c)
    return K, V, _TN[c.dtype]


def vllm_rocm(c, out):
    K, V, t = _common(c)
    G = c.Hq // c.Hkv
    assert G in NAVI_GQA, G
    P = (c.max_seq_len + 255) // 256
    npar = (P + 31) // 32
    assert npar in NAVI_NPAR, npar
    es, ml, tmp = _scr("navi", c.B, c.Hq, c.D, P, c.dtype)
    _launch(f"pa_navi_qkv_{t}_g{G}", (c.B, P, c.Hkv), 256, 0, [
        P_(c.q), P_(K), P_(V), I_(c.Hkv), C.c_float(c.scale), P_(c.block_tables), P_(c.seq_lens),
        I_(c.block_tables.shape[1]), I_(c.q.stride(0)), I_(K.stride(0)), I_(K.stride(1)), P_(es), P_(ml), P_(tmp),
        P_(out), I_((c.max_seq_len + c.BS - 1) // c.BS)])
    _launch(f"pa_navi_reduce_{t}_np{npar}", (c.Hq, c.B, 1), c.D, 0,
            [P_(out), P_(es), P_(ml), P_(tmp), P_(c.seq_lens), I_(P)])


def vllm_v2(c, out):
    K, V, t = _common(c)
    P = (c.max_seq_len + 511) // 512
    es, ml, tmp = _scr("v2", c.B, c.Hq, c.D, P, c.dtype)
    smem = max(512 * 4, (128 // 32 // 2) * c.D * 4)
    _launch(f"pa_v2_{t}", (c.Hq, c.B, P), 128, smem, [
        P_(es), P_(ml), P_(tmp), P_(c.q), P_(K), P_(V), I_(c.Hkv), C.c_float(c.scale), P_(c.block_tables),
        P_(c.seq_lens), I_(c.block_tables.shape[1]), I_(c.q.stride(0)), I_(K.stride(0)), I_(K.stride(1))])
    _launch(f"pa_v2_reduce_{t}", (c.Hq, c.B, 1), 128, 2 * P * 4,
            [P_(out), P_(es), P_(ml), P_(tmp), P_(c.seq_lens), I_(P)])


V1_MAX_SEQ = 8192  # vLLM uses v1 only for max_seq_len <= 8192; logits live in LDS (64 KiB on gfx1151)


def vllm_v1(c, out):
    K, V, t = _common(c)
    assert c.max_seq_len <= V1_MAX_SEQ
    smem = max((c.max_seq_len + c.BS - 1) // c.BS * c.BS * 4, (128 // 32 // 2) * c.D * 4)
    _launch(f"pa_v1_{t}", (c.Hq, c.B, 1), 128, smem, [
        P_(out), P_(c.q), P_(K), P_(V), I_(c.Hkv), C.c_float(c.scale), P_(c.block_tables), P_(c.seq_lens),
        I_(c.block_tables.shape[1]), I_(c.q.stride(0)), I_(K.stride(0)), I_(K.stride(1))])


IMPLS = {"vllm_rocm": vllm_rocm, "vllm_v2": vllm_v2, "vllm_v1": vllm_v1}
