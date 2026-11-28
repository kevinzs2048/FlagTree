"""topk_softmax implementations: vllm HIP (code object via torch's HIP runtime),
FlagGems Triton, CPY."""
import ctypes as C, glob, importlib, os, sys
import torch, triton
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpy_topk_softmax as K
_rt = _fn = None


def _load():
    global _rt, _fn
    torch.empty(1, device="cuda")
    _rt = C.CDLL(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0])
    mod = C.c_void_p()
    assert _rt.hipModuleLoad(C.byref(mod), os.path.join(HERE, "topk_softmax_vllm.hsaco").encode()) == 0
    _fn = {}
    for E in (64, 128, 256):
        for W in (1, 2, 4):
            f = C.c_void_p()
            assert _rt.hipModuleGetFunction(C.byref(f), mod, f"vllm_topk_softmax_e{E}_w{W}".encode()) == 0
            _fn[E, W] = f
    for E in (128, 256):
        f = C.c_void_p()
        assert _rt.hipModuleGetFunction(C.byref(f), mod, f"strong_dpp_e{E}_k8".encode()) == 0
        _fn["dpp", E] = f
    _rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3


def vllm_hip(w, i, src, g, renormalize=False, W=4):
    if _rt is None:
        _load()
    T, E = g.shape
    k = w.shape[-1]
    rpw = 2 if E == 64 else 1  # rows per warp (TopkConstants on wave32)
    blocks = triton.cdiv(triton.cdiv(T, rpw), W)
    P = lambda t: C.c_void_p(t.data_ptr())
    args = [P(g), P(w), P(i), P(src), C.c_int32(T), C.c_int32(k)]
    params = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
    assert _rt.hipModuleLaunchKernel(_fn[E, W], blocks, 1, 1, 32, W, 1, 0, torch.cuda.current_stream().cuda_stream,
                                     params, None) == 0
    if renormalize:  # vLLM does this in Python after the kernel
        w.div_(w.sum(-1, keepdim=True))


def strong_dpp(w, i, src, g, renormalize=False):
    if _rt is None:
        _load()
    T, E = g.shape
    assert w.shape[-1] == 8 and E in (128, 256) and not renormalize
    P = lambda t: C.c_void_p(t.data_ptr())
    args = [P(g), P(w), P(i), P(src), C.c_int32(T)]
    params = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
    assert _rt.hipModuleLaunchKernel(_fn["dpp", E], T, 1, 1, 32, 1, 1, 0, torch.cuda.current_stream().cuda_stream,
                                     params, None) == 0


def gems(w, i, src, g, renormalize=False):
    importlib.import_module("flag_gems.fused.topk_softmax")
    sys.modules["flag_gems.fused.topk_softmax"].topk_softmax(w, i, src, g, renormalize)


def cpy(w, i, src, g, renormalize=False):
    K.topk_softmax_cpy(w, i, src, g, renormalize)


IMPLS = {"vllm_hip": vllm_hip, "strong_w1": lambda *a, **k: vllm_hip(*a, W=1, **k),
         "strong_w2": lambda *a, **k: vllm_hip(*a, W=2, **k), "strong_dpp": strong_dpp, "gems": gems, "cpy": cpy}


def reference(g, k, renormalize=False):
    p = torch.softmax(g.double(), dim=-1)
    w, idx = p.topk(k, dim=-1)
    if renormalize:
        w = w / w.sum(-1, keepdim=True)
    return w.float(), idx.int()


def outputs(T, k):
    return (torch.full((T, k), -1.0, device="cuda"), torch.full((T, k), -7, dtype=torch.int32, device="cuda"),
            torch.full((T, k), -7, dtype=torch.int32, device="cuda"))


def check(g, k, w, i, src, renormalize=False, atol=2e-6):
    rw, ri = reference(g, k, renormalize)
    T = g.shape[0]
    exp_src = (torch.arange(k, device="cuda")[None, :] * T + torch.arange(T, device="cuda")[:, None]).int()
    return (torch.equal(i, ri) and torch.allclose(w, rw, atol=atol, rtol=1e-5) and torch.equal(src, exp_src))
