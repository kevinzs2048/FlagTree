"""Launcher for the strong HIP C top-k (topk_strong.hip) through torch's HIP runtime."""
import ctypes as C
import glob
import os

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
_rt = _fn = None
_bufs = {}


def _load():
    global _rt, _fn
    torch.empty(1, device="cuda")
    lib = glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0]
    _rt = C.CDLL(lib)
    mod = C.c_void_p()
    assert _rt.hipModuleLoad(C.byref(mod), os.path.join(HERE, "topk_strong.hsaco").encode()) == 0
    _fn = {}
    for n in ("topk_s1_u32", "topk_s1_u16", "topk_s1w_u32", "topk_s1w_u16", "topk_s2_u32", "topk_s2_u16"):
        f = C.c_void_p()
        assert _rt.hipModuleGetFunction(C.byref(f), mod, n.encode()) == 0, n
        _fn[n] = f
    _rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3


def _launch(name, gx, gy, block, args):
    params = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
    err = _rt.hipModuleLaunchKernel(_fn[name], gx, gy, 1, block, 1, 1, 0, torch.cuda.current_stream().cuda_stream,
                                    params, None)
    assert err == 0, (name, err)


def topk_hip_strong(x, k, wide=False):
    if _rt is None:
        _load()
    rows, n = x.shape
    assert k <= 64
    u = "u32" if x.element_size() == 4 else "u16"
    nc = triton.cdiv(n, 2048)
    assert nc * k <= 6144
    key = (rows, n, k, x.dtype)
    b = _bufs.get(key)
    if b is None:
        udt = torch.int32 if u == "u32" else torch.int16
        b = _bufs[key] = (torch.empty(rows * nc * k, dtype=udt, device="cuda"),
                          torch.empty(rows * nc * k, dtype=torch.int32, device="cuda"),
                          torch.empty(rows, k, dtype=x.dtype, device="cuda"),
                          torch.empty(rows, k, dtype=torch.int64, device="cuda"))
    ck, ci = b[0], b[1]
    ov = torch.empty(rows, k, dtype=x.dtype, device="cuda")  # fresh outputs per call, like torch.topk
    oi = torch.empty(rows, k, dtype=torch.int64, device="cuda")
    inf = {torch.float32: 0x7F800000, torch.bfloat16: 0x7F80, torch.float16: 0x7C00}[x.dtype]
    InfT = C.c_uint32 if u == "u32" else C.c_uint16
    P = lambda t: C.c_void_p(t.data_ptr())
    s1, nt = (f"topk_s1w_{u}", 256) if wide else (f"topk_s1_{u}", 64)
    _launch(s1, nc, rows, nt, [P(x), P(ck), P(ci), C.c_int32(n), C.c_int32(x.stride(0)), C.c_int32(k),
                                           C.c_int32(nc), InfT(inf)])
    _launch(f"topk_s2_{u}", rows, 1, 256, [P(ck), P(ci), P(ov), P(oi), C.c_int32(k), C.c_int32(nc)])
    return ov, oi


def topk_hip_strong_wide(x, k):
    return topk_hip_strong(x, k, wide=True)
