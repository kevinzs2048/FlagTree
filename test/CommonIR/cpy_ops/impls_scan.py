import ctypes as C, glob, importlib, os, sys
import torch, triton
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpy_cumsum as K
_rt = _fn = None
_part = {}


def _load():
    global _rt, _fn
    torch.empty(1, device="cuda")
    _rt = C.CDLL(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0])
    mod = C.c_void_p()
    assert _rt.hipModuleLoad(C.byref(mod), os.path.join(HERE, "scan_strong.hsaco").encode()) == 0
    _fn = {}
    for nm in ("scan_partials", "scan_final"):
        f = C.c_void_p()
        assert _rt.hipModuleGetFunction(C.byref(f), mod, nm.encode()) == 0
        _fn[nm] = f
    _rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3


def _launch(nm, gx, gy, args):
    params = (C.c_void_p * len(args))(*[C.cast(C.pointer(a), C.c_void_p) for a in args])
    assert _rt.hipModuleLaunchKernel(_fn[nm], gx, gy, 1, 256, 1, 1, 0, torch.cuda.current_stream().cuda_stream,
                                     params, None) == 0


def strong(x):
    if _rt is None:
        _load()
    rows, n = x.shape
    nc = triton.cdiv(n, 4096)
    part = _part.get((rows, nc))
    if part is None:
        part = _part[(rows, nc)] = torch.empty(rows * nc, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    P = lambda t: C.c_void_p(t.data_ptr())
    _launch("scan_partials", nc, rows, [P(x), P(part), C.c_int64(n), C.c_int64(x.stride(0)), C.c_int32(nc)])
    _launch("scan_final", nc, rows, [P(x), P(y), P(part), C.c_int64(n), C.c_int64(x.stride(0)), C.c_int32(nc)])
    return y


def gems(x):
    importlib.import_module("flag_gems.ops.cumsum")
    return sys.modules["flag_gems.ops.cumsum"].cumsum(x, dim=-1)


IMPLS = {"torch": lambda x: torch.cumsum(x, dim=-1), "strong": strong, "gems": gems, "cpy": K.cumsum_cpy,
         "cpy_lb": K.cumsum_cpy_lookback}


def check(x, y):
    ref = torch.cumsum(x.double(), dim=-1)
    scale = x.double().abs().cumsum(-1)  # error bound grows with the running |sum|
    err = ((y.double() - ref).abs() / (scale + 1e-30)).max().item()
    return err < 2e-6, err
