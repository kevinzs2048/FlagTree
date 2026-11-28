"""Single-row RMS_NORM*w (5120 cols): CPY (JIT, same specialization as the AOT one) vs counterfactual C kernels.
1000 distinct x/y buffers per graph (as op_bench), HIP-graph timing, median of 7."""
import ctypes as C, glob, os, statistics, sys, torch
sys.path.insert(0, os.path.expanduser("~/commonir-amd/cpy-ggml"))
import cpy_ggml_ops as K
torch.empty(1, device="cuda")
rt = C.CDLL(glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0])
mod = C.c_void_p()
assert rt.hipModuleLoad(C.byref(mod), sys.argv[1].encode()) == 0
fns = {}
for n in ("rms_v0", "rms_v1_5120", "rms_v2_5120", "rms_v3_5120"):
    f = C.c_void_p(); assert rt.hipModuleGetFunction(C.byref(f), mod, n.encode()) == 0; fns[n] = f
rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
NC, R = 5120, 1000
xs = [torch.randn(NC, device="cuda") for _ in range(R)]
ys = [torch.empty(NC, device="cuda") for _ in range(R)]
wt = torch.randn(NC, device="cuda")
eps = 1e-6
ref = xs[0].double() / torch.sqrt((xs[0].double() ** 2).mean() + eps) * wt.double()


def hip(name, nt):
    def f():
        st = torch.cuda.current_stream().cuda_stream
        for x, y in zip(xs, ys):
            a = [C.c_void_p(x.data_ptr()), C.c_void_p(wt.data_ptr()), C.c_void_p(y.data_ptr()), C.c_int(NC), C.c_float(eps)]
            p = (C.c_void_p * 5)(*[C.cast(C.pointer(v), C.c_void_p) for v in a])
            assert rt.hipModuleLaunchKernel(fns[name], 1, 1, 1, nt, 1, 1, 0, st, p, None) == 0
    return f


def cpy():
    for x, y in zip(xs, ys):
        K.rms_norm_f32[(1, )](x, wt, y, NC, 1, NC, NC, NC, 1, eps, BLOCK=8192, HAS_W=True, num_warps=8)


def timeit(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(7):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / R)
    return statistics.median(ts)


for name, fn in (("C v0 ggml-like (1024 thr, runtime loop, shfl)", hip("rms_v0", 1024)),
                 ("C v1 static unrolled float4 + shfl", hip("rms_v1_5120", 256)),
                 ("C v2 static unrolled float4 + DPP", hip("rms_v2_5120", 256)),
                 ("C v3 v2 + weight loads before the reduction", hip("rms_v3_5120", 256)),
                 ("CPY rms_norm_f32 (BLOCK 8192, 8 warps)", cpy)):
    us = timeit(fn)
    err = (ys[0].double() - ref).abs().max().item()
    print(f"{name:48s} {us:6.2f} us/op   max err {err:.1e}")
