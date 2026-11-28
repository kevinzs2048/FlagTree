import triton
"""Cold-cache tuning of the int8 (ggml-algorithm) IQ4_XS GEMV; x quantization timed separately."""
import statistics, sys, torch
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
from gguf import GGMLQuantizationType as QT
SHAPES = [(6144, 5120), (10240, 5120), (17408, 5120), (5120, 17408), (248320, 5120)]
TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])


def timeit(fn, ncopy):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / ncopy)
    return statistics.median(ts)


for N, Kd in SHAPES:
    raw = torch.from_numpy(T.rand_q(QT.IQ4_XS, N, Kd, 1)).cuda()
    ncopy = max(1, -(-256 * 2**20 // raw.numel()))
    ws = [raw.clone().view(torch.int32) for _ in range(ncopy)]
    x = torch.randn(Kd, device="cuda")
    xq, xd, xs = T._quant_x(x)
    y = torch.empty(N, device="cuda")
    res = []
    for bn in (1, 2, 4, 8):
        for nw in (1, 2, 4):
            if bn < nw:
                continue
            f = lambda: [K.gemv_iq4_xs_i8[(triton.cdiv(N, bn), )](w, xq.view(torch.int32), xd, y, Kd // 256, N, raw.shape[1] // 4,
                                                                  BN=bn, num_warps=nw, **TT) for w in ws]
            res.append((timeit(f, ncopy), bn, nw))
    res.sort()
    qx = timeit(lambda: [K.quantize_x_q8[(triton.cdiv(Kd // 32, 32), )](x, xq, xd, xs, Kd, NB=32, num_warps=4)
                         for _ in range(50)], 50)
    us, bn, nw = res[0]
    print(f"IQ4_XS_i8 N={N:6d} K={Kd:5d} best {us:8.1f} us BN={bn} nw={nw} {raw.numel() / us / 1e3:6.1f} GB/s | "
          f"next {res[1][0]:.1f}/{res[1][1:]} | quantize_x {qx:.2f} us", flush=True)
