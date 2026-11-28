import statistics, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
from gguf import GGMLQuantizationType as QT
def timeit(fn, ncopy):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / ncopy)
    return statistics.median(ts)
for qt in (QT.Q8_0, QT.Q4_0):
    for N, Kd in ((6144, 5120), (17408, 5120), (5120, 17408), (248320, 5120)):
        raw = torch.from_numpy(T.rand_q(qt, N, Kd, 1)).cuda()
        ncopy = max(1, -(-256 * 2**20 // raw.numel()))
        ws = [raw.clone().view(torch.uint16) for _ in range(ncopy)]
        x = torch.randn(Kd, device="cuda"); xq, xd, xs = T._quant_x(x); y = torch.empty(N, device="cuda")
        res = []
        for bn in (1, 2, 4, 8):
            for nw in (1, 2, 4):
                if bn < nw:
                    continue
                if qt == QT.Q8_0:
                    f = lambda: [K.gemv_q8_0_i8[(triton.cdiv(N, bn), )](w, xq.view(torch.int32), xd, y, Kd // 32, N, raw.shape[1] // 2, BN=bn, num_warps=nw) for w in ws]
                else:
                    f = lambda: [K.gemv_q4_0_i8[(triton.cdiv(N, bn), )](w, xq.view(torch.int32), xd, xs, y, Kd // 32, N, raw.shape[1] // 2, BN=bn, num_warps=nw) for w in ws]
                res.append((timeit(f, ncopy), bn, nw))
        res.sort()
        print(f"{qt.name}_i8 N={N:6d} K={Kd:5d} best {res[0][0]:8.1f} us BN={res[0][1]} nw={res[0][2]} {raw.numel() / res[0][0] / 1e3:6.1f} GB/s | next {[(round(r[0],1),)+r[1:] for r in res[1:3]]}", flush=True)
