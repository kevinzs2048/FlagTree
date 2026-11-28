"""Ceiling ablation for the prefill GEMM: plain f16 GEMM (W already f16) in Triton vs hipBLAS (torch.matmul)."""
import statistics, torch, triton
import triton.language as tl


@triton.jit
def f16_gemm(w, x, y, N, M, K, BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0); pt = tl.program_id(1)
    rows = pn * BN + tl.arange(0, BN); toks = pt * BT + tl.arange(0, BT); kk = tl.arange(0, BK)
    acc = tl.zeros([BN, BT], tl.float32)
    for k0 in range(0, K, BK):
        wt = tl.load(w + rows.to(tl.int64)[:, None] * K + (k0 + kk)[None, :])
        xt = tl.load(x + toks.to(tl.int64)[None, :] * K + (k0 + kk)[:, None])
        acc = tl.dot(wt, xt, acc)
    tl.store(y + toks.to(tl.int64)[None, :] * N + rows[:, None], acc)


def timeit(f, r=1):
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / r)
    return statistics.median(ts)


N, K, M = 17408, 5120, 512
W = torch.randn(N, K, device="cuda").half(); X = torch.randn(M, K, device="cuda").half(); Y = torch.empty(M, N, device="cuda")
fl = 2 * N * K * M
us = timeit(lambda: torch.matmul(X, W.t()))
print(f"hipBLAS f16 (torch.matmul) {us:8.1f} us {fl / us / 1e6:6.2f} TFLOPS")
best = []
for BN, BT, BK, nw, ns in ((128, 64, 64, 8, 2), (128, 128, 64, 8, 2), (256, 128, 32, 8, 2), (128, 128, 32, 4, 2), (64, 64, 64, 4, 2),
                           (128, 64, 256, 8, 1), (256, 64, 64, 8, 2), (128, 256, 32, 8, 2)):
    try:
        us = timeit(lambda: f16_gemm[(N // BN, M // BT)](W, X, Y, N, M, K, BN=BN, BT=BT, BK=BK, num_warps=nw, num_stages=ns))
        best.append((us, BN, BT, BK, nw, ns))
    except Exception as ex:
        print("fail", BN, BT, BK, str(ex)[:80])
best.sort()
for b in best[:4]:
    print(f"Triton f16 GEMM BN={b[1]} BT={b[2]} BK={b[3]} nw={b[4]} ns={b[5]}: {b[0]:8.1f} us {fl / b[0] / 1e6:6.2f} TFLOPS")
