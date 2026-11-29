"""Real ceiling of a Triton f16 GEMM on gfx1151: grouped (L2-swizzled) grid, BK, stages, waves_per_eu,
kpack / matrix_instr_nonkdim swept. Same problem as the IQ4_XS prefill GEMM: Y[M,N] = X[M,K] W[N,K]^T."""
import itertools, statistics, sys, torch, triton
import triton.language as tl


@triton.jit
def gemm(w, x, y, N, M, K, BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    nt = tl.cdiv(M, BT)
    # grouped ordering: GROUP row-blocks of W share each X tile while they are hot in L2
    per = GROUP * nt
    gid = pid // per
    first = gid * GROUP
    gs = tl.minimum(nn - first, GROUP)
    pn = first + (pid % per) % gs
    pt = (pid % per) // gs
    rows = pn * BN + tl.arange(0, BN)
    toks = pt * BT + tl.arange(0, BT)
    kk = tl.arange(0, BK)
    wp = w + rows.to(tl.int64)[:, None] * K + kk[None, :]
    xp = x + toks.to(tl.int64)[None, :] * K + kk[:, None]
    acc = tl.zeros([BN, BT], tl.float32)
    for k0 in range(0, K, BK):
        acc = tl.dot(tl.load(wp), tl.load(xp), acc)
        wp += BK
        xp += BK
    tl.store(y + toks.to(tl.int64)[None, :] * N + rows[:, None], acc)


def timeit(f):
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000)
    return statistics.median(ts)


N, K, M = 17408, 5120, 512
W = torch.randn(N, K, device="cuda").half(); X = torch.randn(M, K, device="cuda").half(); Y = torch.empty(M, N, device="cuda")
fl = 2 * N * K * M
hb = timeit(lambda: torch.matmul(X, W.t()))
print(f"hipBLAS {hb:.0f} us {fl / hb / 1e6:.2f} TFLOPS", flush=True)
ref = (X.float() @ W.float().t())
res = []
for (BN, BT), BK, ns, nw, wpe, GROUP in itertools.product(((128, 128), (256, 128), (128, 256), (256, 64), (128, 64)),
                                                         (32, 64, 128), (1, 2, 3), (4, 8), (0, 1, 2), (1, 8)):
    if BN * BT // (nw * 32) > 256:
        continue
    try:
        f = lambda: gemm[(triton.cdiv(N, BN) * triton.cdiv(M, BT), )](W, X, Y, N, M, K, BN=BN, BT=BT, BK=BK, GROUP=GROUP,
                                                                       num_warps=nw, num_stages=ns, waves_per_eu=wpe)
        us = timeit(f)
        res.append((us, BN, BT, BK, ns, nw, wpe, GROUP))
    except Exception as ex:
        pass
res.sort()
for r in res[:6]:
    print(f"Triton f16 BN={r[1]} BT={r[2]} BK={r[3]} stages={r[4]} warps={r[5]} wpe={r[6]} group={r[7]}: {r[0]:.0f} us "
          f"{fl / r[0] / 1e6:.2f} TFLOPS ({100 * hb / r[0]:.0f}% of hipBLAS)", flush=True)
best = res[0]
gemm[(triton.cdiv(N, best[1]) * triton.cdiv(M, best[2]), )](W, X, Y, N, M, K, BN=best[1], BT=best[2], BK=best[3], GROUP=best[7],
                                                            num_warps=best[5], num_stages=best[4], waves_per_eu=best[6])
print("max err vs fp32", (Y - ref).abs().max().item(), "configs", len(res))
