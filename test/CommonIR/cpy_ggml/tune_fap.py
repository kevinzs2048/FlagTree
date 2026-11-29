import itertools, statistics, torch, triton
import cpy_ggml_ops as K
def timeit(f):
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(3): f()
    ts = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / 3)
    return statistics.median(ts)
for nq, nkv, H, Hkv, D in ((512, 512, 24, 4, 256), (2048, 2048, 24, 4, 256), (512, 4096, 24, 4, 256), (2048, 2048, 32, 8, 128)):
    G = H // Hkv
    q = torch.randn(nq, H, D, device="cuda"); kc = (torch.randn(nkv, Hkv, D, device="cuda") * .5).half(); vc = torch.randn(nkv, Hkv, D, device="cuda").half()
    past = nkv - nq
    mask = torch.where(torch.arange(nkv, device="cuda")[None, :] <= past + torch.arange(nq, device="cuda")[:, None], 0.0, float("-inf")).half()
    out = torch.empty(nq, H, D, device="cuda")
    fl = 4.0 * D * H * (nq * past + nq * (nq + 1) / 2)
    res = []
    for BM, BN, nw, ns in itertools.product((32, 64, 128), (16, 32, 64), (4, 8), (1, 2)):
        f = lambda: K.fa_prefill_f16[(H, triton.cdiv(nq, BM))](q, kc, vc, mask, out, nq, nkv, H, G, H * D, D, Hkv * D, D, Hkv * D, D, nkv,
                                                              1.4426950408889634 / D**0.5, D=D, BM=BM, BN=BN, HAS_MASK=True,
                                                              num_warps=nw, num_stages=ns)
        try:
            res.append((timeit(f), BM, BN, nw, ns))
        except Exception:
            pass
    res.sort()
    print(f"n_q={nq} n_kv={nkv} H={H} Hkv={Hkv} D={D}: " + " | ".join(f"{r[0]:.0f} us {fl / r[0] / 1e6:.1f} TF BM={r[1]} BN={r[2]} nw={r[3]} ns={r[4]}" for r in res[:3]), flush=True)
