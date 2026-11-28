import statistics, torch
import cpy_ggml_ops as K
Hk, Hv, S = 16, 48, 128
R = 48  # 48 x 3 MiB states in and out (> MALL)
q = torch.randn(1, Hk, S, device="cuda"); k = torch.randn(1, Hk, S, device="cuda"); v = torch.randn(1, Hv, S, device="cuda")
gate = -torch.rand(1, Hv, device="cuda"); beta = torch.rand(1, Hv, device="cuda"); out = torch.empty(1, Hv, S, device="cuda")
sins = [torch.randn(1, Hv, S, S, device="cuda") for _ in range(R)]; souts = [torch.empty(1, Hv, S, S, device="cuda") for _ in range(R)]
res = []
for BC in (4, 8, 16, 32, 64):
    for nw in (1, 2, 4, 8):
        f = lambda: [K.gdn_decode[(Hv, 1, S // BC)](q, k, v, gate, beta, a, out, b, Hv, Hk, 1, S, Hk * S, S, Hv * S, 1, Hv, 0.088,
                                                    S=S, BC=BC, num_warps=nw) for a, b in zip(sins, souts)]
        f(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        ts = []
        for _ in range(5):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / R)
        res.append((statistics.median(ts), BC, nw))
res.sort()
b = Hv * S * S * 4 * 2
print("GDN decode best", [(round(r[0], 2), r[1], r[2], round(b / r[0] / 1e3, 1)) for r in res[:5]], "(us, BC, warps, GB/s r+w)")
