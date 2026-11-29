"""Tune GEMM v4 vs ggml mmq (24.2 TOPS) and the f16 ceiling; same problem, weights rotated."""
import itertools, statistics, sys, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
from gguf import GGMLQuantizationType as QT
TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
M = int(sys.argv[1]) if len(sys.argv) > 1 else 512
for N, Kd in ((17408, 5120), (5120, 17408)):
    raw = torch.from_numpy(T.rand_q(QT.IQ4_XS, N, Kd, 1)).cuda()
    R = max(1, -(-128 * 2**20 // raw.numel()))
    ws = [raw.clone().view(torch.int32) for _ in range(R)]
    X = torch.randn(M, Kd, device="cuda"); Xp = torch.empty(M, Kd, device="cuda", dtype=torch.float16)
    K.x_to_f16_iq4order[(triton.cdiv(Kd, 1024), M)](X, Xp, Kd, Kd, BK=1024, num_warps=4)
    Y = torch.empty(M, N, device="cuda")
    res = []
    for (BN, BT), nw, ns, wpe, G in itertools.product(((64, 64), (128, 64), (64, 128), (128, 128), (32, 128), (256, 64)),
                                                     (4, 8), (1, 2), (0, 1, 2), (1, 8)):
        g = (triton.cdiv(N, BN) * triton.cdiv(M, BT), )
        f = lambda: [K.gemm_iq4_xs_v4[g](w, Xp, Y, Kd // 256, N, M, raw.shape[1] // 4, N, BN=BN, BT=BT, GROUP=G, num_warps=nw,
                                         num_stages=ns, waves_per_eu=wpe, **TT) for w in ws]
        try:
            f(); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                f()
            ts = []
            for _ in range(3):
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record(); gr.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / R)
            res.append((statistics.median(ts), BN, BT, nw, ns, wpe, G))
        except Exception:
            pass
    res.sort()
    for r in res[:4]:
        print(f"N={N} K={Kd} M={M}: {r[0]:8.1f} us {2 * N * Kd * M / r[0] / 1e6:6.2f} TOPS  BN={r[1]} BT={r[2]} nw={r[3]} ns={r[4]} wpe={r[5]} G={r[6]}", flush=True)
