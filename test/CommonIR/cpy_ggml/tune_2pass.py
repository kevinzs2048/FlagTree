"""Two-pass prefill GEMM: dequant IQ4_XS -> f16 (once) + f16 GEMM. Correctness vs v4 and timing (weights rotated)."""
import itertools, statistics, sys, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
from gguf import GGMLQuantizationType as QT
TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
def timeit(f, r):
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    ts = []
    for _ in range(3):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / r)
    return statistics.median(ts)
for M in (512, 2048):
    for N, Kd in ((17408, 5120), (5120, 17408)):
        raw = torch.from_numpy(T.rand_q(QT.IQ4_XS, N, Kd, 1)).cuda()
        R = max(1, -(-128 * 2**20 // raw.numel()))
        ws = [raw.clone().view(torch.int32) for _ in range(R)]
        X = torch.randn(M, Kd, device="cuda"); Xp = torch.empty(M, Kd, device="cuda", dtype=torch.float16)
        K.x_to_f16_iq4order[(triton.cdiv(Kd, 1024), M)](X, Xp, Kd, Kd, BK=1024, num_warps=4)
        Wf = torch.empty(N, Kd, device="cuda", dtype=torch.float16)
        Y = torch.empty(M, N, device="cuda"); Y4 = torch.empty(M, N, device="cuda")
        deq = lambda w: K.dequant_iq4_xs_f16[(triton.cdiv(N, 32), Kd // 256)](w, Wf, Kd // 256, N, raw.shape[1] // 4, BN=32, num_warps=4, **TT)
        cfg = dict(BN=128, BT=64, BK=64, GROUP=1, num_warps=8, num_stages=2, waves_per_eu=1)
        mm = lambda: K.gemm_f16_tn[(triton.cdiv(N, 128) * triton.cdiv(M, 64), )](Wf, Xp, Y, N, M, Kd, N, **cfg)
        deq(ws[0]); mm()
        K.gemm_iq4_xs_v4[(triton.cdiv(N, 64) * triton.cdiv(M, 64), )](ws[0], Xp, Y4, Kd // 256, N, M, raw.shape[1] // 4, N, BN=64, BT=64,
                                                                    GROUP=8, num_warps=8, num_stages=2, waves_per_eu=2, **TT)
        torch.cuda.synchronize()
        rel = ((Y - Y4).abs().max() / Y4.abs().max()).item()
        t_deq = timeit(lambda: [deq(w) for w in ws], R)
        t_mm = timeit(lambda: [mm() for _ in range(3)], 3)
        t_v4 = timeit(lambda: [K.gemm_iq4_xs_v4[(triton.cdiv(N, 64) * triton.cdiv(M, 64), )](w, Xp, Y4, Kd // 256, N, M, raw.shape[1] // 4, N,
                                BN=64, BT=64, GROUP=8, num_warps=8, num_stages=2, waves_per_eu=2, **TT) for w in ws], R)
        fl = 2 * N * Kd * M
        print(f"M={M} N={N} K={Kd}: dequant {t_deq:7.1f} us ({raw.numel() + N * Kd * 2:.3e} B, {(raw.numel() + N * Kd * 2) / t_deq / 1e3:.0f} GB/s)"
              f" + f16 GEMM {t_mm:7.1f} us = {t_deq + t_mm:7.1f} us ({fl / (t_deq + t_mm) / 1e6:5.2f} TOPS) | fused v4 {t_v4:7.1f} us "
              f"({fl / t_v4 / 1e6:5.2f} TOPS) | rel diff {rel:.1e}", flush=True)
