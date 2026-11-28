"""Prefill GEMM (IQ4_XS x int8 activations) tuning, qwen35 shapes, M tokens; weights rotated (cold)."""
import statistics, sys, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
from gguf import GGMLQuantizationType as QT
TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
M = int(sys.argv[1]) if len(sys.argv) > 1 else 512
KERN = sys.argv[2] if len(sys.argv) > 2 else 'gemm_iq4_xs_f16'
for N, Kd in ((17408, 5120), (5120, 17408), (10240, 5120)):
    raw = torch.from_numpy(T.rand_q(QT.IQ4_XS, N, Kd, 1)).cuda()
    R = max(1, -(-128 * 2**20 // raw.numel()))
    ws = [raw.clone().view(torch.int32) for _ in range(R)]
    X = torch.randn(M, Kd, device="cuda")
    xq, xd = T._quant_rows(X)
    Xh = X.half()
    Y = torch.empty(M, N, device="cuda")
    res = []
    for BN, BT, nw, ns in ((64, 64, 4, 2), (64, 64, 4, 1), (64, 128, 4, 1), (128, 64, 4, 1), (128, 64, 8, 1), (64, 128, 8, 1),
                           (128, 128, 8, 1), (32, 128, 4, 1), (32, 64, 4, 2), (64, 32, 4, 2)):
        if BT > max(M, 32):
            continue
        g = (triton.cdiv(N, BN), triton.cdiv(M, BT))
        f = lambda: [getattr(K, KERN)[g](w, Xh, Y, Kd // 256, N, M, raw.shape[1] // 4, Kd, N, BN=BN, BT=BT, num_warps=nw,
                                          num_stages=ns, **(TT if KERN.endswith('p') else dict(KV_LO=K.KV_LO, KV_HI=K.KV_HI))) for w in ws]
        try:
            f(); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                f()
            ts = []
            for _ in range(3):
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record(); gr.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / R)
            us = statistics.median(ts)
            res.append((us, BN, BT, nw, ns))
        except Exception as ex:
            print("fail", BN, BT, nw, ns, str(ex)[:120])
    res.sort()
    us = res[0][0]
    print(f"N={N} K={Kd} M={M}: best {us:8.1f} us BN={res[0][1]} BT={res[0][2]} nw={res[0][3]} ns={res[0][4]}  {2 * N * Kd * M / us / 1e6:6.2f} TOPS | "
          f"{[(round(r[0], 1),) + r[1:] for r in res[1:4]]}", flush=True)
