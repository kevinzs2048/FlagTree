import itertools, statistics, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
from gguf import GGMLQuantizationType as QT
TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
N, Kd = 17408, 5120
raw = torch.from_numpy(T.rand_q(QT.IQ4_XS, N, Kd, 1)).cuda().view(torch.int32)
ref = torch.empty(N, Kd, device="cuda", dtype=torch.float16)
K.dequant_iq4_xs_f16[(triton.cdiv(N, 32), Kd // 256)](raw, ref, Kd // 256, N, raw.shape[1], BN=32, num_warps=4, **TT)
Wf = torch.empty_like(ref)
res = []
for BN, NB, nw in itertools.product((8, 16, 32, 64), (1, 2, 4, 20), (1, 2, 4, 8)):
    g = (triton.cdiv(N, BN), triton.cdiv(Kd // 256, NB))
    f = lambda: K.dequant_iq4_xs_f16_v2[g](raw, Wf, Kd // 256, N, raw.shape[1], BN=BN, NB=NB, num_warps=nw, **TT)
    try:
        f(); torch.cuda.synchronize()
        assert torch.equal(Wf, ref)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(3): f()
        ts = []
        for _ in range(5):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record(); gr.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / 3)
        res.append((statistics.median(ts), BN, NB, nw))
    except Exception as ex:
        print("fail", BN, NB, nw, str(ex)[:80])
res.sort()
b = raw.numel() * 4 + N * Kd * 2
print("dequant best", [(round(r[0]), r[1], r[2], r[3], round(b / r[0] / 1e3)) for r in res[:5]], "(us, BN, NB, warps, GB/s)")
