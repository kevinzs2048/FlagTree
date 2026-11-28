"""Cold-cache (rotating weight copies, >= 256 MB touched per replay) HIP-graph timing of the CPY GEMVs
over a config grid, on the qwen35-27B decode shapes. Prints best config per (type, shape) + GB/s."""
import itertools, json, statistics, sys, torch
import test_ggml_ops_jit as T
from gguf import GGMLQuantizationType as QT
SHAPES = [(6144, 5120), (10240, 5120), (17408, 5120), (5120, 17408), (248320, 5120)]
CFGS = {QT.Q4_0: [(bn, bkb, nw) for bn in (1, 2, 4, 8) for bkb in (4, 8, 16, 32) for nw in (1, 2, 4)],
        QT.Q8_0: [(bn, bkb, nw) for bn in (1, 2, 4, 8) for bkb in (2, 4, 8, 16) for nw in (1, 2, 4)],
        QT.IQ4_XS: [(bn, bkb, nw) for bn in (1, 2, 4, 8) for bkb in (1, 2, 4) for nw in (1, 2, 4)]}
types = [getattr(QT, t) for t in sys.argv[1].split(",")]
res = []
for qt in types:
    for N, Kd in SHAPES:
        raw = torch.from_numpy(T.rand_q(qt, N, Kd, 1)).cuda()
        nbytes = raw.numel()
        ncopy = max(1, -(-256 * 2**20 // nbytes))
        ws = [raw.clone() for _ in range(ncopy)]
        x = torch.randn(Kd, device="cuda")
        best = None
        for bn, bkb, nw in CFGS[qt]:
            try:
                fn = lambda: [T.launch(qt, w, x, bn, bkb, nw) for w in ws]
                fn(); torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                ts = []
                for _ in range(5):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record(); g.replay(); e.record(); e.synchronize()
                    ts.append(s.elapsed_time(e) * 1000 / ncopy)
                us = statistics.median(ts)
            except Exception as ex:
                continue
            if best is None or us < best[0]:
                best = (us, bn, bkb, nw)
        gbs = nbytes / best[0] / 1e3
        res.append(dict(type=qt.name, N=N, K=Kd, us=best[0], BN=best[1], BKB=best[2], nw=best[3], gbs=gbs, ncopy=ncopy))
        print(f"{qt.name:7s} N={N:6d} K={Kd:5d} best {best[0]:8.1f} us  BN={best[1]} BKB={best[2]} nw={best[3]}  {gbs:6.1f} GB/s (weights)", flush=True)
        del ws
json.dump(res, open(sys.argv[2], "w"), indent=1)
