"""FA decode ablation: full kernel vs no merge (timing only), best config T=16 nw=8 target=40."""
import statistics, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
H, Hkv, D = 24, 4, 256
for n_kv in (512, 2048, 8192, 32768):
    kvb = 2 * n_kv * Hkv * D * 2
    R = max(1, -(-256 * 2**20 // kvb))
    kvs = [((torch.randn(n_kv, Hkv, D, device="cuda") * .5).half(), torch.randn(n_kv, Hkv, D, device="cuda").half()) for _ in range(R)]
    q = torch.randn(H, D, device="cuda"); mask = torch.zeros(n_kv, device="cuda").half()
    line = f"n_kv={n_kv:6d}"
    for target in (40, 160):
        split_tok, nsplit = T.fa_plan(n_kv, Hkv, 16, target)
        out = torch.empty(H, D, device="cuda")
        po = torch.empty(Hkv * nsplit * 16 * D, device="cuda"); pml = torch.empty(Hkv * nsplit * 32, device="cuda")
        cnt = torch.zeros(Hkv, dtype=torch.int32, device="cuda")
        for abl in (False, True):
            def f():
                for kc, vc in kvs:
                    K.fa_decode_f16[(Hkv, nsplit)](q, kc, vc, mask, out, po, pml, cnt, n_kv, split_tok, nsplit, D, Hkv * D, D, Hkv * D, D,
                                                   1.4426950408889634 / D**0.5, G=6, GP=16, D=D, T=16, HAS_MASK=True, GM=8,
                                                   ABL_NOMERGE=abl, num_warps=8)
            f(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                f()
            ts = []
            for _ in range(5):
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / R)
            line += f" | target {target} nsplit {nsplit:3d} {'no-merge' if abl else 'full    '} {statistics.median(ts):7.1f} us"
    print(line, flush=True)
