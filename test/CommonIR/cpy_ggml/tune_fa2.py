"""FA decode v2 (split kernel + combine kernel): correctness on the fly + cold-cache tuning, and v1 rerun."""
import statistics, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
H, Hkv, D, G, GM = 24, 4, 256, 6, 8
def run_v2(q, kc, vc, mask, n_kv, target, nw, out, po, pml, split_tok, nsplit, cch):
    K.fa_decode_f16_split[(Hkv, nsplit)](q, kc, vc, mask, out, po, pml, n_kv, split_tok, nsplit, D, Hkv * D, D, Hkv * D, D,
                                         1.4426950408889634 / D**0.5, G=G, GP=16, D=D, T=16, HAS_MASK=True, GM=GM, num_warps=nw)
    if nsplit > 1:
        K.fa_combine[(Hkv * G, )](po, pml, out, nsplit, G=G, GM=GM, D=D, CH=cch, num_warps=4)
for n_kv in (512, 2048, 8192, 32768):
    kvb = 2 * n_kv * Hkv * D * 2
    R = max(1, -(-256 * 2**20 // kvb))
    kvs = [((torch.randn(n_kv, Hkv, D, device="cuda") * .5).half(), torch.randn(n_kv, Hkv, D, device="cuda").half()) for _ in range(R)]
    q = torch.randn(H, D, device="cuda"); mask = torch.zeros(n_kv, device="cuda").half()
    kd, vd = kvs[0][0].double(), kvs[0][1].double()
    ref = torch.stack([torch.softmax(kd[:, hh // G] @ q[hh].double() / D**0.5, 0) @ vd[:, hh // G] for hh in range(H)])
    res = []
    for target in (40, 80, 160, 320, 640):
        for nw in (4, 8):
            for cch in (8, 16):
                split_tok, nsplit = T.fa_plan(n_kv, Hkv, 16, target)
                out = torch.empty(H, D, device="cuda")
                po = torch.empty(Hkv * nsplit * GM * D, device="cuda"); pml = torch.empty(Hkv * nsplit * 2 * GM, device="cuda")
                run_v2(q, kvs[0][0], kvs[0][1], mask, n_kv, target, nw, out, po, pml, split_tok, nsplit, cch)
                err = (out.double() - ref).abs().max().item()
                assert err < 2e-3, (n_kv, target, err)
                f = lambda: [run_v2(q, kc, vc, mask, n_kv, target, nw, out, po, pml, split_tok, nsplit, cch) for kc, vc in kvs]
                f(); torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    f()
                ts = []
                for _ in range(5):
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e) * 1000 / R)
                res.append((statistics.median(ts), target, nw, cch, nsplit))
    res.sort()
    print(f"n_kv={n_kv:6d} v2 best {res[0][0]:7.1f} us target={res[0][1]} nw={res[0][2]} CH={res[0][3]} nsplit={res[0][4]} "
          f"{kvb / res[0][0] / 1e3:6.1f} GB/s | next {[(round(r[0], 1),) + r[1:] for r in res[1:4]]}", flush=True)
