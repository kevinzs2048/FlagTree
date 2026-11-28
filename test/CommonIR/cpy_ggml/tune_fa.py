"""Cold-cache tuning of the CPY FA decode (qwen35 shape: H=24, Hkv=4, D=256, f16 KV)."""
import statistics, sys, torch, triton
import test_ggml_ops_jit as T
import cpy_ggml_ops as K
H, Hkv, D = 24, 4, 256
for n_kv in (512, 2048, 8192, 32768):
    kvb = 2 * n_kv * Hkv * D * 2
    R = max(1, -(-256 * 2**20 // kvb))
    kvs = [((torch.randn(n_kv, Hkv, D, device="cuda") * .5).half(), torch.randn(n_kv, Hkv, D, device="cuda").half()) for _ in range(R)]
    q = torch.randn(H, D, device="cuda")
    mask = torch.zeros(n_kv, device="cuda").half()
    res = []
    for Tt in (16,):
        for nw in (4, 8):
            for target in (20, 40, 80, 160, 320):
                split_tok, nsplit = T.fa_plan(n_kv, Hkv, Tt, target)
                out = torch.empty(H, D, device="cuda")
                po = torch.empty(Hkv * nsplit * 16 * D, device="cuda"); pml = torch.empty(Hkv * nsplit * 32, device="cuda")
                cnt = torch.zeros(Hkv, dtype=torch.int32, device="cuda")
                def f():
                    for kc, vc in kvs:
                        K.fa_decode_f16[(Hkv, nsplit)](q, kc, vc, mask, out, po, pml, cnt, n_kv, split_tok, nsplit, D, Hkv * D, D,
                                                       Hkv * D, D, 1.4426950408889634 / D**0.5, G=H // Hkv, GP=16, D=D, T=Tt,
                                                       HAS_MASK=True, GM=triton.next_power_of_2(H // Hkv), num_warps=nw)
                try:
                    f(); torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        f()
                    ts = []
                    for _ in range(5):
                        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                        s.record(); g.replay(); e.record(); e.synchronize()
                        ts.append(s.elapsed_time(e) * 1000 / R)
                    res.append((statistics.median(ts), Tt, nw, target, nsplit))
                except Exception as ex:
                    print("fail", Tt, nw, target, str(ex)[:100])
    res.sort()
    us = res[0][0]
    print(f"n_kv={n_kv:6d} best {us:8.2f} us T={res[0][1]} nw={res[0][2]} target={res[0][3]} nsplit={res[0][4]}  "
          f"{kvb / us / 1e3:6.1f} GB/s | next {[(round(r[0], 1),) + r[1:4] for r in res[1:4]]}", flush=True)
