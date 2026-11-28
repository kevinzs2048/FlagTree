import json, os, sys, torch, triton
import cpy_topk as K

def gtime(fn, n=20):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n): fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    best = 1e9
    for _ in range(3):
        s.record(); g.replay(); e.record(); e.synchronize(); best = min(best, s.elapsed_time(e) * 1000 / n)
    return best

for dt in (torch.float32, torch.bfloat16):
    for B in (1, 16):
        x = torch.randn(B, 151936, device="cuda").to(dt)
        k = 50
        K.topk_cpy(x, k)
        view, ov, oi, nch = list(K._cache.values())[-1][:4]
        chunk = K.CFG["chunk32"] if x.element_size() == 4 else K.CFG["chunk16"]
        s1 = lambda: K.cpy_topk_stage1[(nch, B)](view, K=k, CHUNK=chunk, RADIX_BITS=K.CFG["radix_bits"], HIST=K.CFG["hist"], PLACE=K.CFG.get("place", 0), num_warps=K.CFG["nw1"])
        s2 = lambda: K.cpy_topk_stage2[(B, )](view, K=k, P=triton.next_power_of_2(nch * k), K_PAD=64, RADIX_BITS=8, HIST=0, PLACE=K.CFG.get("place2", 0), num_warps=K.CFG["nw2"])
        t1, t2 = gtime(s1), gtime(s2)
        k1 = K.cpy_topk_stage1.device_caches if False else None
        print(f"{str(dt):15s} B={B:3d} chunks={nch} stage1={t1:8.2f}us stage2={t2:8.2f}us", flush=True)
