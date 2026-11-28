import ctypes as C, torch, triton
import impls, cpy_moe_align as K

def gtime(fn, n=50):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n): fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True); best = 1e9
    for _ in range(5):
        s.record(); g.replay(); e.record(); e.synchronize(); best = min(best, s.elapsed_time(e) * 1000 / n)
    return best

E, B = 256, 16
for T in (8192, 16384):
    topk, out = impls.make_inputs(T, E, 8, B)
    numel = topk.numel()
    nwg = max(2, min(40, triton.cdiv(numel, 512)))
    # CPY
    view = K.descriptor(topk, E, B, out["sorted_ids"], out["expert_ids"], out["post_pad"], nwg)
    c_h = lambda: K.cpy_moe_hist[(nwg, )](view, BLOCK_EXPERT=256, BLOCK_T=512, num_warps=8)
    c_s = lambda: K.cpy_moe_scatter[(nwg, )](view, NWG=64, BLOCK_EXPERT=256, BLOCK_T=512, MAX_PAD_PER_EXPERT=16, num_warps=8)
    # strong C v2
    h = impls.strong(); P = lambda t: C.c_void_p(t.data_ptr()); I = C.c_int32
    chunk = triton.cdiv(triton.cdiv(numel, nwg), 512) * 512
    hist = torch.empty(nwg * 256, dtype=torch.int32, device="cuda")
    s_h = lambda: h.launch("strong2_hist", nwg, 256, 0, [P(topk), P(out["sorted_ids"]), P(hist), I(numel), I(E), I(out["sorted_ids"].numel()), I(chunk)])
    s_s = lambda: h.launch("strong2_scatter", nwg, 256, 0, [P(topk), P(out["sorted_ids"]), P(out["expert_ids"]), P(out["post_pad"]), P(hist), I(numel), I(E), I(B), I(out["expert_ids"].numel()), I(chunk)])
    s_h(); torch.cuda.synchronize()
    print(f"T={T} nwg={nwg}: CPY hist {gtime(c_h):6.2f} scatter {gtime(c_s):6.2f} | C hist {gtime(s_h):6.2f} scatter {gtime(s_s):6.2f} us")
