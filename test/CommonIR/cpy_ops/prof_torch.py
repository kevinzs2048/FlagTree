"""Cross-check graph timings with torch.profiler kernel durations (device time per call,
sum of kernel durations; excludes launch gaps)."""
import os, sys, statistics, torch
from torch.profiler import profile, ProfilerActivity
sys.path.insert(0, os.path.expanduser("~/commonir-amd/cpy-moe/src"))
sys.path.insert(0, os.path.expanduser("~/commonir-amd/cpy-topk/src"))
import impls, cpy_moe_align, hip_topk, cpy_topk

MODE = os.environ.get("PMODE", "eager")

def kernel_us(call, n=20):
    for _ in range(5): call()
    torch.cuda.synchronize()
    if MODE == "graph":
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n): call()
        g.replay(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize(); wall = s.elapsed_time(e) * 1000 / n
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        if MODE == "graph":
            g.replay()
        else:
            for _ in range(n): call()
        torch.cuda.synchronize()
    tot = 0.0; names = {}
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time > 0:
            tot += e.device_time; names[e.name[:40]] = names.get(e.name[:40], 0) + 1
    if MODE == "graph":
        names["__wall"] = wall
    return tot / n, names

cases = []
for B, T in ((16, 1), (16, 2048), (16, 16384)):
    topk, o = impls.make_inputs(T, 256, 8, B)
    for nm, F in (("vllm_hip", impls.moe_align_hip), ("strong2_64", impls.moe_align_hip_strong2_64), ("cpy", cpy_moe_align.moe_align_cpy)):
        cases.append((f"moe B={B} T={T} {nm}", lambda F=F, topk=topk, o=o, B=B: F(topk, 256, B, o["sorted_ids"], o["expert_ids"], o["post_pad"], o["cumsum"])))
for dt, B in ((torch.float32, 1), (torch.float32, 16), (torch.bfloat16, 8), (torch.float32, 64)):
    x = torch.randn(B, 151936, device="cuda").to(dt)
    for nm, F in (("torch", lambda x: torch.topk(x, 50)), ("strong", lambda x: hip_topk.topk_hip_strong(x, 50)), ("strong_w", lambda x: hip_topk.topk_hip_strong_wide(x, 50)), ("cpy", lambda x: cpy_topk.topk_cpy(x, 50))):
        cases.append((f"topk {str(dt)[6:]} B={B} {nm}", lambda F=F, x=x: F(x)))
for name, call in cases:
    us, names = kernel_us(call)
    wall = names.pop("__wall", None)
    print(f"{name:34s} kernel-sum {us:8.2f} us/call  kernels/call={sum(names.values())/20:.1f}" + (f"  graph-wall {wall:8.2f}" if wall else ""))
