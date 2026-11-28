"""Single-op microbenchmark: top-k over the vocabulary (decode sampling) on gfx1151.

impls: torch (PyTorch HIP C++ radix select), gems (FlagGems Triton), cpy (ours).
Correctness: values must equal torch.topk's values exactly (sorted, descending);
indices must be distinct and x[idx] == values (ties make indices non-unique).
Timing: N calls captured in one HIP graph, replayed; rounds interleaved; median.
"""
import argparse
import importlib
import json
import statistics
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--impls", default="torch,gems")
ap.add_argument("--batch", default="1,4,16,64")
ap.add_argument("--vocab", default="151936")
ap.add_argument("--k", default="50")
ap.add_argument("--dtype", default="float32,bfloat16")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--json", default=None)
ap.add_argument("--rotate", type=int, default=1, help="cycle through R distinct inputs (cold L2/MALL)")
a = ap.parse_args()


def gems_topk(x, k):
    importlib.import_module("flag_gems.ops.topk")
    return sys.modules["flag_gems.ops.topk"].topk(x, k, dim=-1, largest=True, sorted=True)


IMPL = {"torch": lambda x, k: torch.topk(x, k, dim=-1, largest=True, sorted=True), "gems": gems_topk}
try:
    import hip_topk
    IMPL["hip_strong"] = hip_topk.topk_hip_strong
    IMPL["hip_strong_w"] = hip_topk.topk_hip_strong_wide
except Exception as ex:
    print("hip_strong not available:", ex, file=sys.stderr)
try:
    import cpy_topk
    IMPL["cpy"] = cpy_topk.topk_cpy
except ImportError as ex:
    print("cpy not available:", ex, file=sys.stderr)


def ev(fn, n):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000 / n


def graph_of(fn, n):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    return g


names = a.impls.split(",")
rows = []
for dt in a.dtype.split(","):
    dtype = getattr(torch, dt)
    for V in map(int, a.vocab.split(",")):
        for k in map(int, a.k.split(",")):
            for Bt in map(int, a.batch.split(",")):
                torch.manual_seed(Bt * 31 + V)
                x = torch.randn(Bt, V, device="cuda", dtype=torch.float32).to(dtype)
                ref_v, _ = torch.topk(x.float(), k, dim=-1)
                calls, ok = {}, {}
                xs = [x] + [torch.randn(Bt, V, device="cuda", dtype=torch.float32).to(dtype) for _ in range(a.rotate - 1)]
                for nm in names:
                    f = IMPL[nm]
                    v, i = f(x, k)
                    ctr = [0]

                    def call(f=f, ctr=ctr):
                        ctr[0] += 1
                        return f(xs[ctr[0] % len(xs)], k)

                    torch.cuda.synchronize()
                    i = i.long()
                    same = lambda a, b: bool(torch.equal(torch.isnan(a), torch.isnan(b)) and
                                             torch.equal(torch.nan_to_num(a, 0.0), torch.nan_to_num(b, 0.0)))
                    good = same(v.float(), ref_v)
                    good &= same(x.gather(1, i).float(), v.float())
                    good &= all(len(set(r)) == k for r in i.cpu().tolist())
                    ok[nm], calls[nm] = bool(good), call
                graphs = {}
                for nm in names:
                    try:
                        graphs[nm] = graph_of(calls[nm], a.n)
                    except Exception as ex:
                        print(f"graph capture failed for {nm}: {ex}", file=sys.stderr)
                gt = {nm: [] for nm in names}
                et = {nm: [] for nm in names}
                for r in range(a.rounds):
                    for nm in (names if r % 2 == 0 else names[::-1]):
                        for _ in range(3):
                            calls[nm]()
                        et[nm].append(ev(calls[nm], a.n))
                        if nm in graphs:
                            gt[nm].append(ev(graphs[nm].replay, 1) / a.n)
                for nm in names:
                    row = dict(impl=nm, dtype=dt, vocab=V, k=k, batch=Bt, correct=ok[nm],
                               graph_us=statistics.median(gt[nm]) if gt[nm] else None,
                               eager_us=statistics.median(et[nm]), graph_all=gt[nm])
                    rows.append(row)
                    g = row["graph_us"]
                    gb = Bt * V * x.element_size() / (g * 1e-6) / 1e9 if g else 0
                    print(f"{dt:8s} V={V} k={k} B={Bt:3d} {nm:6s} ok={ok[nm]!s:5s} graph={g if g is None else round(g, 2)}us "
                          f"({gb:6.1f} GB/s read) eager={row['eager_us']:.2f}us", flush=True)
if a.json:
    json.dump(dict(rows=rows, args=vars(a)), open(a.json, "w"), indent=1)
