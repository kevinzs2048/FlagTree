"""Single-op microbenchmark for moe_align_block_size on gfx1151.

For each shape and implementation:
  1. correctness: canonical output must equal the CPU reference exactly;
  2. eager timing: N back-to-back calls between two events (includes host
     launch overhead, which is what a caller pays without graphs);
  3. graph timing: the same N calls captured in one HIP graph and replayed
     (device time only).
Implementations are interleaved per round; ROUNDS rounds; median reported.
"""
import argparse
import json
import statistics
import sys

import torch

import impls

ap = argparse.ArgumentParser()
ap.add_argument("--impls", default="hip,triton")
ap.add_argument("--tokens", default="1,16,128,512,2048,8192")
ap.add_argument("--blocks", default="16,64")
ap.add_argument("--experts", type=int, default=256)
ap.add_argument("--topk", type=int, default=8)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--json", default=None)
a = ap.parse_args()

IMPL = {"hip_strong": impls.moe_align_hip_strong, "hip_strong2": impls.moe_align_hip_strong2,
        "hip_strong2_64": impls.moe_align_hip_strong2_64, "hip": impls.moe_align_hip, "triton": impls.moe_align_triton, "tle": impls.moe_align_tle}
try:
    import cpy_moe_align
    IMPL["cpy"] = cpy_moe_align.moe_align_cpy
    IMPL["cpy_1wg"] = cpy_moe_align.moe_align_cpy_1wg
    IMPL["cpy_mwg"] = cpy_moe_align.moe_align_cpy_mwg
except ImportError as ex:
    print("cpy impl not available:", ex, file=sys.stderr)
names = [s for s in a.impls.split(",") if s]


def ev_time(fn, n):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000 / n  # us per call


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


rows = []
floors = {}
for nm, f in (("hip_empty", impls.hip_empty), ("triton_empty", impls.triton_empty)):
    for _ in range(20):
        f()
    torch.cuda.synchronize()
    floors[nm] = statistics.median(ev_time(f, a.n) for _ in range(a.rounds))
    g = graph_of(f, a.n)
    floors[nm + "_graph"] = statistics.median((lambda: ev_time(g.replay, 1) / a.n)() for _ in range(a.rounds))
print("floors(us):", {k: round(v, 2) for k, v in floors.items()})

for B in [int(x) for x in a.blocks.split(",")]:
    for T in [int(x) for x in a.tokens.split(",")]:
        topk_ids, out = impls.make_inputs(T, a.experts, a.topk, B)
        ref = impls.reference(topk_ids, a.experts, B)
        calls, ok = {}, {}
        for nm in names:
            fn = IMPL[nm]
            o = {k: v.clone() for k, v in out.items()}
            call = (lambda fn=fn, o=o: fn(topk_ids, a.experts, B, o["sorted_ids"], o["expert_ids"], o["post_pad"],
                                          o["cumsum"]))
            call()
            torch.cuda.synchronize()
            got = impls.canonical(topk_ids, B, o["sorted_ids"], o["expert_ids"], o["post_pad"])
            ok[nm] = got[0] == ref[0] and torch.equal(got[1].cpu(), ref[1]) and torch.equal(got[2].cpu(), ref[2])
            calls[nm] = call
        graphs = {}
        for nm in names:
            try:
                graphs[nm] = graph_of(calls[nm], a.n)
            except Exception as ex:
                print(f"graph capture failed for {nm}: {type(ex).__name__}: {ex}", file=sys.stderr)
        eager = {nm: [] for nm in names}
        graph = {nm: [] for nm in names}
        for r in range(a.rounds):
            order = names if r % 2 == 0 else names[::-1]
            for nm in order:
                for _ in range(5):
                    calls[nm]()
                eager[nm].append(ev_time(calls[nm], a.n))
                if nm in graphs:
                    graph[nm].append(ev_time(graphs[nm].replay, 1) / a.n)
        for nm in names:
            row = dict(impl=nm, tokens=T, block=B, numel=topk_ids.numel(), correct=bool(ok[nm]),
                       eager_us=statistics.median(eager[nm]),
                       graph_us=statistics.median(graph[nm]) if graph[nm] else None,
                       eager_all=eager[nm], graph_all=graph[nm])
            rows.append(row)
            print(f"B={B:3d} T={T:5d} {nm:12s} ok={row['correct']!s:5s} eager={row['eager_us']:8.2f}us "
                  f"graph={row['graph_us'] if row['graph_us'] is None else round(row['graph_us'], 2)}us", flush=True)

if a.json:
    json.dump(dict(floors=floors, rows=rows, args=vars(a)), open(a.json, "w"), indent=1)
