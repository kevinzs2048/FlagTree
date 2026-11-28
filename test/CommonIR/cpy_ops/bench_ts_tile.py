"""Single-op microbenchmark: MoE router topk_softmax (HIP graph device time)."""
import argparse, json, statistics, sys, torch
import impls_ts as I
import impls_ts_tile
ap = argparse.ArgumentParser()
ap.add_argument("--impls", default="vllm_hip,gems,cpy")
ap.add_argument("--tokens", default="1,16,128,512,2048,8192,32768")
ap.add_argument("--experts", default="128,256")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--json", default=None)
a = ap.parse_args()
names = a.impls.split(",")


def ev(fn, n):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n): fn()
    e.record(); e.synchronize()
    return s.elapsed_time(e) * 1000 / n


def graph_of(fn, n):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n): fn()
    return g


rows = []
for E in map(int, a.experts.split(",")):
    for T in map(int, a.tokens.split(",")):
        torch.manual_seed(T + E)
        g = torch.randn(T, E, device="cuda")
        calls, ok = {}, {}
        for nm in names:
            o = I.outputs(T, a.k)
            c = (lambda nm=nm, o=o: I.IMPLS[nm](o[0], o[1], o[2], g))
            c(); torch.cuda.synchronize()
            ok[nm] = I.check(g, a.k, *o)
            calls[nm] = c
        graphs = {nm: graph_of(calls[nm], a.n) for nm in names}
        gt = {nm: [] for nm in names}
        for r in range(a.rounds):
            for nm in (names if r % 2 == 0 else names[::-1]):
                gt[nm].append(ev(graphs[nm].replay, 1) / a.n)
        for nm in names:
            row = dict(impl=nm, E=E, tokens=T, k=a.k, correct=ok[nm], graph_us=statistics.median(gt[nm]), graph_all=gt[nm])
            rows.append(row)
            print(f"E={E:3d} T={T:6d} {nm:9s} ok={ok[nm]!s:5s} graph={row['graph_us']:.2f}us", flush=True)
if a.json:
    json.dump(dict(rows=rows, args=vars(a)), open(a.json, "w"), indent=1)
