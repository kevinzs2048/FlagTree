import argparse, json, statistics, sys, torch
import impls_scan as I
import impls_scan_tile
ap = argparse.ArgumentParser()
ap.add_argument("--impls", default="torch,strong,gems,cpy")
ap.add_argument("--shapes", default="1x151936,4x151936,16x151936,64x151936,1x16777216")
ap.add_argument("--n", type=int, default=50)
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
for sh in a.shapes.split(","):
    R, N = map(int, sh.split("x"))
    torch.manual_seed(R + N)
    x = torch.rand(R, N, device="cuda")  # probabilities-like, positive
    n = a.n if R * N < 4_000_000 else 10
    calls, ok, err = {}, {}, {}
    for nm in names:
        y = I.IMPLS[nm](x); torch.cuda.synchronize()
        ok[nm], err[nm] = I.check(x, y)
        calls[nm] = (lambda nm=nm: I.IMPLS[nm](x))
    graphs = {nm: graph_of(calls[nm], n) for nm in names}
    gt = {nm: [] for nm in names}
    for r in range(a.rounds):
        for nm in (names if r % 2 == 0 else names[::-1]):
            gt[nm].append(ev(graphs[nm].replay, 1) / n)
    for nm in names:
        g = statistics.median(gt[nm])
        rows.append(dict(impl=nm, shape=sh, correct=ok[nm], rel_err=err[nm], graph_us=g, graph_all=gt[nm]))
        print(f"{sh:12s} {nm:7s} ok={ok[nm]!s:5s} err={err[nm]:.1e} graph={g:9.2f}us ({2*R*N*4/(g*1e-6)/1e9:6.1f} GB/s r+w)", flush=True)
if a.json:
    json.dump(dict(rows=rows, args=vars(a)), open(a.json, "w"), indent=1)
