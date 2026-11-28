"""Single-op microbenchmark: paged decode attention on gfx1151.
Timing: N calls captured in one HIP graph, replayed; rounds interleaved across impls; median.
GB/s = KV bytes actually needed (sum of seq_lens * Hkv * D * 2 tensors * elt) / time.
'ceiling' row: torch.sum over a tensor of the same byte count (pure streaming read)."""
import argparse, json, statistics, sys
import torch
import attn_common as A
import impls_attn as I
import impls_tile

ap = argparse.ArgumentParser()
ap.add_argument("--impls", default="strong,triton_vllm")
ap.add_argument("--batch", default="1,4,16,64")
ap.add_argument("--ctx", default="512,2048,8192,32768")
ap.add_argument("--gqa", default="4")  # G; Hq = 32
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--vary", type=int, default=0)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--ceiling", type=int, default=1)
ap.add_argument("--json", default=None)
ap.add_argument("--cold_mb", type=int, default=512, help="rotate distinct cases until total KV >= this (defeats 32MB MALL); 0 = hot")
a = ap.parse_args()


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


names = a.impls.split(",") + (["ceiling"] if a.ceiling else [])
rows = []
for dt in a.dtype.split(","):
    dtype = getattr(torch, dt)
    for G in map(int, a.gqa.split(",")):
        for ctx in map(int, a.ctx.split(",")):
            for B in map(int, a.batch.split(",")):
                c = A.make_case(B, ctx, Hq=32, Hkv=32 // G, dtype=dtype, vary=bool(a.vary))
                nbytes = int(c.seq_lens.sum()) * c.Hkv * c.D * 2 * c.k_cache.element_size()
                R = max(1, min(32, -(-a.cold_mb * 2**20 // nbytes))) if a.cold_mb else 1
                cases = [c] + [A.make_case(B, ctx, Hq=32, Hkv=32 // G, dtype=dtype, vary=bool(a.vary), seed=1 + i)
                               for i in range(R - 1)]
                for cc in cases:  # same lengths in every rotated case
                    cc.seq_lens.copy_(c.seq_lens); cc.max_seq_len = c.max_seq_len
                ref = A.reference(c) if B * ctx <= 64 * 8192 else None
                calls, ok, outs = {}, {}, {}
                for nm in names:
                    if nm == "ceiling":
                        bufs = [torch.ones(nbytes // 2, device="cuda", dtype=torch.bfloat16) for _ in range(R)]
                        ctr = [0]
                        def cl(bufs=bufs, ctr=ctr):
                            ctr[0] += 1
                            return bufs[ctr[0] % R].sum()
                        calls[nm] = cl
                        ok[nm] = None
                        continue
                    if nm == "torch_sdpa" and a.vary:
                        continue
                    out = torch.full_like(c.q, float("nan"))
                    f = I.IMPLS[nm]
                    try:
                        f(c, out)
                    except Exception as ex:  # e.g. vllm_v1 above 8K context
                        print(f"skip {nm}: {str(ex)[:80]}", file=sys.stderr)
                        continue
                    torch.cuda.synchronize()
                    ok[nm] = A.check(out, ref, dtype)[0] if ref is not None else None
                    for cc in cases[1:]:
                        f(cc, out)
                    ctr = [0]
                    def cl(f=f, out=out, ctr=ctr):
                        ctr[0] += 1
                        return f(cases[ctr[0] % R], out)
                    calls[nm] = cl
                    f(c, out)
                    torch.cuda.synchronize()
                    outs[nm] = out
                if ref is None and "strong" in outs:  # big shapes: compare against strong C (validated on smaller ones)
                    for nm in outs:
                        ok[nm] = bool((outs[nm].float() - outs["strong"].float()).abs().max() < 2e-2)
                graphs = {nm: graph_of(calls[nm], a.n) for nm in calls}
                gt = {nm: [] for nm in calls}
                for r in range(a.rounds):
                    for nm in (list(calls) if r % 2 == 0 else list(calls)[::-1]):
                        graphs[nm].replay()
                        gt[nm].append(ev(graphs[nm].replay, 1) / a.n)
                for nm in calls:
                    g = statistics.median(gt[nm])
                    row = dict(impl=nm, dtype=dt, G=G, ctx=ctx, B=B, vary=a.vary, correct=ok[nm], us=g,
                               gbs=nbytes / (g * 1e-6) / 1e9, all=gt[nm])
                    rows.append(row)
                    print(f"R{R:2d} {dt:8s} G{G} ctx={ctx:6d} B={B:3d} {nm:12s} ok={ok[nm]!s:5s} {g:9.1f}us {row['gbs']:6.1f} GB/s",
                          flush=True)
                del graphs, calls, outs, c, cases
                torch.cuda.empty_cache()
if a.json:
    json.dump(dict(rows=rows, args=vars(a)), open(a.json, "w"), indent=1)
