"""Correctness sweep for the tile.* topk_softmax / cumsum variants (run once per CommonIR mode)."""
import itertools, sys, torch
import impls_ts as TS, cpy_topk_softmax_tile as TT
import impls_scan as SC, cpy_cumsum_tile as CT
fails, n = [], 0
for E, T, k, ren, (lpr, nw) in itertools.product((64, 128, 256), (1, 7, 33, 1000, 4097), (4, 8), (False, True),
                                                ((4, 1), (8, 1), (8, 2), (16, 4))):
    torch.manual_seed(E * 7 + T)
    g = torch.randn(T, E, device="cuda")
    o = TS.outputs(T, k)
    for _ in range(2):
        TT.topk_softmax_tile(o[0], o[1], o[2], g, ren, lpr=lpr, num_warps=nw, stage=1)
    n += 1
    if not TS.check(g, k, *o, renormalize=ren):
        fails.append(("ts", E, T, k, ren, lpr, nw))
for (rows, cols), (ch, sub, nw) in itertools.product(((1, 1), (1, 2047), (1, 2049), (3, 151936), (2, 100003), (1, 1 << 22)),
                                                     ((2048, 2048, 4), (4096, 2048, 4), (8192, 4096, 4))):
    x = torch.randn(rows, cols, device="cuda")
    for _ in range(3):  # repeated: self-cleaning status words
        y = CT.cumsum_tile(x, chunk=ch, sub=sub, num_warps=nw)
        ok, err = SC.check(x, y)
        n += 1
        if not ok:
            fails.append(("scan", rows, cols, ch, sub, nw, err))
print(f"cases {n} failures {len(fails)}", fails[:10])
