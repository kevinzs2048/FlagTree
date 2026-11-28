import impls_ts as I
import cpy_topk_softmax_tile as T
for lpr in (4, 8, 16):
    for nw in (1, 2, 4):
        for st in (0, 1):
            I.IMPLS[f"tile_l{lpr}_w{nw}_s{st}"] = (lambda lpr, nw, st: lambda w, i, s, g, renormalize=False:
                                                   T.topk_softmax_tile(w, i, s, g, renormalize, lpr=lpr, num_warps=nw,
                                                                       stage=st))(lpr, nw, st)
