import impls_scan as I
import cpy_cumsum_tile as T
for ch, sub in ((2048, 2048), (4096, 2048), (8192, 2048), (8192, 4096), (8192, 8192)):
    for nw in (4, 8):
        I.IMPLS[f"tile_c{ch}_s{sub}_w{nw}"] = (lambda ch, sub, nw: lambda x: T.cumsum_tile(x, chunk=ch, sub=sub,
                                                                                           num_warps=nw))(ch, sub, nw)
