"""CPY cumsum, tile.* variant of the single-pass decoupled look-back scan.
The chunk goes global -> LDS with tle.gpu.copy (tile.alloc / tile.copy on the CommonIR path).
The aggregate is reduced from LDS, the look-back spins with the chunk parked in LDS (not in
registers), and the scan re-reads it from LDS in SUB-element pieces (running carry), so a
workgroup can own a much larger chunk than registers allow -> fewer chunks, a shorter
look-back chain. Same status-word protocol / self-cleaning as cpy_cumsum.cpy_scan_lookback."""
import ctypes as C
import json as _json, os as _os

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from cpy_cumsum import LookbackCfg


@triton.jit
def cpy_scan_lookback_tile(cfg, x, y, CHUNK: tl.constexpr, SUB: tl.constexpr, ZERO_BLOCK: tl.constexpr):
    status = cfg.status
    counters = cfg.counters
    nc = cfg.n_chunks
    total = cfg.total
    t = tl.atomic_add(counters, 1, sem="relaxed")
    row = t // nc
    c = t - row * nc
    n = cfg.n_cols
    base = row.to(tl.int64) * cfg.stride
    NSUB: tl.constexpr = CHUNK // SUB
    buf = tle.gpu.alloc([NSUB, SUB], dtype=tl.float32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    o2 = c.to(tl.int64) * CHUNK + tl.arange(0, NSUB)[:, None] * SUB + tl.arange(0, SUB)[None, :]
    tle.gpu.copy(x + base + o2, buf, [NSUB, SUB], mask=o2 < n, other=0.0)
    agg = tl.sum(tl.sum(buf.load(writable=False), axis=1), axis=0)
    ONE: tl.constexpr = 1 << 32
    TWO: tl.constexpr = 2 << 32
    if c == 0:
        tl.atomic_xchg(status + t, agg.to(tl.uint32, bitcast=True).to(tl.uint64) + TWO, sem="release")
        excl = agg * 0.0
    else:
        tl.atomic_xchg(status + t, agg.to(tl.uint32, bitcast=True).to(tl.uint64) + ONE, sem="release")
        excl = agg * 0.0
        j = t - 1
        done = False
        while not done:
            sw = tl.atomic_add(status + j, tl.full((), 0, tl.uint64), sem="acquire")
            flag = (sw >> 32).to(tl.int32)
            val = (sw & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
            if flag != 0:
                excl += val
                if flag == 2:
                    done = True
                else:
                    j -= 1
        tl.atomic_xchg(status + t, (excl + agg).to(tl.uint32, bitcast=True).to(tl.uint64) + TWO, sem="release")
    carry = excl
    so = tl.arange(0, SUB)
    for i in tl.static_range(NSUB):
        v = buf.slot(i).load(writable=False)
        o = c.to(tl.int64) * CHUNK + i * SUB + so
        cs = tl.cumsum(v, axis=0)
        tl.store(y + base + o, cs + carry, mask=o < n)
        carry += tl.sum(v, axis=0)
    d = tl.atomic_add(counters + 1, 1, sem="acq_rel")
    if d == total - 1:
        zo = tl.arange(0, ZERO_BLOCK)
        for zb in range(0, total, ZERO_BLOCK):
            tl.store(status + zb + zo, tl.zeros([ZERO_BLOCK], tl.uint64), mask=zb + zo < total)
        tl.store(counters + tl.arange(0, 2), tl.zeros([2], tl.int32))


CFG = {"chunk": 4096, "sub": 2048, "num_warps": 4}
CFG.update(_json.loads(_os.environ.get("CPY_SCAN_TILE_CFG", "{}")))
_lb = {}


def cumsum_tile(x, **over):
    cf = {**CFG, **over}
    assert x.ndim == 2 and x.dtype == torch.float32 and x.stride(1) == 1
    rows, n = x.shape
    ch = cf["chunk"]
    sub = min(cf["sub"], ch)
    nc = triton.cdiv(n, ch)
    key = (rows, n, x.stride(0), ch)
    st = _lb.get(key)
    if st is None:
        status = torch.zeros(rows * nc, dtype=torch.uint64, device=x.device)
        counters = torch.zeros(2, dtype=torch.int32, device=x.device)
        cfg = LookbackCfg(C.cast(C.c_void_p(status.data_ptr()), C.POINTER(C.c_uint64)),
                          C.cast(C.c_void_p(counters.data_ptr()), C.POINTER(C.c_int32)), n, x.stride(0), nc, rows * nc)
        st = _lb[key] = (cfg.to_device("cuda"), status, counters)
    y = torch.empty_like(x)
    cpy_scan_lookback_tile[(rows * nc, )](st[0], x, y, CHUNK=ch, SUB=sub, ZERO_BLOCK=1024, num_warps=cf["num_warps"])
    return y
