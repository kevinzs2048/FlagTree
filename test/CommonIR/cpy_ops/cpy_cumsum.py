"""CPY inclusive cumsum over the last dim (fp32), two kernels:
  1. per chunk sum -> partial[row, c]
  2. each workgroup adds the partials of the chunks before it (a short masked
     reduction, no extra launch) and scans its chunk.
Static per-shape state (partials buffer, sizes) in a C-layout struct; x / y are
plain arguments."""
import ctypes as C
import json as _json
import os as _os

import torch
import triton
import triton.language as tl


@tl.struct_type
class LookbackCfg(C.Structure):
    # status[t] = (flag << 32) | float bits, flag 0 = not ready, 1 = chunk aggregate, 2 = inclusive prefix
    _fields_ = [("status", C.POINTER(C.c_uint64)), ("counters", C.POINTER(C.c_int32)), ("n_cols", C.c_int64),
                ("stride", C.c_int64), ("n_chunks", C.c_int32), ("total", C.c_int32)]


@triton.jit
def cpy_scan_lookback(cfg, x, y, CHUNK: tl.constexpr, ZERO_BLOCK: tl.constexpr):
    """Single-pass inclusive scan with decoupled look-back. Chunk order comes
    from an atomic ticket, so every chunk a workgroup waits on was handed out
    earlier and is already running (no deadlock). The last workgroup to finish
    clears the status words and counters for the next call."""
    status = cfg.status
    counters = cfg.counters
    nc = cfg.n_chunks
    total = cfg.total
    t = tl.atomic_add(counters, 1, sem="relaxed")
    row = t // nc
    c = t - row * nc
    n = cfg.n_cols
    base = row.to(tl.int64) * cfg.stride
    o = c.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
    v = tl.load(x + base + o, mask=o < n, other=0.0)
    agg = tl.sum(v, axis=0)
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
    tl.store(y + base + o, tl.cumsum(v, axis=0) + excl, mask=o < n)
    # self-cleaning: the last finisher resets status + ticket for the next launch
    d = tl.atomic_add(counters + 1, 1, sem="acq_rel")
    if d == total - 1:
        zo = tl.arange(0, ZERO_BLOCK)
        for zb in range(0, total, ZERO_BLOCK):
            tl.store(status + zb + zo, tl.zeros([ZERO_BLOCK], tl.uint64), mask=zb + zo < total)
        tl.store(counters + tl.arange(0, 2), tl.zeros([2], tl.int32))


@tl.struct_type
class ScanCfg(C.Structure):
    _fields_ = [("partial", C.POINTER(C.c_float)), ("n_cols", C.c_int64), ("stride", C.c_int64),
                ("n_chunks", C.c_int32)]


@triton.jit
def cpy_scan_partials(cfg, x, CHUNK: tl.constexpr):
    c = tl.program_id(0)
    row = tl.program_id(1)
    n = cfg.n_cols
    o = c.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
    v = tl.load(x + row.to(tl.int64) * cfg.stride + o, mask=o < n, other=0.0)
    tl.store(cfg.partial + row * cfg.n_chunks + c, tl.sum(v, axis=0))


@triton.jit
def cpy_scan_final(cfg, x, y, CHUNK: tl.constexpr, P: tl.constexpr):
    c = tl.program_id(0)
    row = tl.program_id(1)
    n = cfg.n_cols
    nc = cfg.n_chunks
    po = tl.arange(0, P)
    prev = tl.load(cfg.partial + row * nc + po, mask=po < c, other=0.0)
    off = tl.sum(prev, axis=0)
    o = c.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
    base = row.to(tl.int64) * cfg.stride
    v = tl.load(x + base + o, mask=o < n, other=0.0)
    tl.store(y + base + o, tl.cumsum(v, axis=0) + off, mask=o < n)


CFG = {"chunk": 4096, "nw1": 4, "nw2": 4, "lb_chunk": 2048, "lb_chunk_big": 1024, "big_numel": 4_000_000, "lb_nw": 4}
CFG.update(_json.loads(_os.environ.get("CPY_SCAN_CFG", "{}")))
_cache = {}


def cumsum_cpy(x):
    assert x.ndim == 2 and x.dtype == torch.float32 and x.stride(1) == 1
    rows, n = x.shape
    ch = CFG["chunk"]
    nc = triton.cdiv(n, ch)
    P = triton.next_power_of_2(nc)
    assert P <= 8192
    key = (rows, n, x.stride(0))
    st = _cache.get(key)
    if st is None:
        part = torch.empty(rows * nc, dtype=torch.float32, device=x.device)
        st = _cache[key] = (ScanCfg(C.cast(C.c_void_p(part.data_ptr()), C.POINTER(C.c_float)), n, x.stride(0),
                                    nc).to_device("cuda"), part)
    view = st[0]
    y = torch.empty_like(x)
    cpy_scan_partials[(nc, rows)](view, x, CHUNK=ch, num_warps=CFG["nw1"])
    cpy_scan_final[(nc, rows)](view, x, y, CHUNK=ch, P=P, num_warps=CFG["nw2"])
    return y


_lb = {}


def cumsum_cpy_lookback(x):
    assert x.ndim == 2 and x.dtype == torch.float32 and x.stride(1) == 1
    rows, n = x.shape
    ch = CFG["lb_chunk_big"] if rows * n >= CFG["big_numel"] else CFG["lb_chunk"]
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
    cpy_scan_lookback[(rows * nc, )](st[0], x, y, CHUNK=ch, ZERO_BLOCK=1024, num_warps=CFG["lb_nw"])
    return y
