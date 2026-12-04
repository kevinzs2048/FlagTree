#!/usr/bin/env python3
"""
FlagTree CommonIR -> Hexagon C++17 Phase 2 Live QCS8550 Verification & Benchmark Suite.

Architecture under test (100% Decoupled 2-Layer Runtime):
  - Layer 1: libflagtree_hexagon_rt.so (owns QuRT 4T+5th-HMX pool, HAP, VTCM, dlopen cache)
  - Layer 2: 9 compiler-generated pure-ISA operator .so files (0 qurt_*, 0 HAP_*, 0 malloc, 0 IEEE HVX!)
  - ALL 8 benchmark groups run sequentially inside ONE SINGLE persistent HexagonSession!
"""

import ctypes
import json
import os
import sys
import numpy as np
from triton.flagmega.runtime.device.hexagon import HexagonSession

FLAGTREE_DISPATCH_MAGIC = 0x46544858


class FlagTreeDispatchHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("so_path", ctypes.c_char * 248),
        ("symbol", ctypes.c_char * 64),
        ("status", ctypes.c_int32),
        ("kernel_us", ctypes.c_int32),
    ]


assert ctypes.sizeof(FlagTreeDispatchHeader) == 328


class ElemDesc(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("mode", ctypes.c_int32),
                ("iters", ctypes.c_int32), ("elapsed_us", ctypes.c_int32)]


class RowDesc(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int32), ("cols", ctypes.c_int32),
                ("mode", ctypes.c_int32), ("iters", ctypes.c_int32),
                ("elapsed_us", ctypes.c_int32)]


class TensorViewWithPtr(ctypes.Structure):
    _fields_ = [("base", ctypes.c_uint64), ("shape", ctypes.c_int32 * 4),
                ("stride", ctypes.c_int32 * 4), ("ndim", ctypes.c_int32),
                ("_tail_pad", ctypes.c_uint8 * 4)]


assert ctypes.sizeof(TensorViewWithPtr) == 48


class BundleRmsResDesc(ctypes.Structure):
    _fields_ = [("x_view", TensorViewWithPtr), ("eps", ctypes.c_float),
                ("mode", ctypes.c_int32), ("iters", ctypes.c_int32),
                ("rows_done", ctypes.c_int32), ("elapsed_us", ctypes.c_int32),
                ("_tail_pad", ctypes.c_uint8 * 4)]


assert ctypes.sizeof(BundleRmsResDesc) == 72


class GemmDesc(ctypes.Structure):
    _fields_ = [("m", ctypes.c_int32), ("n", ctypes.c_int32), ("k", ctypes.c_int32),
                ("mode", ctypes.c_int32), ("iters", ctypes.c_int32),
                ("elapsed_us", ctypes.c_int32), ("status", ctypes.c_int32)]


def write_buf(buf, data: bytes):
    ctypes.memmove(buf.address, data, len(data))


def read_struct(buf, cls):
    return cls.from_buffer_copy(ctypes.string_at(buf.address, ctypes.sizeof(cls)))


def read_array(buf, dtype, count):
    return np.frombuffer(
        ctypes.string_at(buf.address, count * np.dtype(dtype).itemsize), dtype=dtype
    ).copy()


def align4k(n: int) -> int:
    return (n + 4095) & ~4095


def dispatch(sess, hdr_buf, so_name: str, bufs: list):
    hdr = FlagTreeDispatchHeader(
        magic=FLAGTREE_DISPATCH_MAGIC,
        flags=1,
        so_path=so_name.encode("utf-8"),
        symbol=b"flagtree_kernel_launch",
    )
    write_buf(hdr_buf, bytes(hdr))
    rc, _, _ = sess.launch([(hdr_buf, 0)] + [(b, 0) for b in bufs])
    out_hdr = read_struct(hdr_buf, FlagTreeDispatchHeader)
    if rc != 0:
        raise RuntimeError(f"Dispatch failed for {so_name}: rc={rc}, hdr.status={out_hdr.status}")
    return out_hdr


def bench_swiglu(sess, hdr_buf):
    print("\n=== [1/8] @triton.jit SwiGLU+Bias+Res (N=524,288, auto-sub-tiled 16384->4096, Phase2 Horner fix!) ===")
    N = 524288
    rng = np.random.default_rng(1)
    gate = rng.uniform(-3.0, 3.0, N).astype(np.float32)
    bias = rng.uniform(-0.5, 0.5, N).astype(np.float32)
    up = rng.uniform(-2.0, 2.0, N).astype(np.float32)
    res = rng.uniform(-2.0, 2.0, N).astype(np.float32)
    g = gate + bias
    ref = ((g / (1.0 + np.exp(-g))) * up + res).astype(np.float32)

    so = "libfthx_test_triton_swiglu_auto_subtile.so"
    bg, bb, bu, br, bo, bd = [sess.allocate(N * 4) for _ in range(5)] + [sess.allocate(4096)]
    for b, arr in zip([bg, bb, bu, br], [gate, bias, up, res]):
        write_buf(b, arr.tobytes())

    out_res = {}
    for label, mode, iters in [("4t_udma_hvx", 0, 50), ("1t_udma_hvx", 2, 15), ("1t_scalar", 1, 2)]:
        write_buf(bd, bytes(ElemDesc(n=N, mode=mode, iters=1)))
        dispatch(sess, hdr_buf, so, [bg, bb, bu, br, bo, bd])
        out = read_array(bo, np.float32, N)
        max_err = float(np.max(np.abs(out - ref)))

        write_buf(bd, bytes(ElemDesc(n=N, mode=mode, iters=iters)))
        dispatch(sess, hdr_buf, so, [bg, bb, bu, br, bo, bd])
        d = read_struct(bd, ElemDesc)
        us = d.elapsed_us / iters
        gb_s = (5 * N * 4) / (us * 1e-6) / 1e9
        out_res[label] = {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err}
        print(f"  {label:16s}: {us:9.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e}")
    out_res["speedup_vs_scalar"] = round(out_res["1t_scalar"]["us"] / out_res["4t_udma_hvx"]["us"], 1)
    print(f"  -> Speedup vs scalar: {out_res['speedup_vs_scalar']}x")
    return out_res


def bench_gelu(sess, hdr_buf):
    print("\n=== [2/8] @triton.jit GELU-tanh (Aligned N=524,288 + Prime Unaligned N=500,003) ===")
    so = "libfthx_test_gelu_tanh.so"
    out_res = {}
    for N, iters in [(524288, 50), (500003, 50)]:
        rng = np.random.default_rng(10 + N)
        x = rng.uniform(-4.0, 4.0, N).astype(np.float32)
        ref = (0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))).astype(np.float32)
        bx, bo, bd = sess.allocate(align4k(N * 4)), sess.allocate(align4k(N * 4)), sess.allocate(4096)
        write_buf(bx, x.tobytes())
        write_buf(bd, bytes(ElemDesc(n=N, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so, [bx, bo, bd])
        out = read_array(bo, np.float32, N)
        max_err = float(np.max(np.abs(out - ref)))
        tail_err = float(np.max(np.abs(out[-11:] - ref[-11:])))

        write_buf(bd, bytes(ElemDesc(n=N, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so, [bx, bo, bd])
        d = read_struct(bd, ElemDesc)
        us = d.elapsed_us / iters
        gb_s = (2 * N * 4) / (us * 1e-6) / 1e9
        out_res[f"N={N}"] = {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err, "tail_err": tail_err}
        print(f"  N={N:<7d}: {us:8.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e} | tail_err={tail_err:.2e}")
    return out_res


def bench_softmax(sess, hdr_buf):
    print("\n=== [3/8] @triton.jit Softmax (Aligned [128,2560] + Unaligned [127,513]) ===")
    so = "libfthx_test_softmax_row_parallel.so"
    out_res = {}
    for R, C, iters in [(128, 2560, 50), (127, 513, 100)]:
        rng = np.random.default_rng(2 + C)
        x = rng.uniform(-5.0, 5.0, (R, C)).astype(np.float32)
        xm = x - np.max(x, axis=1, keepdims=True)
        ex = np.exp(xm)
        ref = (ex / np.sum(ex, axis=1, keepdims=True)).astype(np.float32)

        bx, bo, bd = sess.allocate(align4k(R * C * 4)), sess.allocate(align4k(R * C * 4)), sess.allocate(4096)
        write_buf(bx, x.tobytes())
        write_buf(bd, bytes(RowDesc(rows=R, cols=C, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so, [bx, bo, bd])
        out = read_array(bo, np.float32, R * C).reshape(R, C)
        max_err = float(np.max(np.abs(out - ref)))
        tail_err = float(np.max(np.abs(out[:, -1] - ref[:, -1])))

        write_buf(bd, bytes(RowDesc(rows=R, cols=C, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so, [bx, bo, bd])
        d = read_struct(bd, RowDesc)
        us = d.elapsed_us / iters
        gb_s = (2 * R * C * 4) / (us * 1e-6) / 1e9
        out_res[f"{R}x{C}"] = {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err, "last_col_err": tail_err}
        print(f"  shape={R}x{C:<4d}: {us:8.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e} | last_col_err={tail_err:.2e}")
    return out_res


def bench_layernorm(sess, hdr_buf):
    print("\n=== [4/8] @triton.jit LayerNorm (2-pass reduce + auto broadcast_row weights!) ===")
    so = "libfthx_test_layernorm_row_parallel.so"
    out_res = {}
    for R, C, iters in [(128, 2560, 50), (127, 513, 100)]:
        rng = np.random.default_rng(40 + C)
        x = rng.uniform(-3.0, 3.0, (R, C)).astype(np.float32)
        w = rng.uniform(0.5, 1.5, C).astype(np.float32)
        b = rng.uniform(-0.5, 0.5, C).astype(np.float32)
        mean = np.mean(x, axis=1, keepdims=True)
        var = np.mean((x - mean) ** 2, axis=1, keepdims=True)
        ref = ((x - mean) / np.sqrt(var + 1e-5) * w + b).astype(np.float32)

        bx = sess.allocate(align4k(R * C * 4))
        bw = sess.allocate(align4k(C * 4))
        bb = sess.allocate(align4k(C * 4))
        bo = sess.allocate(align4k(R * C * 4))
        bd = sess.allocate(4096)
        write_buf(bx, x.tobytes())
        write_buf(bw, w.tobytes())
        write_buf(bb, b.tobytes())

        write_buf(bd, bytes(RowDesc(rows=R, cols=C, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so, [bx, bw, bb, bo, bd])
        out = read_array(bo, np.float32, R * C).reshape(R, C)
        max_err = float(np.max(np.abs(out - ref)))
        tail_err = float(np.max(np.abs(out[:, -1] - ref[:, -1])))

        write_buf(bd, bytes(RowDesc(rows=R, cols=C, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so, [bx, bw, bb, bo, bd])
        d = read_struct(bd, RowDesc)
        us = d.elapsed_us / iters
        gb_s = (2 * R * C * 4 + 2 * C * 4) / (us * 1e-6) / 1e9
        out_res[f"{R}x{C}"] = {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err, "last_col_err": tail_err}
        print(f"  shape={R}x{C:<4d}: {us:8.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e} | last_col_err={tail_err:.2e}")
    return out_res


def bench_bundle_rmsnorm_res(sess, hdr_buf):
    print("\n=== [5/8] Multi-Op Bundle (RMSNorm -> Residual) + VTCM Handoff + PR #1421 x_view.base Relocation ===")
    so = "libfthx_test_bundle_rmsnorm_residual_vtcm.so"
    out_res = {}
    for R, C, iters in [(128, 2560, 50), (127, 513, 100)]:
        rng = np.random.default_rng(3 + C)
        x = rng.uniform(-3.0, 3.0, (R, C)).astype(np.float32)
        w = rng.uniform(0.5, 1.5, C).astype(np.float32)
        r = rng.uniform(-2.0, 2.0, (R, C)).astype(np.float32)
        eps = 1e-5
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)
        ref = (x * inv_rms * w + r).astype(np.float32)

        bx = sess.allocate(align4k(R * C * 4))
        bw = sess.allocate(align4k(C * 4))
        br = sess.allocate(align4k(R * C * 4))
        by = sess.allocate(align4k(R * C * 4))
        bd = sess.allocate(4096)
        write_buf(bx, x.tobytes())
        write_buf(bw, w.tobytes())
        write_buf(br, r.tobytes())

        # PR #1421 pointer relocation handle: (slot=0 << 32) | offset=0!
        tv = TensorViewWithPtr(base=(0 << 32) | 0, shape=(R, C, 1, 1), stride=(C, 1, 1, 1), ndim=2)
        write_buf(bd, bytes(BundleRmsResDesc(x_view=tv, eps=eps, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so, [bx, bw, br, by, bd])
        out = read_array(by, np.float32, R * C).reshape(R, C)
        d0 = read_struct(bd, BundleRmsResDesc)
        max_err = float(np.max(np.abs(out - ref)))
        tail_err = float(np.max(np.abs(out[:, -1] - ref[:, -1])))

        write_buf(bd, bytes(BundleRmsResDesc(x_view=tv, eps=eps, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so, [bx, bw, br, by, bd])
        d = read_struct(bd, BundleRmsResDesc)
        us = d.elapsed_us / iters
        gb_s = (3 * R * C * 4 + C * 4) / (us * 1e-6) / 1e9
        out_res[f"{R}x{C}"] = {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err,
                               "last_col_err": tail_err, "rows_done": int(d0.rows_done)}
        print(f"  shape={R}x{C:<4d}: {us:8.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e} | "
              f"last_col_err={tail_err:.2e} | rows_done={d0.rows_done}")
    return out_res


def bench_blind_polycom(sess, hdr_buf):
    print("\n=== [6/8] Blind Unseen PolyCom + Gaussian Exp (Prime N=500,003, 11 tail elems) ===")
    so = "libfthx_test_blind_polycom.so"
    N = 500003
    rng = np.random.default_rng(99)
    x = rng.uniform(-2.0, 2.0, N).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, N).astype(np.float32)
    ref = (0.5 * x + 0.25 * x * x + 0.125 * x * x * x + np.exp(-(x * x)) * b).astype(np.float32)

    bx, bb, bo, bd = sess.allocate(align4k(N * 4)), sess.allocate(align4k(N * 4)), sess.allocate(align4k(N * 4)), sess.allocate(4096)
    write_buf(bx, x.tobytes())
    write_buf(bb, b.tobytes())

    write_buf(bd, bytes(ElemDesc(n=N, mode=0, iters=1)))
    dispatch(sess, hdr_buf, so, [bx, bb, bo, bd])
    out = read_array(bo, np.float32, N)
    max_err = float(np.max(np.abs(out - ref)))
    tail_err = float(np.max(np.abs(out[-11:] - ref[-11:])))

    write_buf(bd, bytes(ElemDesc(n=N, mode=0, iters=50)))
    dispatch(sess, hdr_buf, so, [bx, bb, bo, bd])
    d = read_struct(bd, ElemDesc)
    us = d.elapsed_us / 50.0
    gb_s = (3 * N * 4) / (us * 1e-6) / 1e9
    print(f"  N={N}: {us:8.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e} | tail11_err={tail_err:.2e}")
    return {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err, "tail11_err": tail_err}


def bench_hmx_gemm_ab(sess, hdr_buf):
    print("\n=== [7/8] Pure-ISA HMX GEMM + Fused Bias+SiLU: Sync vs 5th-Thread Async HVX || HMX A/B ===")
    shapes = [
        (256, 256, 256, 40),
        (512, 512, 512, 20),
        (1024, 1024, 1024, 10),
        (512, 2560, 2560, 5),   # Real Qwen3-4B prefill linear projection!
        (1024, 2560, 2560, 3),  # 1024-token Qwen3-4B prefill (13.4 GFLOPs!)
    ]
    out_res = {}
    for M, N, K, iters in shapes:
        rng = np.random.default_rng(7 + M + N)
        A = rng.uniform(-0.3, 0.3, (M, K)).astype(np.float16)
        B = rng.uniform(-0.3, 0.3, (K, N)).astype(np.float16)
        bias = rng.uniform(-0.2, 0.2, N).astype(np.float32)
        mm = A.astype(np.float32) @ B.astype(np.float32) + bias[None, :]
        ref = (mm / (1.0 + np.exp(-mm))).astype(np.float32)

        ba = sess.allocate(align4k(M * K * 2))
        bb = sess.allocate(align4k(K * N * 2))
        bbias = sess.allocate(align4k(N * 4))
        bc = sess.allocate(align4k(M * N * 4))
        bd = sess.allocate(4096)
        write_buf(ba, A.tobytes())
        write_buf(bb, B.tobytes())
        write_buf(bbias, bias.tobytes())

        key = f"{M}x{N}x{K}"
        out_res[key] = {}
        variants = [("async_5th_thread", "libfthx_test_gemm_hmx_fused_silu.so")]
        if M <= 512 or (M <= 1024 and N <= 1024):
            variants.insert(0, ("sync_baseline", "libfthx_gemm_sync_hmx.so"))

        for vname, so in variants:
            modes = [("prepacked_B", 1), ("online_AB", 0)] if (M <= 1024 and N <= 1024) else [("tiled_online", 0)]
            for mlabel, mode in modes:
                write_buf(bd, bytes(GemmDesc(m=M, n=N, k=K, mode=mode, iters=1)))
                dispatch(sess, hdr_buf, so, [ba, bb, bbias, bc, bd])
                out = read_array(bc, np.float32, M * N).reshape(M, N)
                rel_err = float(np.max(np.abs(out - ref)) / (np.max(np.abs(ref)) + 1e-6))

                write_buf(bd, bytes(GemmDesc(m=M, n=N, k=K, mode=mode, iters=iters)))
                dispatch(sess, hdr_buf, so, [ba, bb, bbias, bc, bd])
                d = read_struct(bd, GemmDesc)
                us = d.elapsed_us / iters
                tflops = (2.0 * M * N * K) / (us * 1e-6) / 1e12
                tag = f"{vname}_{mlabel}"
                out_res[key][tag] = {"us": round(us, 2), "tflops": round(tflops, 3), "rel_err": rel_err}
                print(f"  {key:13s} | {tag:28s}: {us:8.2f} us | {tflops:6.3f} TFLOPS | rel_err={rel_err:.2e}")
    return out_res


def bench_hmx_roofline_and_gelu(sess, hdr_buf):
    print("\n=== [9/9] Pure-Gen HMX Roofline (MatMul+Bias) & Unseen Fused Epilogue (MatMul+Bias+GELU) ===")
    shapes = [(512, 512, 512, 20), (1024, 1024, 1024, 10), (512, 2560, 2560, 5), (1024, 2560, 2560, 3)]
    out_res = {}
    for M, N, K, iters in shapes:
        rng = np.random.default_rng(17 + M + N)
        A = rng.uniform(-0.3, 0.3, (M, K)).astype(np.float16)
        B = rng.uniform(-0.3, 0.3, (K, N)).astype(np.float16)
        bias = rng.uniform(-0.2, 0.2, N).astype(np.float32)
        mm = (A.astype(np.float32) @ B.astype(np.float32) + bias[None, :]).astype(np.float32)
        ref_gelu = (0.5 * mm * (1.0 + np.tanh(0.7978845608 * (mm + 0.044715 * mm * mm * mm)))).astype(np.float32)

        ba = sess.allocate(align4k(M * K * 2))
        bb = sess.allocate(align4k(K * N * 2))
        bbias = sess.allocate(align4k(N * 4))
        bc = sess.allocate(align4k(M * N * 4))
        bd = sess.allocate(4096)
        write_buf(ba, A.tobytes())
        write_buf(bb, B.tobytes())
        write_buf(bbias, bias.tobytes())

        key = f"{M}x{N}x{K}"
        out_res[key] = {}
        mode = 1 if (M <= 1024 and N <= 1024) else 0
        for label, so, ref in [
            ("matmul_bias_roofline", "libfthx_test_gemm_hmx_pure_bias.so", mm),
            ("matmul_bias_gelu",     "libfthx_test_gemm_hmx_fused_gelu.so", ref_gelu),
        ]:
            write_buf(bd, bytes(GemmDesc(m=M, n=N, k=K, mode=mode, iters=1)))
            dispatch(sess, hdr_buf, so, [ba, bb, bbias, bc, bd])
            out = read_array(bc, np.float32, M * N).reshape(M, N)
            rel_err = float(np.max(np.abs(out - ref)) / (np.max(np.abs(ref)) + 1e-6))

            write_buf(bd, bytes(GemmDesc(m=M, n=N, k=K, mode=mode, iters=iters)))
            dispatch(sess, hdr_buf, so, [ba, bb, bbias, bc, bd])
            d = read_struct(bd, GemmDesc)
            us = d.elapsed_us / iters
            tflops = (2.0 * M * N * K) / (us * 1e-6) / 1e12
            out_res[key][label] = {"us": round(us, 2), "tflops": round(tflops, 3), "rel_err": rel_err}
            print(f"  {key:13s} | {label:22s}: {us:8.2f} us | {tflops:6.3f} TFLOPS | rel_err={rel_err:.2e}")
    return out_res


def bench_python_triton_quick_gelu(sess, hdr_buf):
    print("\n=== [8/8] Real Python `@triton.jit` QuickGELU+Residual (N=524,288, auto-sub-tiled 16384->4096) ===")
    so = "libfthx_quick_gelu_residual_triton.so"
    N = 524288
    rng = np.random.default_rng(77)
    x = rng.uniform(-4.0, 4.0, N).astype(np.float32)
    res = rng.uniform(-2.0, 2.0, N).astype(np.float32)
    ref = (x / (1.0 + np.exp(-1.702 * x)) + res).astype(np.float32)

    bx, br, bo, bd = sess.allocate(N * 4), sess.allocate(N * 4), sess.allocate(N * 4), sess.allocate(4096)
    write_buf(bx, x.tobytes())
    write_buf(br, res.tobytes())
    write_buf(bd, bytes(ElemDesc(n=N, mode=0, iters=1)))
    dispatch(sess, hdr_buf, so, [bx, br, bo, bd])
    out = read_array(bo, np.float32, N)
    max_err = float(np.max(np.abs(out - ref)))

    write_buf(bd, bytes(ElemDesc(n=N, mode=0, iters=50)))
    dispatch(sess, hdr_buf, so, [bx, br, bo, bd])
    d = read_struct(bd, ElemDesc)
    us = d.elapsed_us / 50.0
    gb_s = (3 * N * 4) / (us * 1e-6) / 1e9
    print(f"  N={N}: {us:8.2f} us/iter | {gb_s:6.2f} GB/s | max_err={max_err:.2e}")
    return {"us": round(us, 2), "gb_s": round(gb_s, 2), "max_err": max_err}


def main():
    rt_so = sys.argv[1] if len(sys.argv) > 1 else "/tmp/flagtree_hx_phase2/libflagtree_hexagon_rt.so"
    print(f"Opening SINGLE persistent Layer-1 HexagonSession: {rt_so}")
    sess = HexagonSession(rt_so, session=0)
    hdr_buf = sess.allocate(4096)

    results = {}
    try:
        results["1_swiglu_bias_res"] = bench_swiglu(sess, hdr_buf)
        results["2_gelu_tanh"] = bench_gelu(sess, hdr_buf)
        results["3_softmax"] = bench_softmax(sess, hdr_buf)
        results["4_layernorm"] = bench_layernorm(sess, hdr_buf)
        results["5_bundle_rmsnorm_res"] = bench_bundle_rmsnorm_res(sess, hdr_buf)
        results["6_blind_polycom"] = bench_blind_polycom(sess, hdr_buf)
        results["7_hmx_gemm_ab"] = bench_hmx_gemm_ab(sess, hdr_buf)
        results["8_python_triton_quick_gelu"] = bench_python_triton_quick_gelu(sess, hdr_buf)
        results["9_hmx_roofline_and_gelu"] = bench_hmx_roofline_and_gelu(sess, hdr_buf)
    finally:
        sess.close()

    out_path = "/tmp/flagtree_hx_phase2/results_phase2_8550.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[ALL 8 LIVE QCS8550 BENCHMARKS COMPLETE] Saved to {out_path}")


if __name__ == "__main__":
    main()
