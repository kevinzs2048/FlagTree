#!/usr/bin/env python3
"""
FlagTree CommonIR -> Hexagon C++17 Phase 3 Live QCS8550 Verification & Benchmark Suite.

Verifies & benchmarks BOTH Phase 3 tracks inside ONE SINGLE persistent HexagonSession:
  Track 1: FlashAttention Prefill (QK^T -> Causal Mask + Online Softmax -> PV)
           Multi-stage VTCM handoff, 5th-thread async HVX || HMX, 0 intermediate S/P DDR!
  Track 2: Quantized Matrix Primitives (Q8_0 INT8 & W4A16 INT4)
           Pure-ISA HVX vrmpy + 4T L2-bypass UDMA + Compiler-Generated Fused SSA Epilogue!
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


class FlashAttnDesc(ctypes.Structure):
    _fields_ = [
        ("H", ctypes.c_int32),
        ("S", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("causal", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("elapsed_us", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("scale", ctypes.c_float),
    ]


class QuantGemmDesc(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("elapsed_us", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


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


def ref_flash_attention(Q, K, V, scale, causal):
    # Exact FP32 reference attention on FP16 inputs
    Qf = Q.astype(np.float32)
    Kf = K.astype(np.float32)
    Vf = V.astype(np.float32)
    H, S, D = Qf.shape
    O = np.empty((H, S, D), dtype=np.float32)
    mask = np.triu(np.ones((S, S), dtype=bool), k=1) if causal else None
    for h in range(H):
        scores = (Qf[h] @ Kf[h].T) * scale
        if causal:
            scores = np.where(mask, -1.0e9, scores)
        m = scores.max(axis=-1, keepdims=True)
        p = np.exp(scores - m)
        p /= p.sum(axis=-1, keepdims=True)
        O[h] = p @ Vf[h]
    return O


def bench_flash_attention(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK 1] CommonIR FlashAttention Prefill (Pure-ISA HMX || 4T HVX Online Softmax)")
    print("=" * 78)
    results = []
    shapes = [
        (8, 256, 64, 0, 20),
        (8, 256, 64, 1, 20),
        (8, 512, 64, 0, 10),
        (8, 512, 64, 1, 10),
        (8, 512, 128, 0, 8),
        (8, 512, 128, 1, 8),
        (8, 1024, 128, 0, 5),
        (8, 1024, 128, 1, 5),
    ]
    rng = np.random.default_rng(42)
    for H, S, D, causal, iters in shapes:
        scale = float(1.0 / np.sqrt(D))
        Q = rng.normal(0.0, 0.45, (H, S, D)).astype(np.float16)
        K = rng.normal(0.0, 0.45, (H, S, D)).astype(np.float16)
        V = rng.normal(0.0, 0.45, (H, S, D)).astype(np.float16)

        bQ = sess.allocate(align4k(Q.nbytes))
        bK = sess.allocate(align4k(K.nbytes))
        bV = sess.allocate(align4k(V.nbytes))
        bO = sess.allocate(align4k(H * S * D * 4))
        bD = sess.allocate(4096)

        write_buf(bQ, Q.tobytes())
        write_buf(bK, K.tobytes())
        write_buf(bV, V.tobytes())

        # Warmup + accuracy run (1 iter)
        d = FlashAttnDesc(H=H, S=S, D=D, causal=causal, iters=1, scale=scale)
        write_buf(bD, bytes(d))
        dispatch(sess, hdr_buf, "libfthx_flash_attn_prefill.so", [bQ, bK, bV, bO, bD])
        out = read_array(bO, np.float32, H * S * D).reshape(H, S, D)
        ref = ref_flash_attention(Q, K, V, scale, bool(causal))
        max_err = float(np.max(np.abs(out - ref)))
        rmse = float(np.sqrt(np.mean((out - ref) ** 2)))

        # Timed benchmark run
        d = FlashAttnDesc(H=H, S=S, D=D, causal=causal, iters=iters, scale=scale)
        write_buf(bD, bytes(d))
        dispatch(sess, hdr_buf, "libfthx_flash_attn_prefill.so", [bQ, bK, bV, bO, bD])
        od = read_struct(bD, FlashAttnDesc)
        us = od.elapsed_us / iters
        ms = us / 1000.0
        # Exact attention FLOPs: 4 * H * S^2 * D (non-causal), ~2 * H * S^2 * D (causal)
        full_flops = 4.0 * H * S * S * D
        eff_flops = full_flops * (0.5 if causal else 1.0)
        eff_tflops = eff_flops / (us * 1e6)
        eq_tflops = full_flops / (us * 1e6)

        tag = "causal" if causal else "full  "
        print(
            f"  FlashAttn({tag}) H={H:2d} S={S:4d} D={D:3d} | "
            f"{ms:7.3f} ms | {eff_tflops:5.3f} TFLOPS (full-eq {eq_tflops:5.3f}) | "
            f"max_err={max_err:.2e} rmse={rmse:.2e}"
        )
        assert max_err < 1.5e-2, f"FlashAttn accuracy failed: max_err={max_err}"
        results.append({
            "H": H, "S": S, "D": D, "causal": causal,
            "ms": round(ms, 4), "us": round(us, 2),
            "eff_tflops": round(eff_tflops, 4), "full_eq_tflops": round(eq_tflops, 4),
            "max_err": max_err, "rmse": rmse,
        })
    return results


def pack_q8_0(W_f32):
    # W_f32: [N, K] -> W_q [nb, ng, 8, 32, 4] int8, W_s [nb, ng//2, 64] float16, W_deq [N, K] float32
    N, K = W_f32.shape
    nb, ng = N // 32, K // 32
    Wg = W_f32.reshape(N, ng, 32)
    max_abs = np.max(np.abs(Wg), axis=-1)
    scales_f16 = np.maximum(max_abs / 127.0, 1e-6).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    Wq = np.clip(np.round(Wg / scales_f32[:, :, None]), -127, 127).astype(np.int8)
    W_deq = (Wq.astype(np.float32) * scales_f32[:, :, None]).reshape(N, K)

    # Hardware-aligned block layouts
    Wq_packed = Wq.reshape(nb, 32, ng, 8, 4).transpose(0, 2, 3, 1, 4).copy()
    Ws_packed = scales_f16.reshape(nb, 32, ng // 2, 2).transpose(0, 2, 1, 3).reshape(nb, ng // 2, 64).copy()
    return Wq_packed, Ws_packed, W_deq


def pack_w4a16(W_f32):
    # W_f32: [N, K] -> W_q [nb, ng, 4, 32, 4] uint8 (u4 = q_i4 + 8), W_s [nb, ng//2, 64] float16
    N, K = W_f32.shape
    nb, ng = N // 32, K // 32
    Wg = W_f32.reshape(N, ng, 32)
    max_abs = np.max(np.abs(Wg), axis=-1)
    scales_f16 = np.maximum(max_abs / 7.0, 1e-6).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    Wq_i4 = np.clip(np.round(Wg / scales_f32[:, :, None]), -8, 7).astype(np.int32)
    W_deq = (Wq_i4.astype(np.float32) * scales_f32[:, :, None]).reshape(N, K)

    Wu4 = (Wq_i4 + 8).astype(np.uint8).reshape(nb, 32, ng, 4, 2, 4).transpose(0, 2, 3, 1, 4, 5)
    Wq_packed = ((Wu4[:, :, :, :, 1, :] << 4) | Wu4[:, :, :, :, 0, :]).copy()
    Ws_packed = scales_f16.reshape(nb, 32, ng // 2, 2).transpose(0, 2, 1, 3).reshape(nb, ng // 2, 64).copy()
    return Wq_packed, Ws_packed, W_deq


def quant_act_ref(X_f32):
    # Matches hvx_quant_block32_f32_to_i8 (round-half-away-from-zero symmetric group-32)
    M, K = X_f32.shape
    ng = K // 32
    Xg = X_f32.reshape(M, ng, 32)
    max_abs = np.max(np.abs(Xg), axis=-1)
    sc = np.where(max_abs > 1e-30, max_abs / 127.0, 0.0).astype(np.float32)
    inv = np.where(max_abs > 1e-30, 127.0 / np.maximum(max_abs, 1e-30), 0.0).astype(np.float32)
    v = Xg * inv[:, :, None]
    xq = np.clip(np.trunc(v + np.copysign(0.5, v)), -127, 127).astype(np.int8)
    return (xq.astype(np.float32) * sc[:, :, None]).reshape(M, K)


def silu(x):
    return x / (1.0 + np.exp(-x))


def bench_quant_track(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK 2] CommonIR Quantized Matrix Primitives (Q8_0 INT8 & W4A16 INT4 + Fused Epilogue)")
    print("=" * 78)
    results = []
    rng = np.random.default_rng(123)

    configs = [
        # (mode, epilogue, so_name, shapes)
        ("Q8_0",  "Bias",      "libfthx_quant_q8_0_bias.so",      [(1, 2560, 2560, 50), (4, 2560, 2560, 30), (16, 2560, 2560, 15), (1, 9728, 2560, 25), (4, 9728, 2560, 15)]),
        ("Q8_0",  "Bias+SiLU", "libfthx_quant_q8_0_bias_silu.so", [(1, 2560, 2560, 50), (4, 2560, 2560, 30), (1, 9728, 2560, 25), (4, 9728, 2560, 15)]),
        ("W4A16", "Bias",      "libfthx_quant_w4a16_bias.so",     [(1, 2560, 2560, 80), (4, 2560, 2560, 40), (16, 2560, 2560, 20), (1, 9728, 2560, 40), (4, 9728, 2560, 20)]),
        ("W4A16", "Bias+SiLU", "libfthx_quant_w4a16_bias_silu.so",[(1, 2560, 2560, 80), (4, 2560, 2560, 40), (1, 9728, 2560, 40), (4, 9728, 2560, 20)]),
    ]

    # Cache packed weights per (mode, N, K) so script runs fast on ARM64
    w_cache = {}

    # Quick 4-mode memory transport sweep on Q8_0 M=1 2560x2560 to pick peak QCS8550 streaming mode!
    best_mem_mode = 0
    best_us = 1e18
    W_probe = rng.normal(0.0, 0.04, (2560, 2560)).astype(np.float32)
    b_probe = rng.uniform(-0.2, 0.2, 2560).astype(np.float32)
    Wq_p, Ws_p, _ = pack_q8_0(W_probe)
    X_p = rng.normal(0.0, 0.8, (1, 2560)).astype(np.float32)
    bXp, bWqp, bWsp, bBp, bYp, bDp = [
        sess.allocate(align4k(a.nbytes)) for a in (X_p, Wq_p, Ws_p, b_probe)
    ] + [sess.allocate(align4k(2560 * 4)), sess.allocate(4096)]
    write_buf(bXp, X_p.tobytes()); write_buf(bWqp, Wq_p.tobytes())
    write_buf(bWsp, Ws_p.tobytes()); write_buf(bBp, b_probe.tobytes())
    print("\n--- Memory Transport Sweep (Q8_0 M=1 2560x2560) ---")
    for mm, mname in [(0, "UDMA-80KB-bypassL2"), (1, "UDMA-80KB-cacheL2 "), (2, "l2fetch-directHVX "), (3, "UDMA-16KB-chunked ")]:
        write_buf(bDp, bytes(QuantGemmDesc(m=1, n=2560, k=2560, mode=mm, iters=30)))
        dispatch(sess, hdr_buf, "libfthx_quant_q8_0_bias.so", [bXp, bWqp, bWsp, bBp, bYp, bDp])
        us_m = read_struct(bDp, QuantGemmDesc).elapsed_us / 30.0
        gbps_m = ((Wq_p.nbytes + Ws_p.nbytes + X_p.nbytes + b_probe.nbytes + 2560 * 4) / 1e9) / (us_m * 1e-6)
        print(f"  mode={mm} ({mname}): {us_m:7.2f} us | {gbps_m:5.2f} GB/s")
        if us_m < best_us:
            best_us = us_m
            best_mem_mode = mm
    print(f"  -> Selected peak transport mode={best_mem_mode} ({best_us:.2f} us)")

    for mode, ep, so_name, shapes in configs:
        print(f"\n--- {mode} + Fused {ep} ({so_name}) ---")
        for M, N, K, iters in shapes:
            key = (mode, N, K)
            if key not in w_cache:
                W_f32 = rng.normal(0.0, 0.04, (N, K)).astype(np.float32)
                bias = rng.uniform(-0.2, 0.2, N).astype(np.float32)
                if mode == "Q8_0":
                    Wq, Ws, W_deq = pack_q8_0(W_f32)
                else:
                    Wq, Ws, W_deq = pack_w4a16(W_f32)
                w_cache[key] = (Wq, Ws, W_deq, bias)
            Wq, Ws, W_deq, bias = w_cache[key]
            X = rng.normal(0.0, 0.8, (M, K)).astype(np.float32)

            bX = sess.allocate(align4k(X.nbytes))
            bWq = sess.allocate(align4k(Wq.nbytes))
            bWs = sess.allocate(align4k(Ws.nbytes))
            bB = sess.allocate(align4k(bias.nbytes))
            bY = sess.allocate(align4k(M * N * 4))
            bD = sess.allocate(4096)

            write_buf(bX, X.tobytes())
            write_buf(bWq, Wq.tobytes())
            write_buf(bWs, Ws.tobytes())
            write_buf(bB, bias.tobytes())

            # Warmup + accuracy check
            d = QuantGemmDesc(m=M, n=N, k=K, mode=best_mem_mode, iters=1)
            write_buf(bD, bytes(d))
            dispatch(sess, hdr_buf, so_name, [bX, bWq, bWs, bB, bY, bD])
            Y = read_array(bY, np.float32, M * N).reshape(M, N)

            X_deq = quant_act_ref(X)
            ref_q = X_deq @ W_deq.T + bias[None, :]
            if ep == "Bias+SiLU":
                ref_q = silu(ref_q)
            max_err = float(np.max(np.abs(Y - ref_q)))
            rmse = float(np.sqrt(np.mean((Y - ref_q) ** 2)))

            # Timed run
            d = QuantGemmDesc(m=M, n=N, k=K, mode=best_mem_mode, iters=iters)
            write_buf(bD, bytes(d))
            dispatch(sess, hdr_buf, so_name, [bX, bWq, bWs, bB, bY, bD])
            od = read_struct(bD, QuantGemmDesc)
            us = od.elapsed_us / iters

            total_bytes = Wq.nbytes + Ws.nbytes + X.nbytes + bias.nbytes + M * N * 4
            gbps = (total_bytes / 1e9) / (us * 1e-6)
            gops = (2.0 * M * N * K / 1e9) / (us * 1e-6)

            print(
                f"  {mode:5s} {ep:9s} M={M:2d} N={N:4d} K={K:4d} | "
                f"{us:7.2f} us | {gbps:5.2f} GB/s | {gops:6.1f} GOPS | "
                f"max_err={max_err:.2e} rmse={rmse:.2e}"
            )
            assert max_err < 2e-2, f"{mode} {ep} accuracy failed: max_err={max_err}"
            results.append({
                "mode": mode, "epilogue": ep, "M": M, "N": N, "K": K,
                "us": round(us, 2), "gbps": round(gbps, 2), "gops": round(gops, 2),
                "max_err": max_err, "rmse": rmse,
            })
    return results


def main():
    lib_dir = os.environ.get("FLAGTREE_HX_LIB_DIR", "/tmp/flagtree_hx_phase2")
    rt_so = os.path.join(lib_dir, "libflagtree_hexagon_rt.so")
    print(f"[Phase 3] Opening persistent HexagonSession({rt_so})")
    sess = HexagonSession(rt_so, session=0)
    try:
        hdr_buf = sess.allocate(4096)
        fa_res = bench_flash_attention(sess, hdr_buf)
        q_res = bench_quant_track(sess, hdr_buf)
    finally:
        sess.close()

    summary = {"flash_attention": fa_res, "quant_matmul": q_res}
    out_json = os.path.join(lib_dir, "phase3_qcs8550_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Phase 3] ALL CHECKS PASSED! Results written to {out_json}")


if __name__ == "__main__":
    main()
