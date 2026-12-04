#!/usr/bin/env python3
"""
Phase 5 Live QCS8550 Verification & Benchmark Suite (FlagTree -> FlagMega Asset Bundle).

Loads ALL Layer-2 pure-ISA .so kernels directly from the exported FlagMega
`manifest.json` bundle inside ONE persistent FlagMega `HexagonSession`:
  - Track 1: Phase 5A Fast Base-2 SiLU + 3-Chunk K-Tiling + Fused W4A16+Bias+2D-Residual
  - Track 2: Phase 5B Generic Composable scf.for Tile-Loop Kernel (`generic_silu_weighted_sum`)
  - Track 3: Graph-Fused Qwen3-4B W4A16 Single-Layer Decode (10 dispatches, L=128..2048, NumPy FP32 check)
  - Track 4: Graph-Fused Qwen3-4B W4A16 Single-Layer Prefill (S=512, Unified W4A16 Hybrid-HMX)
"""

from __future__ import annotations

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
        ("so_path", ctypes.c_char * 256),
        ("symbol", ctypes.c_char * 128),
        ("status", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class RowDesc(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int32), ("cols", ctypes.c_int32),
                ("mode", ctypes.c_int32), ("iters", ctypes.c_int32),
                ("elapsed_us", ctypes.c_int32), ("status", ctypes.c_int32)]


class ElemDesc(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("mode", ctypes.c_int32),
                ("iters", ctypes.c_int32), ("elapsed_us", ctypes.c_int32),
                ("status", ctypes.c_int32)]


class QuantGemmDesc(ctypes.Structure):
    _fields_ = [("m", ctypes.c_int32), ("n", ctypes.c_int32), ("k", ctypes.c_int32),
                ("mode", ctypes.c_int32), ("iters", ctypes.c_int32),
                ("elapsed_us", ctypes.c_int32), ("status", ctypes.c_int32)]


class GqaDecodeDesc(ctypes.Structure):
    _fields_ = [
        ("H_q", ctypes.c_int32), ("H_kv", ctypes.c_int32),
        ("kv_len", ctypes.c_int32), ("max_seq", ctypes.c_int32),
        ("D", ctypes.c_int32), ("iters", ctypes.c_int32),
        ("elapsed_us", ctypes.c_int32), ("status", ctypes.c_int32),
        ("scale", ctypes.c_float),
    ]


class QkRopeDesc(ctypes.Structure):
    _fields_ = [
        ("S", ctypes.c_int32), ("H_q", ctypes.c_int32), ("H_kv", ctypes.c_int32),
        ("D", ctypes.c_int32), ("pos", ctypes.c_int32), ("max_seq", ctypes.c_int32),
        ("write_q_f16", ctypes.c_int32), ("iters", ctypes.c_int32),
        ("elapsed_us", ctypes.c_int32), ("status", ctypes.c_int32),
        ("eps", ctypes.c_float),
    ]


class FlashAttnDesc(ctypes.Structure):
    _fields_ = [
        ("H", ctypes.c_int32), ("S", ctypes.c_int32), ("D", ctypes.c_int32),
        ("causal", ctypes.c_int32), ("iters", ctypes.c_int32),
        ("elapsed_us", ctypes.c_int32), ("status", ctypes.c_int32),
        ("scale", ctypes.c_float),
    ]


class GenericLoopDesc(ctypes.Structure):
    _fields_ = [
        ("k_slices", ctypes.c_int32), ("cols", ctypes.c_int32),
        ("iters", ctypes.c_int32), ("elapsed_us", ctypes.c_int32),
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


def pack_w4a16(W_f32):
    N, K = W_f32.shape
    nb, ng = N // 32, K // 32
    Wg = W_f32.reshape(N, ng, 32)
    max_abs = np.max(np.abs(Wg), axis=-1)
    scales_f16 = np.maximum(max_abs / 7.0, 1e-6).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    Wq_i4 = np.clip(np.round(Wg / scales_f32[:, :, None]), -8, 7).astype(np.int32)
    W_deq = (Wq_i4.astype(np.float32) * scales_f32[:, :, None]).reshape(N, K)
    Wq_u4 = (Wq_i4 + 8).astype(np.uint8)
    Wq_5d = Wq_u4.reshape(nb, 32, ng, 4, 2, 4)
    Wq_packed = ((Wq_5d[:, :, :, :, 1, :] << 4) | Wq_5d[:, :, :, :, 0, :]).transpose(0, 2, 3, 1, 4).copy()
    Ws_packed = scales_f16.reshape(nb, 32, ng // 2, 2).transpose(0, 2, 1, 3).reshape(nb, ng // 2, 64).copy()
    return Wq_packed, Ws_packed, W_deq


def silu(x):
    return x / (1.0 + np.exp(-x))


def rmsnorm_ref(x, w, eps=1e-6):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def neox_rope_ref(x, cos_t, sin_t):
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * cos_t - x1 * sin_t, x1 * cos_t + x0 * sin_t], axis=-1)


def gqa_decode_ref(Q, K_c, V_c, kv_len, scale):
    H_q, D = Q.shape
    H_kv = K_c.shape[0]
    G = H_q // H_kv
    O = np.zeros((H_q, D), dtype=np.float32)
    for kh in range(H_kv):
        Kf = K_c[kh, :kv_len, :].astype(np.float32)
        Vf = V_c[kh, :kv_len, :].astype(np.float32)
        for g in range(G):
            q = Q[kh * G + g]
            s = (Kf @ q) * scale
            s -= np.max(s)
            p = np.exp(s)
            p /= np.sum(p)
            O[kh * G + g] = p @ Vf
    return O


def bench_track1_phase5a_quant(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK 1] Phase 5A: Fast Base-2 SiLU + 3-Chunk K-Tiling + W4A16+Bias+Residual")
    print("=" * 78)
    rng = np.random.default_rng(501)
    res = []

    # Part A: Fast Base-2 SiLU & 3-chunk K-Tiling (Prefill M=512)
    cases = [
        ("Bias+SiLU (Fast exp2+rcp2)", "libfthx_quant_w4a16_bias_silu.so", 512, 9728, 2560, False, True, 5),
        ("Bias 3-Chunk K-Tile (down)", "libfthx_quant_w4a16_bias.so",      512, 2560, 9728, False, False, 5),
        ("Bias+Residual (o_proj P)",   "libfthx_quant_w4a16_bias_residual.so", 512, 2560, 4096, True, False, 5),
        ("Bias+Residual (down_proj P)","libfthx_quant_w4a16_bias_residual.so", 512, 2560, 9728, True, False, 5),
        ("Bias+Residual (o_proj D)",   "libfthx_quant_w4a16_bias_residual.so", 1,   2560, 4096, True, False, 40),
        ("Bias+Residual (down_proj D)","libfthx_quant_w4a16_bias_residual.so", 1,   2560, 9728, True, False, 40),
    ]
    for label, so, M, N, K, has_res, is_silu, iters in cases:
        W = rng.normal(0.0, 0.04, (N, K)).astype(np.float32)
        bias = rng.uniform(-0.2, 0.2, N).astype(np.float32)
        X = rng.normal(0.0, 0.5, (M, K)).astype(np.float32)
        R = rng.normal(0.0, 0.5, (M, N)).astype(np.float32) if has_res else None
        Wq, Ws, W_deq = pack_w4a16(W)

        bX = sess.allocate(align4k(X.nbytes))
        bWq = sess.allocate(align4k(Wq.nbytes))
        bWs = sess.allocate(align4k(Ws.nbytes))
        bB = sess.allocate(align4k(bias.nbytes))
        bR = sess.allocate(align4k(R.nbytes)) if has_res else None
        bY = sess.allocate(align4k(M * N * 4))
        bD = sess.allocate(4096)
        write_buf(bX, X.tobytes()); write_buf(bWq, Wq.tobytes())
        write_buf(bWs, Ws.tobytes()); write_buf(bB, bias.tobytes())
        if has_res:
            write_buf(bR, R.tobytes())

        bufs = [bX, bWq, bWs, bB, bR, bY, bD] if has_res else [bX, bWq, bWs, bB, bY, bD]
        write_buf(bD, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so, bufs)
        Y = read_array(bY, np.float32, M * N).reshape(M, N)

        ref = X @ W_deq.T + bias[None, :]
        if is_silu:
            ref = silu(ref)
        if has_res:
            ref = ref + R
        max_err = float(np.max(np.abs(Y - ref)))
        rmse = float(np.sqrt(np.mean((Y - ref) ** 2)))

        write_buf(bD, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so, bufs)
        us = read_struct(bD, QuantGemmDesc).elapsed_us / iters

        if M >= 32:
            tflops = (2.0 * M * N * K) / (us * 1e6)
            print(f"  {label:28s} {M:3d}x{N:4d}x{K:4d} | {us/1000.0:6.3f} ms | {tflops:5.3f} TFLOPS | max_err={max_err:.2e} rmse={rmse:.2e}")
            assert max_err < 1.0e-2, f"Prefill accuracy fail on {label}: {max_err}"
            res.append({"label": label, "M": M, "N": N, "K": K, "ms": round(us/1000.0, 3), "tflops": round(tflops, 3), "max_err": max_err})
        else:
            gbps = (Wq.nbytes + Ws.nbytes + (R.nbytes if has_res else 0)) / (us * 1e3)
            print(f"  {label:28s} {M:3d}x{N:4d}x{K:4d} | {us:6.2f} us | {gbps:5.2f} GB/s   | max_err={max_err:.2e} rmse={rmse:.2e}")
            assert max_err < 5.0e-2, f"Decode accuracy fail on {label}: {max_err}"
            res.append({"label": label, "M": M, "N": N, "K": K, "us": round(us, 2), "gbps": round(gbps, 2), "max_err": max_err})
    return res


def bench_track2_generic_scf_loop(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK 2] Phase 5B: Generic Composable scf.for Tile-Loop Kernel (Zero Template!)")
    print("=" * 78)
    rng = np.random.default_rng(502)
    res = []
    for K, cols, iters in [(8, 16384, 50), (16, 16384, 30), (8, 65536, 20)]:
        X = rng.normal(0.0, 1.0, (K, cols)).astype(np.float32)
        W = rng.normal(0.0, 0.5, (K, cols)).astype(np.float32)
        B = rng.uniform(-0.5, 0.5, cols).astype(np.float32)
        bX = sess.allocate(align4k(X.nbytes))
        bW = sess.allocate(align4k(W.nbytes))
        bB = sess.allocate(align4k(B.nbytes))
        bY = sess.allocate(align4k(cols * 4))
        bD = sess.allocate(4096)
        write_buf(bX, X.tobytes()); write_buf(bW, W.tobytes()); write_buf(bB, B.tobytes())

        write_buf(bD, bytes(GenericLoopDesc(k_slices=K, cols=cols, iters=1)))
        dispatch(sess, hdr_buf, "libfthx_generic_silu_weighted_sum.so", [bX, bW, bB, bY, bD])
        Y = read_array(bY, np.float32, cols)
        ref = np.sum(silu(X) * W, axis=0) + B
        max_err = float(np.max(np.abs(Y - ref)))
        rmse = float(np.sqrt(np.mean((Y - ref) ** 2)))

        write_buf(bD, bytes(GenericLoopDesc(k_slices=K, cols=cols, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_generic_silu_weighted_sum.so", [bX, bW, bB, bY, bD])
        us = read_struct(bD, GenericLoopDesc).elapsed_us / iters
        total_bytes = (2 * K + 2) * cols * 4
        gbps = total_bytes / (us * 1e3)
        print(f"  generic_silu_weighted_sum K={K:2d} C={cols:5d} | {us:7.2f} us | {gbps:5.2f} GB/s | max_err={max_err:.2e} rmse={rmse:.2e}")
        assert max_err < 1.0e-4, f"Generic scf.for accuracy fail: {max_err}"
        res.append({"K": K, "cols": cols, "us": round(us, 2), "gbps": round(gbps, 2), "max_err": max_err, "rmse": rmse})
    return res


def bench_track3_fused_qwen3_decode(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK 3] Phase 5 Graph-Fused Qwen3-4B W4A16 Single-Layer Decode (10 Dispatches!)")
    print("=" * 78)
    rng = np.random.default_rng(2026)
    H, Q_dim, KV_dim, FFN = 2560, 4096, 1024, 9728
    QKV_dim = Q_dim + 2 * KV_dim  # 6144
    H_q, H_kv, D, max_seq = 32, 8, 128, 2048
    scale = float(1.0 / np.sqrt(D))

    # Weights
    w_rms1 = rng.uniform(0.8, 1.2, H).astype(np.float32)
    w_rms2 = rng.uniform(0.8, 1.2, H).astype(np.float32)
    w_qn = rng.uniform(0.8, 1.2, D).astype(np.float32)
    w_kn = rng.uniform(0.8, 1.2, D).astype(np.float32)
    Wqkv_q, Wqkv_s, Wqkv_d = pack_w4a16(rng.normal(0.0, 0.04, (QKV_dim, H)).astype(np.float32))
    Wo_q, Wo_s, Wo_d = pack_w4a16(rng.normal(0.0, 0.04, (H, Q_dim)).astype(np.float32))
    Wg_q, Wg_s, Wg_d = pack_w4a16(rng.normal(0.0, 0.04, (FFN, H)).astype(np.float32))
    Wu_q, Wu_s, Wu_d = pack_w4a16(rng.normal(0.0, 0.04, (FFN, H)).astype(np.float32))
    Wd_q, Wd_s, Wd_d = pack_w4a16(rng.normal(0.0, 0.04, (H, FFN)).astype(np.float32))
    z_qkv = np.zeros(QKV_dim, dtype=np.float32)
    z_h = np.zeros(H, dtype=np.float32)
    z_f = np.zeros(FFN, dtype=np.float32)

    x = rng.normal(0.0, 0.6, (1, H)).astype(np.float32)
    K_cache = rng.normal(0.0, 0.4, (H_kv, max_seq, D)).astype(np.float16)
    V_cache = rng.normal(0.0, 0.4, (H_kv, max_seq, D)).astype(np.float16)
    freqs = 1.0 / (1000000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))
    ang = np.arange(max_seq, dtype=np.float32)[:, None] * freqs[None, :]
    cos_t = np.cos(ang).astype(np.float32)
    sin_t = np.sin(ang).astype(np.float32)

    def alloc_put(arr):
        b = sess.allocate(align4k(arr.nbytes))
        write_buf(b, arr.tobytes())
        return b

    bx = alloc_put(x)
    brms1, brms2 = alloc_put(w_rms1), alloc_put(w_rms2)
    bqn, bkn = alloc_put(w_qn), alloc_put(w_kn)
    bcos, bsin = alloc_put(cos_t), alloc_put(sin_t)
    bKc, bVc = alloc_put(K_cache), alloc_put(V_cache)
    bWqkv_q, bWqkv_s = alloc_put(Wqkv_q), alloc_put(Wqkv_s)
    bWo_q, bWo_s = alloc_put(Wo_q), alloc_put(Wo_s)
    bWg_q, bWg_s = alloc_put(Wg_q), alloc_put(Wg_s)
    bWu_q, bWu_s = alloc_put(Wu_q), alloc_put(Wu_s)
    bWd_q, bWd_s = alloc_put(Wd_q), alloc_put(Wd_s)
    bbqkv, bbh, bbf = alloc_put(z_qkv), alloc_put(z_h), alloc_put(z_f)

    # Activations (note: qkv_out holds contiguous [Q(4096), K(1024), V(1024)]!)
    bxn = sess.allocate(align4k(H * 4))
    bqkv_raw = sess.allocate(align4k(QKV_dim * 4))
    bq_rot = sess.allocate(align4k(Q_dim * 4))
    bq_f16 = sess.allocate(align4k(Q_dim * 2))
    battn = sess.allocate(align4k(Q_dim * 4))
    bh1 = sess.allocate(align4k(H * 4))
    bh1n = sess.allocate(align4k(H * 4))
    bgate = sess.allocate(align4k(FFN * 4))
    bup = sess.allocate(align4k(FFN * 4))
    bmid = sess.allocate(align4k(FFN * 4))
    bout = sess.allocate(align4k(H * 4))
    bDesc = sess.allocate(4096)

    def dispatch_off(so_name, buf_off_pairs):
        hdr = FlagTreeDispatchHeader(
            magic=FLAGTREE_DISPATCH_MAGIC, flags=1,
            so_path=so_name.encode("utf-8"), symbol=b"flagtree_kernel_launch",
        )
        write_buf(hdr_buf, bytes(hdr))
        rc, _, _ = sess.launch([(hdr_buf, 0)] + buf_off_pairs)
        if rc != 0:
            raise RuntimeError(f"Dispatch failed for {so_name}: rc={rc}")

    def run_fused_layer(kv_len, iters=1):
        pos = kv_len - 1
        t = {}
        # 1. RMSNorm 1
        write_buf(bDesc, bytes(RowDesc(rows=1, cols=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bx, brms1, bxn, bDesc])
        t["rmsnorm1"] = read_struct(bDesc, RowDesc).elapsed_us / iters
        # 2. FUSED QKV W4A16 projection (1 dispatch instead of 3!)
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=QKV_dim, k=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias.so", [bxn, bWqkv_q, bWqkv_s, bbqkv, bqkv_raw, bDesc])
        t["qkv_fused"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        # 3. Fused QK-Norm + NeoX RoPE + KV-Cache Append (zero-copy dmabuf offsets into bqkv_raw!)
        write_buf(bDesc, bytes(QkRopeDesc(S=1, H_q=H_q, H_kv=H_kv, D=D, pos=pos, max_seq=max_seq, write_q_f16=0, iters=iters, eps=1e-6)))
        dispatch_off("libfthx_qknorm_rope_kv.so", [
            (bqkv_raw, 0), (bqkv_raw, Q_dim * 4), (bqkv_raw, (Q_dim + KV_dim) * 4),
            (bqn, 0), (bkn, 0), (bcos, 0), (bsin, 0),
            (bq_rot, 0), (bq_f16, 0), (bKc, 0), (bVc, 0), (bDesc, 0),
        ])
        t["qknorm_rope_kv"] = read_struct(bDesc, QkRopeDesc).elapsed_us / iters
        # 4. GQA FlashAttention Decode
        write_buf(bDesc, bytes(GqaDecodeDesc(H_q=H_q, H_kv=H_kv, kv_len=kv_len, max_seq=max_seq, D=D, iters=iters, scale=scale)))
        dispatch(sess, hdr_buf, "libfthx_gqa_decode_attn.so", [bq_rot, bKc, bVc, battn, bDesc])
        t["gqa_decode_attn"] = read_struct(bDesc, GqaDecodeDesc).elapsed_us / iters
        # 5. FUSED O_proj + Residual Add 1 (Compiler-Generated SSA Epilogue!)
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=H, k=Q_dim, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias_residual.so", [battn, bWo_q, bWo_s, bbh, bx, bh1, bDesc])
        t["o_proj_res1"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        # 6. RMSNorm 2
        write_buf(bDesc, bytes(RowDesc(rows=1, cols=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bh1, brms2, bh1n, bDesc])
        t["rmsnorm2"] = read_struct(bDesc, RowDesc).elapsed_us / iters
        # 7. Gate (W4A16 + Fast Base-2 SiLU)
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=FFN, k=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias_silu.so", [bh1n, bWg_q, bWg_s, bbf, bgate, bDesc])
        t["gate_silu"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        # 8. Up_proj
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=FFN, k=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias.so", [bh1n, bWu_q, bWu_s, bbf, bup, bDesc])
        t["up_proj"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        # 9. SwiGLU Mul
        write_buf(bDesc, bytes(ElemDesc(n=FFN, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_vec_mul.so", [bgate, bup, bmid, bDesc])
        t["swiglu_mul"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
        # 10. FUSED Down_proj + Residual Add 2 (Compiler-Generated SSA Epilogue!)
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=H, k=FFN, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias_residual.so", [bmid, bWd_q, bWd_s, bbh, bh1, bout, bDesc])
        t["down_proj_res2"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        return t

    # Full-layer E2E accuracy check @ L=512
    run_fused_layer(512, iters=1)
    dsp_out = read_array(bout, np.float32, H)

    xn_r = rmsnorm_ref(x, w_rms1)
    qkv_r = xn_r @ Wqkv_d.T
    q_r = qkv_r[:, :Q_dim].reshape(1, H_q, D)
    k_r = qkv_r[:, Q_dim:Q_dim + KV_dim].reshape(1, H_kv, D)
    v_r = qkv_r[:, Q_dim + KV_dim:].reshape(1, H_kv, D)
    q_rot_r = neox_rope_ref(rmsnorm_ref(q_r, w_qn), cos_t[511:512, None, :], sin_t[511:512, None, :]).reshape(H_q, D)
    k_rot_r = neox_rope_ref(rmsnorm_ref(k_r, w_kn), cos_t[511:512, None, :], sin_t[511:512, None, :]).reshape(H_kv, D)
    Kc_r, Vc_r = K_cache.copy(), V_cache.copy()
    Kc_r[:, 511, :] = k_rot_r.astype(np.float16)
    Vc_r[:, 511, :] = v_r.reshape(H_kv, D).astype(np.float16)
    attn_r = gqa_decode_ref(q_rot_r, Kc_r, Vc_r, 512, scale).reshape(1, Q_dim)
    h1_r = x + attn_r @ Wo_d.T
    h1n_r = rmsnorm_ref(h1_r, w_rms2)
    ffn_r = silu(h1n_r @ Wg_d.T) * (h1n_r @ Wu_d.T)
    ref_out = (h1_r + ffn_r @ Wd_d.T).reshape(H)

    e2e_cos = float(np.dot(dsp_out, ref_out) / (np.linalg.norm(dsp_out) * np.linalg.norm(ref_out)))
    e2e_rmse = float(np.sqrt(np.mean((dsp_out - ref_out) ** 2)))
    print(f"  [Fused E2E Accuracy @ L=512] rmse={e2e_rmse:.3e} | cosine_sim={e2e_cos:.6f}")
    assert e2e_cos > 0.9995, f"Fused E2E accuracy failed: {e2e_cos}"

    summary = {"e2e_cos": e2e_cos, "e2e_rmse": e2e_rmse, "contexts": []}
    for L in [128, 512, 1024, 2048]:
        t = run_fused_layer(L, iters=20)
        tot_us = sum(t.values())
        tot_36_ms = (tot_us * 36.0) / 1000.0
        tok_s = 1000.0 / tot_36_ms
        print(f"\n  >>> Fused Qwen3-4B W4A16 Decode @ L={L:4d}: {tot_us/1000.0:.3f} ms/L -> 36L = {tot_36_ms:.2f} ms ({tok_s:.1f} tok/s!)")
        if L == 1024:
            for k, v in t.items():
                print(f"      {k:18s}: {v:7.2f} us ({100.0*v/tot_us:4.1f}%)")
        summary["contexts"].append({
            "kv_len": L, "layer_ms": round(tot_us/1000.0, 4),
            "proj_36l_ms": round(tot_36_ms, 2), "proj_tok_s": round(tok_s, 2),
            "breakdown_us": {k: round(v, 2) for k, v in t.items()},
        })
    return summary


def bench_track4_fused_qwen3_prefill(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK 4] Phase 5 Graph-Fused Qwen3-4B W4A16 Single-Layer Prefill (S=512)")
    print("=" * 78)
    rng = np.random.default_rng(778)
    S, H, Q_dim, KV_dim, FFN = 512, 2560, 4096, 1024, 9728
    QKV_dim = Q_dim + 2 * KV_dim
    H_q, H_kv, D, max_seq = 32, 8, 128, 512
    scale = float(1.0 / np.sqrt(D))

    bX     = sess.allocate(align4k(S * H * 4))
    bXn    = sess.allocate(align4k(S * H * 4))
    bH1    = sess.allocate(align4k(S * H * 4))
    bQKV   = sess.allocate(align4k(S * QKV_dim * 4))
    bQ_rot = sess.allocate(align4k(H_q * S * D * 4))
    bQ_f16 = sess.allocate(align4k(H_q * S * D * 2))
    bK_f16 = sess.allocate(align4k(H_q * S * D * 2))
    bV_f16 = sess.allocate(align4k(H_q * S * D * 2))
    bAttn  = sess.allocate(align4k(S * Q_dim * 4))
    bGate  = sess.allocate(align4k(S * FFN * 4))
    bUp    = sess.allocate(align4k(S * FFN * 4))
    bMid   = sess.allocate(align4k(S * FFN * 4))

    bWq_max = sess.allocate(align4k(FFN * H // 2))
    bWs_max = sess.allocate(align4k(FFN * (H // 32) * 2))
    bBias   = sess.allocate(align4k(FFN * 4))
    bRms    = sess.allocate(align4k(H * 4))
    bQn     = sess.allocate(align4k(D * 4))
    bKn     = sess.allocate(align4k(D * 4))
    bCos    = sess.allocate(align4k(max_seq * (D // 2) * 4))
    bSin    = sess.allocate(align4k(max_seq * (D // 2) * 4))
    bDesc   = sess.allocate(4096)

    write_buf(bX, rng.normal(0.0, 0.5, (S, H)).astype(np.float32).tobytes())
    write_buf(bRms, np.ones(H, dtype=np.float32).tobytes())
    write_buf(bQn, np.ones(D, dtype=np.float32).tobytes())
    write_buf(bKn, np.ones(D, dtype=np.float32).tobytes())
    write_buf(bBias, np.zeros(FFN, dtype=np.float32).tobytes())
    freqs = 1.0 / (1000000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))
    ang = np.arange(max_seq, dtype=np.float32)[:, None] * freqs[None, :]
    write_buf(bCos, np.cos(ang).astype(np.float32).tobytes())
    write_buf(bSin, np.sin(ang).astype(np.float32).tobytes())
    write_buf(bK_f16, rng.normal(0.0, 0.4, (H_q, S, D)).astype(np.float16).tobytes())
    write_buf(bV_f16, rng.normal(0.0, 0.4, (H_q, S, D)).astype(np.float16).tobytes())
    Wq_u, Ws_u, _ = pack_w4a16(rng.normal(0.0, 0.04, (FFN, H)).astype(np.float32))
    write_buf(bWq_max, Wq_u.tobytes())
    write_buf(bWs_max, Ws_u.tobytes())

    iters = 3
    t = {}
    def time_quant(name, so_name, M, N, K, bx_in, by_out, bres=None):
        bufs = [bx_in, bWq_max, bWs_max, bBias, bres, by_out, bDesc] if bres is not None else [bx_in, bWq_max, bWs_max, bBias, by_out, bDesc]
        write_buf(bDesc, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so_name, bufs)
        write_buf(bDesc, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so_name, bufs)
        t[name] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters

    # 1. RMSNorm 1
    write_buf(bDesc, bytes(RowDesc(rows=S, cols=H, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bX, bRms, bXn, bDesc])
    t["rmsnorm1"] = read_struct(bDesc, RowDesc).elapsed_us / iters
    # 2. FUSED QKV Hybrid-HMX W4A16 (512 x 6144 x 2560 — 1 dispatch instead of 3!)
    time_quant("qkv_fused", "libfthx_quant_w4a16_bias.so", S, QKV_dim, H, bXn, bQKV)
    # 3. Fused QK-Norm + RoPE + KV-Cache Append
    write_buf(bDesc, bytes(QkRopeDesc(S=S, H_q=H_q, H_kv=H_kv, D=D, pos=0, max_seq=max_seq, write_q_f16=1, iters=iters, eps=1e-6)))
    dispatch(sess, hdr_buf, "libfthx_qknorm_rope_kv.so", [bQKV, bQKV, bQKV, bQn, bKn, bCos, bSin, bQ_rot, bQ_f16, bK_f16, bV_f16, bDesc])
    t["qknorm_rope_kv"] = read_struct(bDesc, QkRopeDesc).elapsed_us / iters
    # 4. Causal FlashAttention Prefill
    write_buf(bDesc, bytes(FlashAttnDesc(H=H_q, S=S, D=D, causal=1, iters=1, scale=scale)))
    dispatch(sess, hdr_buf, "libfthx_flash_attn_prefill.so", [bQ_f16, bK_f16, bV_f16, bAttn, bDesc])
    write_buf(bDesc, bytes(FlashAttnDesc(H=H_q, S=S, D=D, causal=1, iters=iters, scale=scale)))
    dispatch(sess, hdr_buf, "libfthx_flash_attn_prefill.so", [bQ_f16, bK_f16, bV_f16, bAttn, bDesc])
    t["flash_attn_causal"] = read_struct(bDesc, FlashAttnDesc).elapsed_us / iters
    # 5. FUSED O_proj + Residual Add 1
    time_quant("o_proj_res1", "libfthx_quant_w4a16_bias_residual.so", S, H, Q_dim, bAttn, bH1, bres=bX)
    # 6. RMSNorm 2
    write_buf(bDesc, bytes(RowDesc(rows=S, cols=H, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bH1, bRms, bXn, bDesc])
    t["rmsnorm2"] = read_struct(bDesc, RowDesc).elapsed_us / iters
    # 7. Gate (W4A16 + Fast Base-2 SiLU) + Up + SwiGLU Mul
    time_quant("gate_silu", "libfthx_quant_w4a16_bias_silu.so", S, FFN, H, bXn, bGate)
    time_quant("up_proj", "libfthx_quant_w4a16_bias.so", S, FFN, H, bXn, bUp)
    write_buf(bDesc, bytes(ElemDesc(n=S * FFN, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_vec_mul.so", [bGate, bUp, bMid, bDesc])
    t["swiglu_mul"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
    # 8. FUSED Down_proj (3-Chunk K-Tiled) + Residual Add 2
    time_quant("down_proj_res2", "libfthx_quant_w4a16_bias_residual.so", S, H, FFN, bMid, bX, bres=bH1)

    tot_us = sum(t.values())
    tot_ms = tot_us / 1000.0
    tot_36_ms = tot_ms * 36.0
    tok_s = S / (tot_36_ms / 1000.0)
    print(f"  >>> Fused Qwen3-4B W4A16 Prefill (S=512): {tot_ms:.3f} ms/L -> 36L TTFT = {tot_36_ms:.1f} ms ({tok_s:.1f} tok/s!)")
    for k, v in t.items():
        print(f"      {k:18s}: {v/1000.0:7.3f} ms ({100.0*v/tot_us:4.1f}%)")
    return {
        "S": S, "layer_ms": round(tot_ms, 3), "proj_36l_ttft_ms": round(tot_36_ms, 2),
        "proj_prefill_tok_s": round(tok_s, 1),
        "breakdown_ms": {k: round(v / 1000.0, 3) for k, v in t.items()},
    }


def main():
    bundle_dir = os.environ.get("FLAGTREE_BUNDLE_DIR", "/tmp/flagtree_hx_phase5_bundle")
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    rt_so = os.path.join(bundle_dir, manifest["layer1_runtime_so"])
    print(f"[Phase 5] Loaded FlagTree->FlagMega Bundle ({len(manifest['kernels'])} audited kernels, target={manifest['target']})")
    print(f"[Phase 5] Opening persistent FlagMega HexagonSession({rt_so})")

    sess = HexagonSession(rt_so, session=0)
    try:
        hdr_buf = sess.allocate(4096)
        res = {
            "bundle_schema": manifest["schema"],
            "bundle_kernels": len(manifest["kernels"]),
            "track1_phase5a_quant": bench_track1_phase5a_quant(sess, hdr_buf),
            "track2_generic_scf_loop": bench_track2_generic_scf_loop(sess, hdr_buf),
            "track3_fused_qwen3_decode": bench_track3_fused_qwen3_decode(sess, hdr_buf),
            "track4_fused_qwen3_prefill": bench_track4_fused_qwen3_prefill(sess, hdr_buf),
        }
    finally:
        sess.close()

    out_json = os.path.join(bundle_dir, "phase5_qcs8550_results.json")
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[Phase 5] ALL 4 TRACKS PASSED! Results written to {out_json}")


if __name__ == "__main__":
    main()
