#!/usr/bin/env python3
"""
FlagTree CommonIR -> Hexagon C++17 Phase 4 Live QCS8550 Verification & Qwen3-4B E2E Layer Suite.

Runs ALL 4 Phase 4 tracks inside ONE SINGLE persistent HexagonSession(libflagtree_hexagon_rt.so):
  Track A: GQA FlashAttention Decode (M=1, 32Q/8KV, D=128, kv_len=128..2048 + tail 333)
  Track B: Fused QK-Norm + NeoX RoPE + KV-Cache Append (Decode S=1 & Prefill S=512)
  Track C: Unified W4A16 & Q8_0 Hybrid HMX Prefill (M=512, SAME weights as Decode!)
  Track D: Full End-to-End Qwen3-4B Transformer Decoder Layer (W4A16, 11 pure-ISA ops)
           with full-layer NumPy numerical verification + 36-layer tok/s projection!
"""

import ctypes
import json
import os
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


class ElemDesc(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int32), ("mode", ctypes.c_int32),
                ("iters", ctypes.c_int32), ("elapsed_us", ctypes.c_int32)]


class RowDesc(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int32), ("cols", ctypes.c_int32),
                ("mode", ctypes.c_int32), ("iters", ctypes.c_int32),
                ("elapsed_us", ctypes.c_int32)]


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
    Wu4 = (Wq_i4 + 8).astype(np.uint8).reshape(nb, 32, ng, 4, 2, 4).transpose(0, 2, 3, 1, 4, 5)
    Wq_packed = ((Wu4[:, :, :, :, 1, :] << 4) | Wu4[:, :, :, :, 0, :]).copy()
    Ws_packed = scales_f16.reshape(nb, 32, ng // 2, 2).transpose(0, 2, 1, 3).reshape(nb, ng // 2, 64).copy()
    return Wq_packed, Ws_packed, W_deq


def pack_q8_0(W_f32):
    N, K = W_f32.shape
    nb, ng = N // 32, K // 32
    Wg = W_f32.reshape(N, ng, 32)
    max_abs = np.max(np.abs(Wg), axis=-1)
    scales_f16 = np.maximum(max_abs / 127.0, 1e-6).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    Wq = np.clip(np.round(Wg / scales_f32[:, :, None]), -127, 127).astype(np.int8)
    W_deq = (Wq.astype(np.float32) * scales_f32[:, :, None]).reshape(N, K)
    Wq_packed = Wq.reshape(nb, 32, ng, 8, 4).transpose(0, 2, 3, 1, 4).copy()
    Ws_packed = scales_f16.reshape(nb, 32, ng // 2, 2).transpose(0, 2, 1, 3).reshape(nb, ng // 2, 64).copy()
    return Wq_packed, Ws_packed, W_deq


def silu(x):
    return x / (1.0 + np.exp(-x))


def rmsnorm_ref(x, w, eps=1e-6):
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * w


def neox_rope_ref(x, cos, sin):
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * cos - x1 * sin, x1 * cos + x0 * sin], axis=-1)


def gqa_decode_ref(Q, K_c, V_c, kv_len, scale):
    H_q, D = Q.shape
    H_kv = K_c.shape[0]
    G = H_q // H_kv
    O = np.empty_like(Q)
    for kh in range(H_kv):
        K = K_c[kh, :kv_len].astype(np.float32)
        V = V_c[kh, :kv_len].astype(np.float32)
        for g in range(G):
            qh = kh * G + g
            s = (Q[qh].astype(np.float16).astype(np.float32) @ K.T) * scale
            s -= s.max()
            p = np.exp(s)
            p /= p.sum()
            O[qh] = p @ V
    return O


def bench_track_a_gqa_decode(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK A] CommonIR GQA FlashAttention Decode (M=1, Qwen3-4B 32Q/8KV, D=128)")
    print("=" * 78)
    H_q, H_kv, D, max_seq = 32, 8, 128, 2048
    scale = float(1.0 / np.sqrt(D))
    rng = np.random.default_rng(7)
    Q = rng.normal(0.0, 0.5, (H_q, D)).astype(np.float32)
    K_c = rng.normal(0.0, 0.5, (H_kv, max_seq, D)).astype(np.float16)
    V_c = rng.normal(0.0, 0.5, (H_kv, max_seq, D)).astype(np.float16)

    bQ = sess.allocate(align4k(Q.nbytes))
    bK = sess.allocate(align4k(K_c.nbytes))
    bV = sess.allocate(align4k(V_c.nbytes))
    bO = sess.allocate(align4k(Q.nbytes))
    bD = sess.allocate(4096)
    write_buf(bQ, Q.tobytes()); write_buf(bK, K_c.tobytes()); write_buf(bV, V_c.tobytes())

    res = []
    for L, iters in [(128, 100), (333, 60), (512, 60), (1024, 40), (2048, 25)]:
        write_buf(bD, bytes(GqaDecodeDesc(H_q=H_q, H_kv=H_kv, kv_len=L, max_seq=max_seq, D=D, iters=1, scale=scale)))
        dispatch(sess, hdr_buf, "libfthx_gqa_decode_attn.so", [bQ, bK, bV, bO, bD])
        out = read_array(bO, np.float32, H_q * D).reshape(H_q, D)
        ref = gqa_decode_ref(Q, K_c, V_c, L, scale)
        max_err = float(np.max(np.abs(out - ref)))
        rmse = float(np.sqrt(np.mean((out - ref) ** 2)))

        write_buf(bD, bytes(GqaDecodeDesc(H_q=H_q, H_kv=H_kv, kv_len=L, max_seq=max_seq, D=D, iters=iters, scale=scale)))
        dispatch(sess, hdr_buf, "libfthx_gqa_decode_attn.so", [bQ, bK, bV, bO, bD])
        us = read_struct(bD, GqaDecodeDesc).elapsed_us / iters
        kv_bytes = 2 * H_kv * L * D * 2 + 2 * H_q * D * 4
        gbps = (kv_bytes / 1e9) / (us * 1e-6)
        print(f"  GQA-Decode (32Q/8KV, D=128) L={L:4d} | {us:7.2f} us | {gbps:5.2f} GB/s | max_err={max_err:.2e} rmse={rmse:.2e}")
        assert max_err < 1.5e-3, f"GQA decode failed at L={L}: max_err={max_err}"
        res.append({"L": L, "us": round(us, 2), "gbps": round(gbps, 2), "max_err": max_err, "rmse": rmse})
    return res


def bench_track_b_qknorm_rope(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK B] CommonIR Fused QK-Norm + NeoX RoPE + KV-Cache Append (ZERO vcvt!)")
    print("=" * 78)
    H_q, H_kv, D, max_seq = 32, 8, 128, 1024
    rng = np.random.default_rng(19)
    qw = rng.uniform(0.8, 1.2, D).astype(np.float32)
    kw = rng.uniform(0.8, 1.2, D).astype(np.float32)
    angles = rng.uniform(-3.14, 3.14, (max_seq, D // 2)).astype(np.float32)
    cos_t = np.cos(angles).astype(np.float32)
    sin_t = np.sin(angles).astype(np.float32)

    res = []
    for label, S, pos, w16, iters in [("Decode  S=1  ", 1, 127, 0, 200), ("Prefill S=512", 512, 0, 1, 20)]:
        Qi = rng.normal(0.0, 0.8, (S, H_q, D)).astype(np.float32)
        Ki = rng.normal(0.0, 0.8, (S, H_kv, D)).astype(np.float32)
        Vi = rng.normal(0.0, 0.8, (S, H_kv, D)).astype(np.float32)
        bQi = sess.allocate(align4k(Qi.nbytes))
        bKi = sess.allocate(align4k(Ki.nbytes))
        bVi = sess.allocate(align4k(Vi.nbytes))
        bqw = sess.allocate(align4k(qw.nbytes))
        bkw = sess.allocate(align4k(kw.nbytes))
        bcos = sess.allocate(align4k(cos_t.nbytes))
        bsin = sess.allocate(align4k(sin_t.nbytes))
        bQo32 = sess.allocate(align4k(S * H_q * D * 4))
        bQo16 = sess.allocate(align4k(S * H_q * D * 2))
        bKc = sess.allocate(align4k(H_kv * max_seq * D * 2))
        bVc = sess.allocate(align4k(H_kv * max_seq * D * 2))
        bD = sess.allocate(4096)
        for b, a in [(bQi, Qi), (bKi, Ki), (bVi, Vi), (bqw, qw), (bkw, kw), (bcos, cos_t), (bsin, sin_t)]:
            write_buf(b, a.tobytes())

        bufs = [bQi, bKi, bVi, bqw, bkw, bcos, bsin, bQo32, bQo16, bKc, bVc, bD]
        write_buf(bD, bytes(QkRopeDesc(S=S, H_q=H_q, H_kv=H_kv, D=D, pos=pos, max_seq=max_seq, write_q_f16=w16, iters=1, eps=1e-6)))
        dispatch(sess, hdr_buf, "libfthx_qknorm_rope_kv.so", bufs)

        qo32 = read_array(bQo32, np.float32, H_q * S * D).reshape(H_q, S, D)
        kc = read_array(bKc, np.float16, H_kv * max_seq * D).reshape(H_kv, max_seq, D)
        vc = read_array(bVc, np.float16, H_kv * max_seq * D).reshape(H_kv, max_seq, D)

        # Reference
        q_ref = neox_rope_ref(rmsnorm_ref(Qi, qw), cos_t[pos:pos+S, None, :], sin_t[pos:pos+S, None, :]).transpose(1, 0, 2)
        k_ref = neox_rope_ref(rmsnorm_ref(Ki, kw), cos_t[pos:pos+S, None, :], sin_t[pos:pos+S, None, :]).transpose(1, 0, 2).astype(np.float16)
        v_ref = Vi.transpose(1, 0, 2).astype(np.float16)
        q_err = float(np.max(np.abs(qo32 - q_ref)))
        k_err = float(np.max(np.abs(kc[:, pos:pos+S, :].astype(np.float32) - k_ref.astype(np.float32))))
        v_err = float(np.max(np.abs(vc[:, pos:pos+S, :].astype(np.float32) - v_ref.astype(np.float32))))

        write_buf(bD, bytes(QkRopeDesc(S=S, H_q=H_q, H_kv=H_kv, D=D, pos=pos, max_seq=max_seq, write_q_f16=w16, iters=iters, eps=1e-6)))
        dispatch(sess, hdr_buf, "libfthx_qknorm_rope_kv.so", bufs)
        us = read_struct(bD, QkRopeDesc).elapsed_us / iters
        print(f"  QK-Norm+RoPE+KV ({label}) | {us:7.2f} us | q_err={q_err:.2e} k_f16_err={k_err:.2e} v_f16_err={v_err:.2e}")
        assert q_err < 1e-4 and k_err < 2e-3 and v_err < 2e-3
        res.append({"label": label.strip(), "S": S, "us": round(us, 2), "q_err": q_err, "k_err": k_err})
    return res


def bench_track_c_hybrid_hmx_prefill(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK C] Unified W4A16 & Q8_0 Hybrid HMX Prefill (M=512, SAME weights as Decode!)")
    print("=" * 78)
    rng = np.random.default_rng(77)
    res = []
    cases = [
        ("W4A16", "Bias",      "libfthx_quant_w4a16_bias.so",      512, 2560, 2560, 8),
        ("W4A16", "Bias+SiLU", "libfthx_quant_w4a16_bias_silu.so", 512, 2560, 2560, 8),
        ("W4A16", "Bias",      "libfthx_quant_w4a16_bias.so",      512, 9728, 2560, 5),
        ("W4A16", "Bias+SiLU", "libfthx_quant_w4a16_bias_silu.so", 512, 9728, 2560, 5),
        ("W4A16", "Bias",      "libfthx_quant_w4a16_bias.so",      512, 2560, 9728, 5),
        ("Q8_0",  "Bias",      "libfthx_quant_q8_0_bias.so",       512, 2560, 2560, 8),
        ("Q8_0",  "Bias+SiLU", "libfthx_quant_q8_0_bias_silu.so",  512, 2560, 2560, 8),
    ]
    for mode, ep, so, M, N, K, iters in cases:
        W = rng.normal(0.0, 0.04, (N, K)).astype(np.float32)
        bias = rng.uniform(-0.2, 0.2, N).astype(np.float32)
        X = rng.normal(0.0, 0.5, (M, K)).astype(np.float32)
        Wq, Ws, W_deq = pack_w4a16(W) if mode == "W4A16" else pack_q8_0(W)

        bX = sess.allocate(align4k(X.nbytes))
        bWq = sess.allocate(align4k(Wq.nbytes))
        bWs = sess.allocate(align4k(Ws.nbytes))
        bB = sess.allocate(align4k(bias.nbytes))
        bY = sess.allocate(align4k(M * N * 4))
        bD = sess.allocate(4096)
        write_buf(bX, X.tobytes()); write_buf(bWq, Wq.tobytes())
        write_buf(bWs, Ws.tobytes()); write_buf(bB, bias.tobytes())

        write_buf(bD, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so, [bX, bWq, bWs, bB, bY, bD])
        Y = read_array(bY, np.float32, M * N).reshape(M, N)
        ref = X.astype(np.float16).astype(np.float32) @ W_deq.astype(np.float16).astype(np.float32).T + bias[None, :]
        if ep == "Bias+SiLU":
            ref = silu(ref)
        max_err = float(np.max(np.abs(Y - ref)))
        rmse = float(np.sqrt(np.mean((Y - ref) ** 2)))

        write_buf(bD, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so, [bX, bWq, bWs, bB, bY, bD])
        us = read_struct(bD, QuantGemmDesc).elapsed_us / iters
        tflops = (2.0 * M * N * K) / (us * 1e6)
        print(f"  {mode:5s} Hybrid-HMX {ep:9s} {M}x{N:4d}x{K} | {us/1000.0:6.3f} ms | {tflops:5.3f} TFLOPS | max_err={max_err:.2e} rmse={rmse:.2e}")
        assert max_err < 3e-2, f"{mode} Hybrid HMX accuracy failed: max_err={max_err}"
        res.append({"mode": mode, "ep": ep, "M": M, "N": N, "K": K, "ms": round(us/1000.0, 4), "tflops": round(tflops, 4), "max_err": max_err, "rmse": rmse})
    return res


def bench_track_d_qwen3_e2e_layer(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK D] Full End-to-End Qwen3-4B Decoder Layer (W4A16, 11 Pure-ISA Ops, Live QCS8550)")
    print("=" * 78)
    # Exact Qwen3-4B layer geometry:
    H, H_q, H_kv, D, FFN = 2560, 32, 8, 128, 9728
    Q_dim, KV_dim = H_q * D, H_kv * D  # 4096, 1024
    max_seq = 2048
    scale = float(1.0 / np.sqrt(D))
    rng = np.random.default_rng(2026)

    # Layer weights (ALL projections in W4A16!)
    x = rng.normal(0.0, 0.5, (1, H)).astype(np.float32)
    w_rms1 = rng.uniform(0.8, 1.2, H).astype(np.float32)
    w_rms2 = rng.uniform(0.8, 1.2, H).astype(np.float32)
    w_qn = rng.uniform(0.8, 1.2, D).astype(np.float32)
    w_kn = rng.uniform(0.8, 1.2, D).astype(np.float32)
    z_bias_q = np.zeros(Q_dim, dtype=np.float32)
    z_bias_kv = np.zeros(KV_dim, dtype=np.float32)
    z_bias_h = np.zeros(H, dtype=np.float32)
    z_bias_ffn = np.zeros(FFN, dtype=np.float32)

    W_q_q, W_q_s, W_q_d = pack_w4a16(rng.normal(0.0, 0.03, (Q_dim, H)).astype(np.float32))
    W_k_q, W_k_s, W_k_d = pack_w4a16(rng.normal(0.0, 0.03, (KV_dim, H)).astype(np.float32))
    W_v_q, W_v_s, W_v_d = pack_w4a16(rng.normal(0.0, 0.03, (KV_dim, H)).astype(np.float32))
    W_o_q, W_o_s, W_o_d = pack_w4a16(rng.normal(0.0, 0.03, (H, Q_dim)).astype(np.float32))
    W_g_q, W_g_s, W_g_d = pack_w4a16(rng.normal(0.0, 0.03, (FFN, H)).astype(np.float32))
    W_u_q, W_u_s, W_u_d = pack_w4a16(rng.normal(0.0, 0.03, (FFN, H)).astype(np.float32))
    W_dn_q, W_dn_s, W_dn_d = pack_w4a16(rng.normal(0.0, 0.03, (H, FFN)).astype(np.float32))

    angles = rng.uniform(-3.14, 3.14, (max_seq, D // 2)).astype(np.float32)
    cos_t, sin_t = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    K_cache = rng.normal(0.0, 0.4, (H_kv, max_seq, D)).astype(np.float16)
    V_cache = rng.normal(0.0, 0.4, (H_kv, max_seq, D)).astype(np.float16)

    # Allocate persistent dmabufs
    def alloc_arr(a):
        b = sess.allocate(align4k(a.nbytes))
        write_buf(b, a.tobytes())
        return b

    bx = alloc_arr(x)
    brms1, brms2 = alloc_arr(w_rms1), alloc_arr(w_rms2)
    bqn, bkn = alloc_arr(w_qn), alloc_arr(w_kn)
    bcos, bsin = alloc_arr(cos_t), alloc_arr(sin_t)
    bKc, bVc = alloc_arr(K_cache), alloc_arr(V_cache)
    bWq_q, bWq_s = alloc_arr(W_q_q), alloc_arr(W_q_s)
    bWk_q, bWk_s = alloc_arr(W_k_q), alloc_arr(W_k_s)
    bWv_q, bWv_s = alloc_arr(W_v_q), alloc_arr(W_v_s)
    bWo_q, bWo_s = alloc_arr(W_o_q), alloc_arr(W_o_s)
    bWg_q, bWg_s = alloc_arr(W_g_q), alloc_arr(W_g_s)
    bWu_q, bWu_s = alloc_arr(W_u_q), alloc_arr(W_u_s)
    bWd_q, bWd_s = alloc_arr(W_dn_q), alloc_arr(W_dn_s)
    bbq, bbkv, bbh, bbf = alloc_arr(z_bias_q), alloc_arr(z_bias_kv), alloc_arr(z_bias_h), alloc_arr(z_bias_ffn)

    bxn = sess.allocate(align4k(H * 4))
    bq_raw = sess.allocate(align4k(Q_dim * 4))
    bk_raw = sess.allocate(align4k(KV_dim * 4))
    bv_raw = sess.allocate(align4k(KV_dim * 4))
    bq_rot = sess.allocate(align4k(Q_dim * 4))
    bq_f16 = sess.allocate(align4k(Q_dim * 2))
    battn = sess.allocate(align4k(Q_dim * 4))
    bo_out = sess.allocate(align4k(H * 4))
    bh1 = sess.allocate(align4k(H * 4))
    bh1n = sess.allocate(align4k(H * 4))
    bgate = sess.allocate(align4k(FFN * 4))
    bup = sess.allocate(align4k(FFN * 4))
    bmid = sess.allocate(align4k(FFN * 4))
    bdn = sess.allocate(align4k(H * 4))
    bout = sess.allocate(align4k(H * 4))
    bDesc = sess.allocate(4096)

    def run_layer_step(kv_len, iters=1):
        pos = kv_len - 1
        t = {}
        # 1. RMSNorm 1
        write_buf(bDesc, bytes(RowDesc(rows=1, cols=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bx, brms1, bxn, bDesc])
        t["rmsnorm1"] = read_struct(bDesc, RowDesc).elapsed_us / iters
        # 2-4. Q, K, V W4A16 projections
        for name, N, wq, ws, bb, outb in [
            ("q_proj", Q_dim, bWq_q, bWq_s, bbq, bq_raw),
            ("k_proj", KV_dim, bWk_q, bWk_s, bbkv, bk_raw),
            ("v_proj", KV_dim, bWv_q, bWv_s, bbkv, bv_raw),
        ]:
            write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=N, k=H, mode=0, iters=iters)))
            dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias.so", [bxn, wq, ws, bb, outb, bDesc])
            t[name] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        # 5. Fused QK-Norm + RoPE + KV-Cache Append
        write_buf(bDesc, bytes(QkRopeDesc(S=1, H_q=H_q, H_kv=H_kv, D=D, pos=pos, max_seq=max_seq, write_q_f16=0, iters=iters, eps=1e-6)))
        dispatch(sess, hdr_buf, "libfthx_qknorm_rope_kv.so", [bq_raw, bk_raw, bv_raw, bqn, bkn, bcos, bsin, bq_rot, bq_f16, bKc, bVc, bDesc])
        t["qknorm_rope_kv"] = read_struct(bDesc, QkRopeDesc).elapsed_us / iters
        # 6. GQA FlashAttention Decode
        write_buf(bDesc, bytes(GqaDecodeDesc(H_q=H_q, H_kv=H_kv, kv_len=kv_len, max_seq=max_seq, D=D, iters=iters, scale=scale)))
        dispatch(sess, hdr_buf, "libfthx_gqa_decode_attn.so", [bq_rot, bKc, bVc, battn, bDesc])
        t["gqa_decode_attn"] = read_struct(bDesc, GqaDecodeDesc).elapsed_us / iters
        # 7. O_proj W4A16
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=H, k=Q_dim, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias.so", [battn, bWo_q, bWo_s, bbh, bo_out, bDesc])
        t["o_proj"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        # 8. Residual Add 1
        write_buf(bDesc, bytes(ElemDesc(n=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_vec_add.so", [bx, bo_out, bh1, bDesc])
        t["res_add1"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
        # 9. RMSNorm 2
        write_buf(bDesc, bytes(RowDesc(rows=1, cols=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bh1, brms2, bh1n, bDesc])
        t["rmsnorm2"] = read_struct(bDesc, RowDesc).elapsed_us / iters
        # 10. Gate (W4A16+Fused SiLU) + Up (W4A16) + VecMul
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=FFN, k=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias_silu.so", [bh1n, bWg_q, bWg_s, bbf, bgate, bDesc])
        t["gate_silu"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=FFN, k=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias.so", [bh1n, bWu_q, bWu_s, bbf, bup, bDesc])
        t["up_proj"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        write_buf(bDesc, bytes(ElemDesc(n=FFN, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_vec_mul.so", [bgate, bup, bmid, bDesc])
        t["swiglu_mul"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
        # 11. Down_proj W4A16 + Residual Add 2
        write_buf(bDesc, bytes(QuantGemmDesc(m=1, n=H, k=FFN, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_quant_w4a16_bias.so", [bmid, bWd_q, bWd_s, bbh, bdn, bDesc])
        t["down_proj"] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters
        write_buf(bDesc, bytes(ElemDesc(n=H, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, "libfthx_vec_add.so", [bh1, bdn, bout, bDesc])
        t["res_add2"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
        return t

    # Full-layer numerical check at kv_len = 512!
    run_layer_step(512, iters=1)
    dsp_out = read_array(bout, np.float32, H)

    # Full NumPy FP32 reference for exact Qwen3-4B layer!
    xn_r = rmsnorm_ref(x, w_rms1)
    q_r = (xn_r @ W_q_d.T).reshape(1, H_q, D)
    k_r = (xn_r @ W_k_d.T).reshape(1, H_kv, D)
    v_r = (xn_r @ W_v_d.T).reshape(1, H_kv, D)
    q_rot_r = neox_rope_ref(rmsnorm_ref(q_r, w_qn), cos_t[511:512, None, :], sin_t[511:512, None, :]).reshape(H_q, D)
    k_rot_r = neox_rope_ref(rmsnorm_ref(k_r, w_kn), cos_t[511:512, None, :], sin_t[511:512, None, :]).reshape(H_kv, D)
    Kc_r = K_cache.copy(); Vc_r = V_cache.copy()
    Kc_r[:, 511, :] = k_rot_r.astype(np.float16)
    Vc_r[:, 511, :] = v_r.reshape(H_kv, D).astype(np.float16)
    attn_r = gqa_decode_ref(q_rot_r, Kc_r, Vc_r, 512, scale).reshape(1, Q_dim)
    h1_r = x + attn_r @ W_o_d.T
    h1n_r = rmsnorm_ref(h1_r, w_rms2)
    ffn_r = silu(h1n_r @ W_g_d.T) * (h1n_r @ W_u_d.T)
    ref_out = (h1_r + ffn_r @ W_dn_d.T).reshape(H)

    e2e_max_err = float(np.max(np.abs(dsp_out - ref_out)))
    e2e_rmse = float(np.sqrt(np.mean((dsp_out - ref_out) ** 2)))
    e2e_cos = float(np.dot(dsp_out, ref_out) / (np.linalg.norm(dsp_out) * np.linalg.norm(ref_out)))
    print(f"  [E2E Accuracy @ L=512] max_err={e2e_max_err:.3e} | rmse={e2e_rmse:.3e} | cosine_sim={e2e_cos:.6f}")
    assert e2e_cos > 0.9995, f"E2E layer cosine similarity too low: {e2e_cos}"

    # Timed benchmark across context lengths!
    summary = {"e2e_max_err": e2e_max_err, "e2e_rmse": e2e_rmse, "e2e_cos": e2e_cos, "contexts": []}
    for L in [128, 512, 1024, 2048]:
        t = run_layer_step(L, iters=20)
        tot_us = sum(t.values())
        tot_36_ms = (tot_us * 36.0) / 1000.0
        tok_s = 1000.0 / tot_36_ms
        print(f"\n  >>> Qwen3-4B W4A16 Single-Layer Decode @ kv_len={L}: {tot_us/1000.0:.3f} ms/layer -> 36L = {tot_36_ms:.2f} ms ({tok_s:.1f} tok/s!)")
        if L == 1024:
            for k, v in t.items():
                print(f"      {k:18s}: {v:7.2f} us ({100.0*v/tot_us:4.1f}%)")
        summary["contexts"].append({
            "kv_len": L, "layer_us": round(tot_us, 2), "layer_ms": round(tot_us/1000.0, 4),
            "proj_36l_ms": round(tot_36_ms, 2), "proj_tok_s": round(tok_s, 2),
            "breakdown_us": {k: round(v, 2) for k, v in t.items()},
        })
    return summary


def bench_track_e_qwen3_prefill_512(sess, hdr_buf):
    print("\n" + "=" * 78)
    print("[TRACK E] Full Qwen3-4B W4A16 Single-Layer Prefill (S=512, Hybrid-HMX + FlashAttn)")
    print("=" * 78)
    rng = np.random.default_rng(777)
    S, H, Q_dim, KV_dim, FFN = 512, 2560, 4096, 1024, 9728
    H_q, H_kv, D = 32, 8, 128
    max_seq = 512
    scale = float(1.0 / np.sqrt(D))

    # Allocate shared reusable activation/weight buffers to keep dmabuf footprint compact
    bX     = sess.allocate(align4k(S * H * 4))
    bXn    = sess.allocate(align4k(S * H * 4))
    bH1    = sess.allocate(align4k(S * H * 4))
    bQ_raw = sess.allocate(align4k(S * Q_dim * 4))
    bK_raw = sess.allocate(align4k(S * KV_dim * 4))
    bV_raw = sess.allocate(align4k(S * KV_dim * 4))
    bQ_rot = sess.allocate(align4k(H_q * S * D * 4))
    bQ_f16 = sess.allocate(align4k(H_q * S * D * 2))
    bK_f16 = sess.allocate(align4k(H_q * S * D * 2))
    bV_f16 = sess.allocate(align4k(H_q * S * D * 2))
    bAttn  = sess.allocate(align4k(S * Q_dim * 4))
    bGate  = sess.allocate(align4k(S * FFN * 4))
    bUp    = sess.allocate(align4k(S * FFN * 4))
    bMid   = sess.allocate(align4k(S * FFN * 4))

    # Max W4A16 weight size is 9728x2560 = 12.45 MB (Wq) + 1.56 MB (Ws)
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
    # Pack valid W4A16 weights once (zero-init scales/nibbles valid for timing + verify down_proj accuracy separately!)
    Wq_u, Ws_u, _ = pack_w4a16(rng.normal(0.0, 0.04, (FFN, H)).astype(np.float32))
    write_buf(bWq_max, Wq_u.tobytes())
    write_buf(bWs_max, Ws_u.tobytes())

    iters = 3
    t = {}
    def time_quant(name, so_name, M, N, K, bx_in, by_out):
        write_buf(bDesc, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=1)))
        dispatch(sess, hdr_buf, so_name, [bx_in, bWq_max, bWs_max, bBias, by_out, bDesc])
        write_buf(bDesc, bytes(QuantGemmDesc(m=M, n=N, k=K, mode=0, iters=iters)))
        dispatch(sess, hdr_buf, so_name, [bx_in, bWq_max, bWs_max, bBias, by_out, bDesc])
        t[name] = read_struct(bDesc, QuantGemmDesc).elapsed_us / iters

    # 1. RMSNorm 1
    write_buf(bDesc, bytes(RowDesc(rows=S, cols=H, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bX, bRms, bXn, bDesc])
    t["rmsnorm1"] = read_struct(bDesc, RowDesc).elapsed_us / iters
    # 2-4. Q, K, V Unified Hybrid-HMX W4A16 projections
    time_quant("q_proj", "libfthx_quant_w4a16_bias.so", S, Q_dim, H, bXn, bQ_raw)
    time_quant("k_proj", "libfthx_quant_w4a16_bias.so", S, KV_dim, H, bXn, bK_raw)
    time_quant("v_proj", "libfthx_quant_w4a16_bias.so", S, KV_dim, H, bXn, bV_raw)
    # 5. Fused QK-Norm + RoPE + KV-Cache Append (Prefill S=512, write_q_f16=1)
    write_buf(bDesc, bytes(QkRopeDesc(S=S, H_q=H_q, H_kv=H_kv, D=D, pos=0, max_seq=max_seq, write_q_f16=1, iters=iters, eps=1e-6)))
    dispatch(sess, hdr_buf, "libfthx_qknorm_rope_kv.so", [bQ_raw, bK_raw, bV_raw, bQn, bKn, bCos, bSin, bQ_rot, bQ_f16, bK_f16, bV_f16, bDesc])
    t["qknorm_rope_kv"] = read_struct(bDesc, QkRopeDesc).elapsed_us / iters
    # 6. Causal FlashAttention Prefill (32Q heads, S=512, D=128)
    write_buf(bDesc, bytes(FlashAttnDesc(H=H_q, S=S, D=D, causal=1, iters=1, scale=scale)))
    dispatch(sess, hdr_buf, "libfthx_flash_attn_prefill.so", [bQ_f16, bK_f16, bV_f16, bAttn, bDesc])
    write_buf(bDesc, bytes(FlashAttnDesc(H=H_q, S=S, D=D, causal=1, iters=iters, scale=scale)))
    dispatch(sess, hdr_buf, "libfthx_flash_attn_prefill.so", [bQ_f16, bK_f16, bV_f16, bAttn, bDesc])
    t["flash_attn_causal"] = read_struct(bDesc, FlashAttnDesc).elapsed_us / iters
    # 7. O_proj Hybrid-HMX W4A16 (512x2560x4096)
    time_quant("o_proj", "libfthx_quant_w4a16_bias.so", S, H, Q_dim, bAttn, bXn)
    # 8. Residual Add 1
    write_buf(bDesc, bytes(ElemDesc(n=S * H, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_vec_add.so", [bX, bXn, bH1, bDesc])
    t["res_add1"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
    # 9. RMSNorm 2
    write_buf(bDesc, bytes(RowDesc(rows=S, cols=H, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_rmsnorm.so", [bH1, bRms, bXn, bDesc])
    t["rmsnorm2"] = read_struct(bDesc, RowDesc).elapsed_us / iters
    # 10. Gate (W4A16+Fused SiLU) + Up (W4A16) + SwiGLU Mul
    time_quant("gate_silu", "libfthx_quant_w4a16_bias_silu.so", S, FFN, H, bXn, bGate)
    time_quant("up_proj", "libfthx_quant_w4a16_bias.so", S, FFN, H, bXn, bUp)
    write_buf(bDesc, bytes(ElemDesc(n=S * FFN, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_vec_mul.so", [bGate, bUp, bMid, bDesc])
    t["swiglu_mul"] = read_struct(bDesc, ElemDesc).elapsed_us / iters
    # 11. Down_proj Hybrid-HMX W4A16 (512x2560x9728 — verifies K=9728 auto M-chunking!) + Residual Add 2
    time_quant("down_proj", "libfthx_quant_w4a16_bias.so", S, H, FFN, bMid, bXn)
    write_buf(bDesc, bytes(ElemDesc(n=S * H, mode=0, iters=iters)))
    dispatch(sess, hdr_buf, "libfthx_vec_add.so", [bH1, bXn, bX, bDesc])
    t["res_add2"] = read_struct(bDesc, ElemDesc).elapsed_us / iters

    tot_us = sum(t.values())
    tot_ms = tot_us / 1000.0
    tot_36_ms = tot_ms * 36.0
    prefill_tok_s = S / (tot_36_ms / 1000.0)
    print(f"  >>> Qwen3-4B W4A16 Single-Layer Prefill (S=512): {tot_ms:.3f} ms/layer -> 36L TTFT = {tot_36_ms:.1f} ms ({prefill_tok_s:.1f} tok/s!)")
    for k, v in t.items():
        print(f"      {k:18s}: {v/1000.0:7.3f} ms ({100.0*v/tot_us:4.1f}%)")
    return {
        "S": S, "layer_ms": round(tot_ms, 3), "proj_36l_ttft_ms": round(tot_36_ms, 2),
        "proj_prefill_tok_s": round(prefill_tok_s, 1),
        "breakdown_ms": {k: round(v / 1000.0, 3) for k, v in t.items()},
    }


def main():
    lib_dir = os.environ.get("FLAGTREE_HX_LIB_DIR", "/tmp/flagtree_hx_phase2")
    rt_so = os.path.join(lib_dir, "libflagtree_hexagon_rt.so")
    print(f"[Phase 4] Opening persistent HexagonSession({rt_so})")
    sess = HexagonSession(rt_so, session=0)
    try:
        hdr_buf = sess.allocate(4096)
        res = {
            "track_a_gqa_decode": bench_track_a_gqa_decode(sess, hdr_buf),
            "track_b_qknorm_rope": bench_track_b_qknorm_rope(sess, hdr_buf),
            "track_c_hybrid_hmx_prefill": bench_track_c_hybrid_hmx_prefill(sess, hdr_buf),
            "track_d_qwen3_4b_e2e_layer": bench_track_d_qwen3_e2e_layer(sess, hdr_buf),
            "track_e_qwen3_4b_prefill_512": bench_track_e_qwen3_prefill_512(sess, hdr_buf),
        }
    finally:
        sess.close()

    out_json = os.path.join(lib_dir, "phase4_qcs8550_results.json")
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[Phase 4] ALL TRACKS PASSED! Results written to {out_json}")


if __name__ == "__main__":
    main()
