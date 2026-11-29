"""Three-way operator comparison on gfx1151: CPY (JIT; same code as the AOT library) vs AMD Triton (FlagGems,
vLLM Triton) vs torch's native ROCm (HIP C) kernels / hipBLAS. Same harness for all: inputs rotated over enough
copies to defeat the 32 MiB MALL where the op is memory bound, HIP-graph timing, median of 3 rounds.
Every implementation's output is first compared with CPY's; rows whose outputs disagree are flagged.
Writes one JSON + prints one table line per (op, shape, impl)."""
import json, math, statistics, sys, traceback
import torch, triton
import torch.nn.functional as F

sys.path.insert(0, "/home/kevin/commonir-amd/cpy-attn/src/third")
import cpy_ggml_ops as K
import test_ggml_ops_jit as TJ
from gguf import GGMLQuantizationType as QT

import flag_gems  # noqa: F401  (GEMS_VENDOR=amd)
from flag_gems.ops.rms_norm import rms_norm as gems_rms_norm
from flag_gems.ops.softmax import softmax as gems_softmax
from flag_gems.ops.embedding import embedding as gems_embedding
from flag_gems.ops.mm import mm as gems_mm
from flag_gems.fused.rotary_embedding import apply_rotary_pos_emb as gems_rope
from flag_gems.fused.FLA.fused_recurrent import fused_recurrent_gated_delta_rule_fwd as gems_gdn_rec
from flag_gems.fused.FLA.chunk import chunk_gated_delta_rule_fwd as gems_gdn_chunk
from flag_gems.ops.attention import flash_attn_varlen_func as gems_fa
from flag_gems.fused.w4a16_gemm import w4a16_gemm as gems_w4a16
import triton_unified_attention as VU

TT = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
ROWS = []


def timeit(fn, inner=1, rounds=9, min_ms=2.0):
    """graph = fn repeated  times so one replay lasts >= min_ms; median over  replays.
    spread = (p75 - p25) / median over the rounds."""
    fn(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record(); fn(); e.record(); e.synchronize()
    rep = max(1, min(200, int(math.ceil(min_ms / max(1e-3, s.elapsed_time(e))))))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(rep):
            fn()
    g.replay(); torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); g.replay(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / (inner * rep))
    ts.sort()
    med = statistics.median(ts)
    return med, (ts[(3 * rounds) // 4] - ts[rounds // 4]) / med


def ncopies(nbytes, target=256 << 20, cap=64):
    return max(1, min(cap, -(-target // max(1, nbytes))))


def run(op, shape, impls, ref_name="CPY", tol=2e-3):
    """impls: list of (name, family, make) where make() -> (fn_over_all_copies, inner, out_of_first_copy_fn)."""
    outs, res = {}, {}
    for name, fam, make in impls:
        try:
            fn, inner, first = make()
            outs[name] = first().float()
            us, spread = timeit(fn, inner)
            res[name] = (fam, us, spread)
        except Exception as ex:
            res[name] = (fam, None, str(ex).split("\n")[0][:90])
    ref = outs.get(ref_name)
    for name, (fam, us, extra) in res.items():
        err = None
        if ref is not None and name in outs:
            o = outs[name]
            err = ((o - ref).abs().max() / (ref.abs().max() + 1e-30)).item() if o.shape == ref.shape else float("nan")
        row = dict(op=op, shape=shape, impl=name, family=fam, us=us, err=err,
                   spread=extra if us is not None else None, error=None if us is not None else extra)
        ROWS.append(row)
        flag = "" if err is None or err <= tol else "  ** OUTPUT DIFFERS **"
        if us is not None and extra > 0.05:
            flag += "  (noisy: spread > 5%)"
        if us is None:
            print(f"{op:10s} {shape:36s} {name:26s} [{fam:6s}]  n/a  ({extra})", flush=True)
        else:
            print(f"{op:10s} {shape:36s} {name:26s} [{fam:6s}] {us:10.2f} us  spread {extra * 100:4.1f}%  rel.err vs CPY "
                  f"{'-' if err is None else f'{err:.1e}'}{flag}", flush=True)


# ------------------------------------------------------------------------------------------------ RMS_NORM
def op_rms():
    for nr, nc in ((1, 5120), (24, 256), (512, 5120)):
        R = ncopies(nr * nc * 8, cap=1000)
        xs = [torch.randn(nr, nc, device="cuda") for _ in range(R)]
        ys = [torch.empty_like(x) for x in xs]
        w = torch.randn(nc, device="cuda")
        B = max(128, 1 << (nc - 1).bit_length())
        nw = min(8, max(1, B // 512))
        def cpy():
            f = lambda: [K.rms_norm_f32[(nr, )](x, w, y, nc, nr, nc, nc, nc, 1, 1e-6, BLOCK=B, HAS_W=True, num_warps=nw) for x, y in zip(xs, ys)]
            return f, R, lambda: (f(), ys[0])[1]
        def gems():
            f = lambda: [gems_rms_norm(x, [nc], w, 1e-6) for x in xs]
            return f, R, lambda: gems_rms_norm(xs[0], [nc], w, 1e-6)
        def tch():
            f = lambda: [F.rms_norm(x, [nc], w, 1e-6) for x in xs]
            return f, R, lambda: F.rms_norm(xs[0], [nc], w, 1e-6)
        run("rms_norm", f"{nr}x{nc}", [("CPY", "CPY", cpy), ("FlagGems rms_norm", "Triton", gems), ("torch F.rms_norm", "C", tch)])


# ------------------------------------------------------------------------------------------------ SOFT_MAX
def op_softmax():
    for nr, nc in ((24, 4096), (768, 4096), (12288, 512)):
        R = ncopies(nr * nc * 8, cap=1000)
        xs = [torch.randn(nr, nc, device="cuda") for _ in range(R)]
        ys = [torch.empty_like(x) for x in xs]
        B = max(32, 1 << (nc - 1).bit_length())
        nw = min(8, max(1, B // 256))
        def cpy():
            f = lambda: [K.soft_max_f32[(nr, )](x, x, x, y, nc, nr, 1, 1, 1, 0, 0, 0, 1.0, 0.0, 1.0, 1.0, 1, BLOCK=B, HAS_MASK=False,
                                                MASK_F16=False, HAS_SINK=False, num_warps=nw) for x, y in zip(xs, ys)]
            return f, R, lambda: (f(), ys[0])[1]
        def gems():
            f = lambda: [gems_softmax(x, -1) for x in xs]
            return f, R, lambda: gems_softmax(xs[0], -1)
        def tch():
            f = lambda: [torch.softmax(x, -1) for x in xs]
            return f, R, lambda: torch.softmax(xs[0], -1)
        run("soft_max", f"{nr}x{nc}", [("CPY", "CPY", cpy), ("FlagGems softmax", "Triton", gems), ("torch.softmax", "C", tch)])


# ------------------------------------------------------------------------------------------------ GET_ROWS (f32)
def op_get_rows():
    for nrows, ne00, nid in ((32000, 5120, 512), (4, 786432, 1)):
        rb = ne00 * nid * 4 * 2
        R = ncopies(rb, cap=min(1000, max(1, (6 << 30) // (nrows * ne00 * 4))))
        tabs = [torch.randn(nrows, ne00, device="cuda") for _ in range(R)]
        ids = torch.randint(0, nrows, (nid, ), device="cuda", dtype=torch.int32)
        ids64 = ids.long()
        outs = [torch.empty(nid, ne00, device="cuda") for _ in range(R)]
        def cpy():
            f = lambda: [K.get_rows_f32[(nid, triton.cdiv(ne00, 1024))](t, ids, o, ne00, nid, 1, ne00, nrows * ne00, nrows * ne00, 1, nid, nid,
                                                                      ne00, nid * ne00, nid * ne00, BLOCK=1024, F16=False, num_warps=4)
                         for t, o in zip(tabs, outs)]
            return f, R, lambda: (f(), outs[0])[1]
        def gems():
            f = lambda: [gems_embedding(t, ids64) for t in tabs]
            return f, R, lambda: gems_embedding(tabs[0], ids64)
        def tch():
            f = lambda: [F.embedding(ids64, t) for t in tabs]
            return f, R, lambda: F.embedding(ids64, tabs[0])
        run("get_rows", f"f32 {nrows}x{ne00} ids={nid}", [("CPY", "CPY", cpy), ("FlagGems embedding", "Triton", gems),
                                                          ("torch embedding", "C", tch)])


# ------------------------------------------------------------------------------------------------ ROPE (q and k)
def op_rope():
    T, Hq, Hk, D = 512, 32, 8, 128
    base = 1e6
    for interleaved in (False, True):  # NEOX (rotate halves) / NORM = GPT-J (interleaved pairs)
        mode = 0 if interleaved else 2
        R = ncopies(T * (Hq + Hk) * D * 4 * 2, cap=200)
        qs = [torch.randn(T, Hq, D, device="cuda") for _ in range(R)]
        ks = [torch.randn(T, Hk, D, device="cuda") for _ in range(R)]
        qo = [torch.empty_like(q) for q in qs]; ko = [torch.empty_like(k) for k in ks]
        pos = torch.arange(T, device="cuda", dtype=torch.int32)
        inv = base ** (-torch.arange(0, D, 2, device="cuda", dtype=torch.float64) / D)
        ang = torch.arange(T, device="cuda", dtype=torch.float64)[:, None] * inv[None, :]
        cos, sin = ang.cos().float(), ang.sin().float()
        theta_scale = base ** (-2.0 / D)
        def launch(x, y, H):
            K.rope_f32[(H * T, )](x, pos, x, y, D, H, T, D, H * D, T * H * D, D, H * D, T * H * D, D, 0, 1.0, 0.0, 1.0, 0.0, 0.0,
                                  theta_scale, 0, 0, 0, 0, MODE=mode, HAS_FF=False, P=64, num_warps=1)
        def cpy():
            f = lambda: [(launch(q, a, Hq), launch(k, b, Hk)) for q, k, a, b in zip(qs, ks, qo, ko)]
            return f, R, lambda: (f(), torch.cat([qo[0].flatten(), ko[0].flatten()]))[1]
        def gems():
            f = lambda: [gems_rope(q, k, cos, sin, pos.long(), rotary_interleaved=interleaved) for q, k in zip(qs, ks)]
            def first():
                a, b = gems_rope(qs[0], ks[0], cos, sin, pos.long(), rotary_interleaved=interleaved)
                return torch.cat([a.flatten(), b.flatten()])
            return f, R, first
        run("rope", f"{'NORM/GPT-J' if interleaved else 'NEOX'} T={T} q{Hq}+k{Hk} D={D}",
            [("CPY", "CPY", cpy), ("FlagGems apply_rotary_pos_emb", "Triton", gems)], tol=5e-4)


# ------------------------------------------------------------------------------------------------ GATED_DELTA_NET
def op_gdn():
    # q/k at HV heads (no broadcast): ggml tiles q heads over v heads (i % H), FLA interleaves (i // (HV/H)) -- with H == HV
    # both compute the same thing
    H, HV, S = 48, 48, 128
    for T in (1, 512):
        R = ncopies(HV * S * S * 4 * 2, cap=48) if T == 1 else 3
        q = torch.randn(1, T, H, S, device="cuda") * 0.3
        k = torch.nn.functional.normalize(torch.randn(1, T, H, S, device="cuda"), dim=-1)
        v = torch.randn(1, T, HV, S, device="cuda")
        g = -torch.rand(1, T, HV, device="cuda") * 0.2
        beta = torch.rand(1, T, HV, device="cuda")
        s_cpy = [torch.randn(1, HV, S, S, device="cuda") * 0.1 for _ in range(R)]  # [h, col(v), i(k)]
        s_fla = [s.transpose(-1, -2).contiguous() for s in s_cpy]  # FLA: [N, HV, K, V]
        so = [torch.empty_like(s) for s in s_cpy]
        out = torch.empty(1, T, HV, S, device="cuda")
        scale = S ** -0.5
        one = lambda a, b: K.gdn_seq[(HV, 1, S // 32)](q, k, v, g, beta, a, out, b, HV, T, H, 1, S, H * S, T * H * S, S, HV * S,
                                                         T * HV * S, 1, HV, T * HV, scale, 0, 1, S=S, BC=32, KDA=False, num_warps=4)
        def cpy():
            f = lambda: [one(a, b) for a, b in zip(s_cpy, so)]
            return f, R, lambda: (one(s_cpy[0], so[0]), out.clone())[1]
        cu = torch.tensor([0, T], device="cuda", dtype=torch.long)
        def rec():
            f = lambda: [gems_gdn_rec(q, k, v, g, beta, scale, st, inplace_final_state=False, cu_seqlens=cu) for st in s_fla]
            return f, R, lambda: gems_gdn_rec(q, k, v, g, beta, scale, s_fla[0].clone(), inplace_final_state=False,
                                              cu_seqlens=cu)[0].reshape(1, T, HV, S)
        impls = [("CPY", "CPY", cpy), ("FlagGems FLA fused_recurrent", "Triton", rec)]
        if T > 1:
            def chk():
                f = lambda: [gems_gdn_chunk(q, k, v, g, beta, scale, st, True, cu_seqlens=cu) for st in s_fla]
                def first():
                    o = gems_gdn_chunk(q, k, v, g, beta, scale, s_fla[0].clone(), True, cu_seqlens=cu)
                    o = o[1] if isinstance(o, tuple) and o[0].dim() < 4 else (o[0] if isinstance(o, tuple) else o)
                    return o.reshape(1, T, HV, S)
                return f, R, first
            impls.append(("FlagGems FLA chunk", "Triton", chk))
        run("gdn", f"T={T} H={H} HV={HV} S={S}", impls, tol=5e-3)


# ------------------------------------------------------------------------------------------------ FA decode
def op_fa_decode():
    for H, Hkv, D, n_kv in ((24, 4, 256, 2048), (24, 4, 256, 32768), (32, 8, 128, 2048), (32, 8, 128, 32768)):
        G = H // Hkv
        R = ncopies(2 * n_kv * Hkv * D * 2, cap=64)
        kcs = [(torch.randn(n_kv, Hkv, D, device="cuda") * .5).half() for _ in range(R)]
        vcs = [torch.randn(n_kv, Hkv, D, device="cuda").half() for _ in range(R)]
        q32 = torch.randn(H, D, device="cuda"); q16 = q32.half().view(1, H, D)
        out = torch.empty(H, D, device="cuda"); out16 = torch.empty(1, H, D, device="cuda", dtype=torch.float16)
        mask = torch.zeros(n_kv, device="cuda").half()
        split_tok, nsplit = TJ.fa_plan(n_kv, Hkv, 16, 40)
        GM = 1 << (G - 1).bit_length()
        po = torch.empty(Hkv * nsplit * GM * D, device="cuda"); pml = torch.empty(Hkv * nsplit * 2 * GM, device="cuda")
        scale = D ** -0.5
        def one(kc, vc):
            K.fa_decode_f16_split[(Hkv, nsplit)](q32, kc, vc, mask, out, po, pml, n_kv, split_tok, nsplit, D, Hkv * D, D, Hkv * D, D,
                                                 scale * 1.4426950408889634, G=G, GP=16, D=D, T=16, HAS_MASK=True, GM=GM, num_warps=4)
            if nsplit > 1:
                K.fa_combine[(Hkv * G, )](po, pml, out, nsplit, G=G, GM=GM, D=D, CH=16, num_warps=4)
        def cpy():
            f = lambda: [one(kc, vc) for kc, vc in zip(kcs, vcs)]
            return f, R, lambda: (one(kcs[0], vcs[0]), out.clone())[1]
        nb = n_kv // 16
        bt = torch.arange(nb, device="cuda", dtype=torch.int32).view(1, nb)
        cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32); sl = torch.tensor([n_kv], device="cuda", dtype=torch.int32)
        kps = [kc.view(nb, 16, Hkv, D) for kc in kcs]; vps = [vc.view(nb, 16, Hkv, D) for vc in vcs]
        def vllm():
            f = lambda: [VU.unified_attention(q=q16, k=kp, v=vp, out=out16, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sl, max_seqlen_k=n_kv,
                                              softmax_scale=scale, causal=True, window_size=(-1, -1), block_table=bt, softcap=0,
                                              q_descale=None, k_descale=None, v_descale=None) for kp, vp in zip(kps, vps)]
            return f, R, lambda: (VU.unified_attention(q=q16, k=kps[0], v=vps[0], out=out16, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sl,
                                                       max_seqlen_k=n_kv, softmax_scale=scale, causal=True, window_size=(-1, -1),
                                                       block_table=bt, softcap=0, q_descale=None, k_descale=None, v_descale=None),
                                  out16.view(H, D))[1]
        def gems():
            f = lambda: [gems_fa(q16, kp, vp, max_seqlen_q=1, cu_seqlens_q=cu, max_seqlen_k=n_kv, seqused_k=sl, softmax_scale=scale,
                                 causal=True, block_table=bt, out=out16) for kp, vp in zip(kps, vps)]
            return f, R, lambda: (gems_fa(q16, kps[0], vps[0], max_seqlen_q=1, cu_seqlens_q=cu, max_seqlen_k=n_kv, seqused_k=sl,
                                          softmax_scale=scale, causal=True, block_table=bt, out=out16), out16.view(H, D))[1]
        kts = [kc.permute(1, 0, 2).unsqueeze(0).contiguous() for kc in kcs]  # [1, Hkv, n_kv, D], prepared outside timing
        vts = [vc.permute(1, 0, 2).unsqueeze(0).contiguous() for vc in vcs]
        qt = q16.view(1, H, 1, D)
        def sdpa():
            f = lambda: [F.scaled_dot_product_attention(qt, kt, vt, scale=scale, enable_gqa=True) for kt, vt in zip(kts, vts)]
            return f, R, lambda: F.scaled_dot_product_attention(qt, kts[0], vts[0], scale=scale, enable_gqa=True).view(H, D)
        run("fa_decode", f"H{H}/Hkv{Hkv} D={D} n_kv={n_kv}",
            [("CPY", "CPY", cpy), ("vLLM unified_attention", "Triton", vllm), ("FlagGems flash_attn_varlen", "Triton", gems),
             ("torch SDPA (contiguous KV)", "C", sdpa)], tol=5e-3)


# ------------------------------------------------------------------------------------------------ FA prefill (causal)
def op_fa_prefill():
    for H, Hkv, D, n in ((24, 4, 256, 512), (24, 4, 256, 2048), (32, 8, 128, 2048)):
        G = H // Hkv
        q32 = torch.randn(n, H, D, device="cuda"); q16 = q32.half()
        kc = (torch.randn(n, Hkv, D, device="cuda") * .5).half(); vc = torch.randn(n, Hkv, D, device="cuda").half()
        mask = torch.where(torch.arange(n, device="cuda")[None, :] <= torch.arange(n, device="cuda")[:, None], 0.0, float("-inf")).half()
        out = torch.empty(n, H, D, device="cuda"); out16 = torch.empty(n, H, D, device="cuda", dtype=torch.float16)
        scale = D ** -0.5
        BM, BN = (32, 16) if D == 256 else (64, 32)
        def cpy():
            f = lambda: K.fa_prefill_f16[(H, triton.cdiv(n, BM))](q32, kc, vc, mask, out, n, n, H, G, H * D, D, Hkv * D, D, Hkv * D, D, n,
                                                                   scale * 1.4426950408889634, D=D, BM=BM, BN=BN, HAS_MASK=True,
                                                                   num_warps=4, num_stages=1)
            return f, 1, lambda: (f(), out.clone())[1]
        cu = torch.tensor([0, n], device="cuda", dtype=torch.int32); sl = torch.tensor([n], device="cuda", dtype=torch.int32)
        nb = n // 16
        bt = torch.arange(nb, device="cuda", dtype=torch.int32).view(1, nb)
        kp, vp = kc.view(nb, 16, Hkv, D), vc.view(nb, 16, Hkv, D)
        def vllm():
            f = lambda: VU.unified_attention(q=q16, k=kp, v=vp, out=out16, cu_seqlens_q=cu, max_seqlen_q=n, seqused_k=sl, max_seqlen_k=n,
                                             softmax_scale=scale, causal=True, window_size=(-1, -1), block_table=bt, softcap=0,
                                             q_descale=None, k_descale=None, v_descale=None)
            return f, 1, lambda: (f(), out16.clone())[1]
        def gems():
            f = lambda: gems_fa(q16, kc, vc, max_seqlen_q=n, cu_seqlens_q=cu, max_seqlen_k=n, cu_seqlens_k=cu, softmax_scale=scale,
                                causal=True, out=out16)
            return f, 1, lambda: (f(), out16.clone())[1]
        qt = q16.permute(1, 0, 2).unsqueeze(0).contiguous(); kt = kc.permute(1, 0, 2).unsqueeze(0).contiguous()
        vt = vc.permute(1, 0, 2).unsqueeze(0).contiguous()
        def sdpa():
            f = lambda: F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=scale, enable_gqa=True)
            return f, 1, lambda: f()[0].permute(1, 0, 2)
        run("fa_prefill", f"causal H{H}/Hkv{Hkv} D={D} n={n}",
            [("CPY", "CPY", cpy), ("vLLM unified_attention", "Triton", vllm), ("FlagGems flash_attn_varlen", "Triton", gems),
             ("torch SDPA", "C", sdpa)], tol=5e-3)


# ------------------------------------------------------------------------------------------------ GEMM f16 (and quantized refs)
def op_gemm():
    for M, N, Kd in ((512, 17408, 5120), (2048, 17408, 5120), (2048, 5120, 17408)):
        W = (torch.randn(N, Kd, device="cuda") * 0.02).half(); X = torch.randn(M, Kd, device="cuda").half()
        Y = torch.empty(M, N, device="cuda")
        def cpy():
            f = lambda: K.gemm_f16_tn[(triton.cdiv(N, 128) * triton.cdiv(M, 64), )](W, X, Y, N, M, Kd, N, BN=128, BT=64, BK=64, GROUP=1,
                                                                                   num_warps=8, num_stages=2, waves_per_eu=1)
            return f, 1, lambda: (f(), Y.clone())[1]
        Wt = W.t()
        def gems():
            f = lambda: gems_mm(X, Wt)
            return f, 1, lambda: f()
        def blas():
            f = lambda: torch.mm(X, Wt)
            return f, 1, lambda: f()
        run("gemm_f16", f"M={M} N={N} K={Kd}", [("CPY gemm_f16_tn", "CPY", cpy), ("FlagGems mm", "Triton", gems), ("hipBLAS torch.mm", "C", blas)],
            ref_name="CPY gemm_f16_tn", tol=5e-3)


def op_quant_ref():
    """IQ4_XS (CPY) vs the closest Triton quantized kernel that exists: FlagGems W4A16 (int4, group 128). Different formats:
    the CPY column is IQ4_XS (4.25 bit / weight), the Triton column int4 g128 (4.125 bit / weight); outputs not comparable."""
    for M, N, Kd in ((1, 17408, 5120), (1, 5120, 17408), (2048, 17408, 5120)):
        raw = torch.from_numpy(TJ.rand_q(QT.IQ4_XS, N, Kd, 1)).cuda().view(torch.int32)
        R = ncopies(raw.numel() * 4, cap=16) if M == 1 else 1
        raws = [raw.clone() for _ in range(R)]
        wq = [torch.randint(-2**31, 2**31 - 1, (N, Kd // 8), device="cuda", dtype=torch.int32) for _ in range(R)]
        ws = (torch.rand(N, Kd // 128, device="cuda") * 0.01).half()
        x16 = torch.randn(M, Kd, device="cuda").half(); x32 = x16.float()
        y = torch.empty(M, N, device="cuda")
        if M == 1:
            xq, xd, xs = TJ._quant_x(x32.view(-1))
            def cpy():
                f = lambda: [(K.quantize_x_q8[(triton.cdiv(Kd // 32, 32), )](x32, xq, xd, xs, Kd, NB=32, num_warps=4),
                              K.gemv_iq4_xs_i8[(triton.cdiv(N, 4), )](r, xq.view(torch.int32), xd, y, Kd // 256, N, raw.shape[1], BN=4,
                                                                      num_warps=2, **TT)) for r in raws]
                return f, R, lambda: (f(), y.clone())[1]
        else:
            Xp = torch.empty(M, Kd, device="cuda", dtype=torch.float16); Wf = torch.empty(N, Kd, device="cuda", dtype=torch.float16)
            def cpy():
                def f():
                    K.x_to_f16_iq4order[(triton.cdiv(Kd, 1024), M)](x32, Xp, Kd, Kd, BK=1024, num_warps=4)
                    K.dequant_iq4_xs_f16_v2[(triton.cdiv(N, 8), triton.cdiv(Kd // 256, 20))](raws[0], Wf, Kd // 256, N, raw.shape[1], BN=8, NB=20,
                                                                                         num_warps=8, **TT)
                    K.gemm_f16_tn[(triton.cdiv(N, 128) * triton.cdiv(M, 64), )](Wf, Xp, y, N, M, Kd, N, BN=128, BT=64, BK=64, GROUP=1,
                                                                               num_warps=8, num_stages=2, waves_per_eu=1)
                return f, 1, lambda: (f(), y.clone())[1]
        def gems():
            f = lambda: [gems_w4a16(x16, q, ws, 128) for q in wq]
            return f, R, lambda: gems_w4a16(x16, wq[0], ws, 128)
        run("q4_matmul", f"M={M} N={N} K={Kd} (formats differ)", [("CPY IQ4_XS", "CPY", cpy), ("FlagGems W4A16 int4 g128", "Triton", gems)],
            tol=float("inf"))


if __name__ == "__main__":
    which = sys.argv[1].split(",") if len(sys.argv) > 1 else ["rms", "softmax", "get_rows", "rope", "gdn", "fa_decode", "fa_prefill", "gemm",
                                                             "quant_ref"]
    for w in which:
        try:
            globals()["op_" + w]()
        except Exception:
            traceback.print_exc()
    json.dump(ROWS, open(sys.argv[2] if len(sys.argv) > 2 else "three_way.json", "w"), indent=1)
