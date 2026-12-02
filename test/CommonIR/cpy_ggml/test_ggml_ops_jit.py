"""JIT correctness of the CPY ggml-semantics kernels against gguf-py's numpy dequantization
(an implementation independent of these kernels), before AOT / llama.cpp integration."""
import os, sys, zlib
import numpy as np
import pytest
import triton
import torch

if os.environ.get("GGUF_PY"):  # llama.cpp/gguf-py checkout; otherwise pip install gguf
    sys.path.insert(0, os.environ["GGUF_PY"])
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize
import cpy_ggml_ops as K

BLK = {QT.Q4_0: (32, 18), QT.Q8_0: (32, 34), QT.IQ4_XS: (256, 136)}


@pytest.fixture(autouse=True)
def _seed(request):
    """deterministic inputs whatever the test order"""
    torch.manual_seed(zlib.crc32(request.node.name.encode()))


def rand_q(qt, N, Kdim, seed):
    """Random blocks with sane fp16 scales (all other bytes uniform random)."""
    qk, bs = BLK[qt]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(N, Kdim // qk, bs), dtype=np.uint8)
    d = (rng.standard_normal((N, Kdim // qk)) * 0.02).astype(np.float16).view(np.uint8).reshape(N, Kdim // qk, 2)
    raw[:, :, 0:2] = d
    return raw.reshape(N, -1)


def launch(qt, wq, x, BN, BKB, nw=4):
    N, rowbytes = wq.shape
    qk, bs = BLK[qt]
    nblk = x.numel() // qk
    y = torch.full((N, ), float("nan"), device="cuda")
    grid = (triton_cdiv(N, BN), )
    if qt == QT.Q4_0:
        K.gemv_q4_0[grid](wq.view(torch.uint16), x, y, nblk, N, rowbytes // 2, BN=BN, BKB=BKB, num_warps=nw)
    elif qt == QT.Q8_0:
        K.gemv_q8_0[grid](wq.view(torch.uint16), x, y, nblk, N, rowbytes // 2, BN=BN, BKB=BKB, num_warps=nw)
    else:
        K.gemv_iq4_xs[grid](wq.view(torch.int32), x, y, nblk, N, rowbytes // 4, BN=BN, BKB=BKB, KV_LO=K.KV_LO,
                            KV_HI=K.KV_HI, num_warps=nw)
    return y


def triton_cdiv(a, b):
    return (a + b - 1) // b


@pytest.mark.parametrize("qt", [QT.Q4_0, QT.Q8_0, QT.IQ4_XS])
@pytest.mark.parametrize("N,Kdim", [(1, 256), (7, 512), (130, 5120), (64, 17408)])
@pytest.mark.parametrize("BN,BKB", [(1, 1), (4, 2), (8, 8)])
def test_gemv(qt, N, Kdim, BN, BKB):
    raw = rand_q(qt, N, Kdim, seed=N * 31 + Kdim)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    x = torch.randn(Kdim, device="cuda")
    ref = wf @ x.double().cpu().numpy()
    y = launch(qt, torch.from_numpy(raw).cuda(), x, BN, BKB)
    # fp32 accumulation error scales with sum |w x| (normalizing by max |ref| breaks on cancelling dots)
    err = (np.abs(y.cpu().double().numpy() - ref) / (np.abs(wf) @ np.abs(x.double().cpu().numpy()) + 1e-30)).max()
    assert err < 5e-5, err


@pytest.mark.parametrize("ncols,nrows", [(5120, 1), (256, 96), (100, 3), (4096, 7)])
@pytest.mark.parametrize("has_w,w_rows", [(False, 1), (True, 1), (True, 3)])
def test_rms_norm(ncols, nrows, has_w, w_rows):
    if w_rows > nrows:
        w_rows = 1
    x = torch.randn(nrows, ncols, device="cuda")
    wt = torch.randn(w_rows, ncols, device="cuda")
    y = torch.empty_like(x)
    eps = 1e-6
    K.rms_norm_f32[(nrows, )](x, wt, y, ncols, nrows, ncols, ncols, ncols, w_rows, eps,
                              BLOCK=max(32, 1 << (ncols - 1).bit_length()), HAS_W=has_w, num_warps=4)
    xd = x.double()
    ref = xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + eps)
    if has_w:
        ref = ref * wt.double()[torch.arange(nrows, device="cuda") % w_rows]
    assert (y.double() - ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("qt", [QT.Q4_0, QT.Q8_0, QT.IQ4_XS])
@pytest.mark.parametrize("N,Kdim", [(7, 512), (130, 5120), (17408, 256)])
@pytest.mark.parametrize("BN,BKB", [(1, 1), (2, 2), (4, 8)])
def test_gemv_glu(qt, N, Kdim, BN, BKB):
    rg, ru = rand_q(qt, N, Kdim, seed=N + Kdim), rand_q(qt, N, Kdim, seed=N + Kdim + 1)
    x = torch.randn(Kdim, device="cuda")
    xd = x.double().cpu().numpy()
    g = dequantize(rg, qt).astype(np.float64).reshape(N, Kdim) @ xd
    u = dequantize(ru, qt).astype(np.float64).reshape(N, Kdim) @ xd
    ref = g / (1 + np.exp(-g)) * u
    y = torch.full((N, ), float("nan"), device="cuda")
    wg, wu = torch.from_numpy(rg).cuda(), torch.from_numpy(ru).cuda()
    qk, _ = BLK[qt]
    nblk, grid = Kdim // qk, (triton_cdiv(N, BN), )
    if qt == QT.IQ4_XS:
        K.gemv_glu_iq4_xs[grid](wg.view(torch.int32), wu.view(torch.int32), x, y, nblk, N, wg.shape[1] // 4, BN=BN,
                                BKB=BKB, KV_LO=K.KV_LO, KV_HI=K.KV_HI, num_warps=2)
    else:
        f = K.gemv_glu_q4_0 if qt == QT.Q4_0 else K.gemv_glu_q8_0
        f[grid](wg.view(torch.uint16), wu.view(torch.uint16), x, y, nblk, N, wg.shape[1] // 2, BN=BN, BKB=BKB,
                num_warps=2)
    err = np.abs(y.cpu().double().numpy() - ref).max() / (np.abs(ref).max() + 1e-30)
    assert err < 1e-5, err


def _q8_emulate(x):
    """numpy emulation of ggml quantize_q8_1: d = amax/127, q = roundf(x/d) (half away from zero)."""
    xb = x.reshape(-1, 32).astype(np.float32)
    d = (np.abs(xb).max(1) / np.float32(127)).astype(np.float32)
    v = (xb / np.where(d > 0, d, 1)[:, None]).astype(np.float32)  # correctly rounded division, as ggml
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int32)
    return q, d


def _quant_x(x):
    Kd = x.numel()
    xq = torch.empty(Kd, dtype=torch.int8, device="cuda")
    xd = torch.empty(Kd // 32, device="cuda")
    xs = torch.empty(Kd // 32, device="cuda")
    K.quantize_x_q8[(triton_cdiv(Kd // 32, 32), )](x, xq, xd, xs, Kd, NB=32, num_warps=4)
    return xq, xd, xs


@pytest.mark.parametrize("Kdim", [256, 5120, 17408])
def test_quantize_x(Kdim):
    x = torch.randn(Kdim, device="cuda") * 3
    xq, xd, xs = _quant_x(x)
    q, d = _q8_emulate(x.cpu().numpy())
    assert np.array_equal(xd.cpu().numpy(), d)
    diff = np.abs(xq.cpu().numpy().astype(np.int32).reshape(-1, 32) - q)
    assert diff.max() == 0  # same correctly rounded division and rounding as ggml / numpy: bit-exact
    assert np.allclose(xs.cpu().numpy(), d * xq.cpu().numpy().astype(np.int32).reshape(-1, 32).sum(1), rtol=1e-6)


@pytest.mark.parametrize("N,Kdim", [(1, 256), (7, 512), (130, 5120), (64, 17408)])
@pytest.mark.parametrize("BN", [1, 2, 4])
@pytest.mark.parametrize("glu", [False, True])
def test_gemv_iq4_xs_i8(N, Kdim, BN, glu):
    """exact integer math against an emulation that uses the GPU's own x quantization."""
    qt = QT.IQ4_XS
    x = torch.randn(Kdim, device="cuda")
    xq, xd, _ = _quant_x(x)
    xqn = xq.cpu().numpy().astype(np.float64).reshape(-1, 32)
    xdeq = (xqn * xd.cpu().numpy().astype(np.float64)[:, None]).reshape(-1)  # dequantized activation
    raws = [rand_q(qt, N, Kdim, seed=N * 7 + Kdim + i) for i in range(2 if glu else 1)]
    wfs = [dequantize(r, qt).astype(np.float64).reshape(N, Kdim) for r in raws]
    dots = [wf @ xdeq for wf in wfs]
    absd = [np.abs(wf) @ np.abs(xdeq) for wf in wfs]  # fp32 accumulation error scales with sum |w x|
    ref = dots[0] / (1 + np.exp(-dots[0])) * dots[1] if glu else dots[0]
    y = torch.full((N, ), float("nan"), device="cuda")
    ws = [torch.from_numpy(r).cuda().view(torch.int32) for r in raws]
    T = dict(T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
    g = (triton_cdiv(N, BN), )
    if glu:
        K.gemv_glu_iq4_xs_i8[g](ws[0], ws[1], xq.view(torch.int32), xd, y, Kdim // 256, N, raws[0].shape[1] // 4,
                                BN=BN, num_warps=1, **T)
    else:
        K.gemv_iq4_xs_i8[g](ws[0], xq.view(torch.int32), xd, y, Kdim // 256, N, raws[0].shape[1] // 4, BN=BN,
                            num_warps=1, **T)
    yv = y.cpu().double().numpy()
    if glu:  # compare the fused output against the exact silu(g)*u, scaled by its first-order error bound
        g0, u0 = dots
        sg = 1 / (1 + np.exp(-g0))
        bound = np.abs(u0) * np.abs(sg * (1 + g0 * (1 - sg))) * absd[0] + np.abs(g0 * sg) * absd[1]
        err = (np.abs(yv - ref) / (bound + 1e-30)).max()
    else:
        err = (np.abs(yv - ref) / (absd[0] + 1e-30)).max()
    assert err < 5e-5, err


@pytest.mark.parametrize("N,Kdim", [(7, 512), (5120, 17408)])
def test_gemv_add_iq4_xs_i8(N, Kdim):
    qt = QT.IQ4_XS
    x = torch.randn(Kdim, device="cuda")
    xq, xd, _ = _quant_x(x)
    xdeq = (xq.cpu().numpy().astype(np.float64).reshape(-1, 32) * xd.cpu().numpy().astype(np.float64)[:, None]).reshape(-1)
    raw = rand_q(qt, N, Kdim, seed=3)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    bias = torch.randn(N, device="cuda")
    ref = wf @ xdeq + bias.double().cpu().numpy()
    y = torch.full((N, ), float("nan"), device="cuda")
    K.gemv_add_iq4_xs_i8[(triton_cdiv(N, 4), )](torch.from_numpy(raw).cuda().view(torch.int32), xq.view(torch.int32), xd,
                                                 bias, y, Kdim // 256, N, raw.shape[1] // 4, BN=4, num_warps=2,
                                                 T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3])
    err = (np.abs(y.cpu().double().numpy() - ref) / (np.abs(wf) @ np.abs(xdeq) + 1)).max()
    assert err < 1e-5, err


def fa_plan(n_kv, Hkv, T, target=80):
    ntile = triton_cdiv(n_kv, T)
    want = max(1, min(ntile, triton_cdiv(target, Hkv)))
    split_tok = triton_cdiv(triton_cdiv(n_kv, want), T) * T
    return split_tok, triton_cdiv(n_kv, split_tok)


def fa_launch(q, kc, vc, mask, H, Hkv, D, n_kv, T=16, target=80, nw=4):
    G = H // Hkv
    GP = 16
    split_tok, nsplit = fa_plan(n_kv, Hkv, T, target)
    out = torch.full((H, D), float("nan"), device="cuda")
    part_o = torch.empty(Hkv * nsplit * GP * D, device="cuda")
    part_ml = torch.empty(Hkv * nsplit * 2 * GP, device="cuda")
    counters = torch.zeros(Hkv, dtype=torch.int32, device="cuda")
    scale = 1.0 / D**0.5
    for _ in range(2):  # second call checks the self-reset of the tickets
        K.fa_decode_f16[(Hkv, nsplit)](q, kc, vc, mask if mask is not None else q, out, part_o, part_ml, counters, n_kv,
                                       split_tok, nsplit, D, Hkv * D, D, Hkv * D, D, scale * 1.4426950408889634, G=G,
                                       GP=GP, D=D, T=T, HAS_MASK=mask is not None, GM=triton.next_power_of_2(G), num_warps=nw)
    assert counters.abs().sum().item() == 0
    return out, nsplit


@pytest.mark.parametrize("H,Hkv", [(24, 4), (32, 4), (16, 8)])
@pytest.mark.parametrize("D", [128, 256])
@pytest.mark.parametrize("n_kv,masked_tail", [(1, 0), (17, 0), (256, 40), (1000, 0), (4096, 300), (5000, 2000)])
@pytest.mark.parametrize("target", [1, 80, 100000])
def test_fa_decode(H, Hkv, D, n_kv, masked_tail, target):
    torch.manual_seed(n_kv + D)
    q = torch.randn(H, D, device="cuda")
    kc = (torch.randn(n_kv, Hkv, D, device="cuda") * 0.5).half()
    vc = torch.randn(n_kv, Hkv, D, device="cuda").half()
    mask = torch.zeros(n_kv, device="cuda").half()
    if masked_tail:
        mask[n_kv - masked_tail:] = float("-inf")
    mask[::7] += -0.5  # some finite mask values
    out, nsplit = fa_launch(q, kc, vc, mask, H, Hkv, D, n_kv, target=target)
    G = H // Hkv
    kd, vd, qd = kc.double(), vc.double(), q.double()
    ref = torch.empty(H, D, dtype=torch.float64, device="cuda")
    for hh in range(H):
        s = (kd[:, hh // G, :] @ qd[hh]) / D**0.5 + mask.double()
        ref[hh] = torch.softmax(s, 0) @ vd[:, hh // G, :]
    err = (out.double() - ref).abs().max().item()
    assert err < 2e-3, (err, nsplit)


def _quant_rows(X):
    M, Kd = X.shape
    xq = torch.empty(M, Kd, dtype=torch.int8, device="cuda")
    xd = torch.empty(M, Kd // 32, device="cuda")
    K.quantize_rows_q8[(triton_cdiv(Kd // 32, 32), M)](X, xq, xd, Kd, Kd, Kd, NB=32, num_warps=4)
    return xq, xd


@pytest.mark.parametrize("N,Kdim,M", [(16, 256, 1), (64, 512, 17), (130, 1024, 64), (512, 5120, 128)])
@pytest.mark.parametrize("BN,BT", [(16, 16), (64, 32), (128, 64)])
def test_gemm_iq4_xs_i8(N, Kdim, M, BN, BT):
    qt = QT.IQ4_XS
    X = torch.randn(M, Kdim, device="cuda")
    xq, xd = _quant_rows(X)
    q, d = _q8_emulate(X.cpu().numpy().reshape(-1))
    assert np.array_equal(xq.cpu().numpy().astype(np.int32).reshape(-1, 32), q)
    Xdeq = (xq.cpu().numpy().astype(np.float64).reshape(M, -1, 32) * xd.cpu().numpy().astype(np.float64)[:, :, None]).reshape(M, Kdim)
    raw = rand_q(qt, N, Kdim, seed=N + M)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    ref = Xdeq @ wf.T  # [M, N]
    Y = torch.full((M, N), float("nan"), device="cuda")
    K.gemm_iq4_xs_i8[(triton_cdiv(N, BN), triton_cdiv(M, BT))](torch.from_numpy(raw).cuda().view(torch.int32), xq, xd, Y,
                                                               Kdim // 256, N, M, raw.shape[1] // 4, Kdim, N, BN=BN, BT=BT,
                                                               T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3],
                                                               num_warps=4)
    err = (np.abs(Y.cpu().double().numpy() - ref) / (np.abs(Xdeq) @ np.abs(wf).T + 1e-30)).max()
    assert err < 1e-5, err


@pytest.mark.parametrize("N,Kdim,M", [(16, 256, 1), (64, 512, 17), (130, 1024, 64), (512, 5120, 128)])
@pytest.mark.parametrize("BN,BT", [(16, 16), (64, 64), (128, 64)])
def test_gemm_iq4_xs_f16(N, Kdim, M, BN, BT):
    qt = QT.IQ4_XS
    X = torch.randn(M, Kdim, device="cuda").half()
    raw = rand_q(qt, N, Kdim, seed=N + M + 5)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    Xd = X.double().cpu().numpy()
    ref = Xd @ wf.T
    Y = torch.full((M, N), float("nan"), device="cuda")
    K.gemm_iq4_xs_f16[(triton_cdiv(N, BN), triton_cdiv(M, BT))](torch.from_numpy(raw).cuda().view(torch.int32), X, Y,
                                                                Kdim // 256, N, M, raw.shape[1] // 4, Kdim, N, BN=BN, BT=BT,
                                                                KV_LO=K.KV_LO, KV_HI=K.KV_HI, num_warps=4,
                                                                num_stages=1 if BN >= 128 else 2)
    # W is rounded to f16 before the dot: error bound ~ 2^-11 * sum |w x|
    err = (np.abs(Y.cpu().double().numpy() - ref) / (np.abs(Xd) @ np.abs(wf).T + 1e-30)).max()
    assert err < 2e-3, err


@pytest.mark.parametrize("N,Kdim,M", [(16, 256, 1), (64, 512, 17), (130, 1024, 64), (512, 5120, 128)])
@pytest.mark.parametrize("BN,BT", [(16, 16), (64, 64)])
def test_gemm_iq4_xs_f16p(N, Kdim, M, BN, BT):
    qt = QT.IQ4_XS
    X = torch.randn(M, Kdim, device="cuda").half()
    raw = rand_q(qt, N, Kdim, seed=N + M + 9)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    Xd = X.double().cpu().numpy()
    ref = Xd @ wf.T
    Y = torch.full((M, N), float("nan"), device="cuda")
    K.gemm_iq4_xs_f16p[(triton_cdiv(N, BN), triton_cdiv(M, BT))](torch.from_numpy(raw).cuda().view(torch.int32), X, Y,
                                                                 Kdim // 256, N, M, raw.shape[1] // 4, Kdim, N, BN=BN, BT=BT,
                                                                 T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3],
                                                                 num_warps=4)
    err = (np.abs(Y.cpu().double().numpy() - ref) / (np.abs(Xd) @ np.abs(wf).T + 1e-30)).max()
    assert err < 2e-3, err


@pytest.mark.parametrize("qt", [QT.Q8_0, QT.Q4_0])
@pytest.mark.parametrize("N,Kdim", [(1, 32), (7, 96), (130, 5120), (64, 17408)])
@pytest.mark.parametrize("BN", [1, 2, 4])
def test_gemv_q_i8(qt, N, Kdim, BN):
    x = torch.randn(Kdim, device="cuda")
    xq, xd, xs = _quant_x(x)
    xdeq = (xq.cpu().numpy().astype(np.float64).reshape(-1, 32) * xd.cpu().numpy().astype(np.float64)[:, None]).reshape(-1)
    raw = rand_q(qt, N, Kdim, seed=N * 3 + Kdim)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    ref = wf @ xdeq
    y = torch.full((N, ), float("nan"), device="cuda")
    w16 = torch.from_numpy(raw).cuda().view(torch.uint16)
    g = (triton_cdiv(N, BN), )
    if qt == QT.Q8_0:
        K.gemv_q8_0_i8[g](w16, xq.view(torch.int32), xd, y, Kdim // 32, N, raw.shape[1] // 2, BN=BN, num_warps=1)
    else:
        K.gemv_q4_0_i8[g](w16, xq.view(torch.int32), xd, xs, y, Kdim // 32, N, raw.shape[1] // 2, BN=BN, num_warps=1)
    err = (np.abs(y.cpu().double().numpy() - ref) / (np.abs(wf) @ np.abs(xdeq) + 1e-30)).max()
    assert err < 1e-5, err


@pytest.mark.parametrize("Hk,Hv,S,nseq", [(16, 48, 128, 1), (16, 48, 128, 3), (4, 4, 64, 2), (8, 32, 128, 1)])
@pytest.mark.parametrize("BC", [8, 32])
def test_gdn_decode(Hk, Hv, S, nseq, BC):
    torch.manual_seed(Hv + S + nseq)
    q = torch.randn(nseq, Hk, S, device="cuda") * 0.3
    k = torch.nn.functional.normalize(torch.randn(nseq, Hk, S, device="cuda"), dim=-1)
    v = torch.randn(nseq, Hv, S, device="cuda")
    gate = -torch.rand(nseq, Hv, device="cuda")  # log decay
    beta = torch.rand(nseq, Hv, device="cuda")
    s0 = torch.randn(nseq, Hv, S, S, device="cuda") * 0.1  # [seq, h, col, i] = S[i][col]
    out = torch.full((nseq, Hv, S), float("nan"), device="cuda")
    s1 = torch.full_like(s0, float("nan"))
    scale = 1.0 / S**0.5
    K.gdn_decode[(Hv, nseq, S // BC)](q, k, v, gate, beta, s0, out, s1, Hv, Hk, 1, S, Hk * S, S, Hv * S, 1, Hv,
                                      scale, S=S, BC=BC, num_warps=4)
    # reference in float64, S[i][col] = s0[..., col, i]
    Sm = s0.double().transpose(-1, -2)  # [seq, h, i, col]
    kk = k.double()[:, torch.arange(Hv, device="cuda") % Hk]
    qq = q.double()[:, torch.arange(Hv, device="cuda") % Hk]
    g = torch.exp(gate.double())[..., None]
    kv = torch.einsum("shic,shi->shc", Sm, kk)
    delta = (v.double() - g * kv) * beta.double()[..., None]
    Sn = g[..., None] * Sm + kk[..., :, None] * delta[..., None, :]
    ref_out = torch.einsum("shic,shi->shc", Sn, qq) * scale
    assert (out.double() - ref_out).abs().max().item() < 1e-4
    assert (s1.double() - Sn.transpose(-1, -2)).abs().max().item() < 1e-5


@pytest.mark.parametrize("n_kv,valid", [(256, 33), (256, 1), (512, 300), (4096, 17), (1000, 1000)])
@pytest.mark.parametrize("target", [1, 40, 100000])
def test_fa_v2_masked(n_kv, valid, target):
    """split + combine kernels; padded KV cache with -inf for unused cells (whole tiles and splits masked)."""
    H, Hkv, D, G, GM = 24, 4, 256, 6, 8
    torch.manual_seed(n_kv + valid)
    q = torch.randn(H, D, device="cuda")
    kc = (torch.randn(n_kv, Hkv, D, device="cuda") * .5).half(); vc = torch.randn(n_kv, Hkv, D, device="cuda").half()
    mask = torch.full((n_kv, ), float("-inf"), device="cuda").half(); mask[:valid] = 0
    split_tok, nsplit = fa_plan(n_kv, Hkv, 16, target)
    out = torch.full((H, D), float("nan"), device="cuda")
    po = torch.empty(Hkv * nsplit * GM * D, device="cuda"); pml = torch.empty(Hkv * nsplit * 2 * GM, device="cuda")
    K.fa_decode_f16_split[(Hkv, nsplit)](q, kc, vc, mask, out, po, pml, n_kv, split_tok, nsplit, D, Hkv * D, D, Hkv * D, D,
                                         1.4426950408889634 / D**0.5, G=G, GP=16, D=D, T=16, HAS_MASK=True, GM=GM, num_warps=4)
    if nsplit > 1:
        K.fa_combine[(Hkv * G, )](po, pml, out, nsplit, G=G, GM=GM, D=D, CH=16, num_warps=4)
    kd, vd = kc.double()[:valid], vc.double()[:valid]
    ref = torch.stack([torch.softmax(kd[:, h // G] @ q[h].double() / D**0.5, 0) @ vd[:, h // G] for h in range(H)])
    assert (out.double() - ref).abs().max().item() < 2e-3


@pytest.mark.parametrize("N,Kdim,M", [(16, 256, 1), (64, 512, 17), (130, 1024, 64), (512, 5120, 128), (300, 2048, 200)])
@pytest.mark.parametrize("BN,BT,GROUP", [(16, 16, 1), (64, 64, 8), (128, 64, 4)])
def test_gemm_iq4_xs_v4(N, Kdim, M, BN, BT, GROUP):
    qt = QT.IQ4_XS
    X = torch.randn(M, Kdim, device="cuda")
    Xp = torch.empty(M, Kdim, device="cuda", dtype=torch.float16)
    K.x_to_f16_iq4order[(triton_cdiv(Kdim, 1024), M)](X, Xp, Kdim, Kdim, BK=1024, num_warps=4)
    raw = rand_q(qt, N, Kdim, seed=N + M + 11)
    wf = dequantize(raw, qt).astype(np.float64).reshape(N, Kdim)
    Xd = X.half().double().cpu().numpy()
    ref = Xd @ wf.T
    Y = torch.full((M, N), float("nan"), device="cuda")
    grid = (triton_cdiv(N, BN) * triton_cdiv(M, BT), )
    K.gemm_iq4_xs_v4[grid](torch.from_numpy(raw).cuda().view(torch.int32), Xp, Y, Kdim // 256, N, M, raw.shape[1] // 4, N,
                           BN=BN, BT=BT, GROUP=GROUP, T0=K.KVW[0], T1=K.KVW[1], T2=K.KVW[2], T3=K.KVW[3], num_warps=4,
                           num_stages=1 if BN * BT >= 8192 else 2)
    err = (np.abs(Y.cpu().double().numpy() - ref) / (np.abs(Xd) @ np.abs(wf).T + 1e-30)).max()
    assert err < 2e-3, err


@pytest.mark.parametrize("ncols,ne01,ne02", [(1, 3, 2), (100, 7, 4), (256, 33, 24), (4096, 4, 8), (16384, 2, 2)])
@pytest.mark.parametrize("mask_kind", [None, "f16", "f32"])
@pytest.mark.parametrize("max_bias,sink", [(0.0, False), (8.0, False), (0.0, True)])
def test_soft_max(ncols, ne01, ne02, mask_kind, max_bias, sink):
    ne03 = 2
    x = torch.randn(ne03, ne02, ne01, ncols, device="cuda") * 3
    scale = 0.37
    ne12, ne13 = (1 if ne02 % 2 else 2), 1
    mask = None
    if mask_kind:
        mask = torch.randn(ne13, ne12, ne01, ncols, device="cuda") * 2
        mask[..., ::5] = float("-inf") if ncols > 1 else 0.0
        mask = mask.half() if mask_kind == "f16" else mask
    sinks = torch.randn(ne02, device="cuda") if sink else None
    n_head_log2 = 1 << (ne02.bit_length() - 1) if ne02 & (ne02 - 1) else ne02
    n_head_log2 = 1 << int(np.floor(np.log2(ne02)))
    m0 = 2.0 ** (-max_bias / n_head_log2)
    m1 = 2.0 ** (-(max_bias / 2.0) / n_head_log2)
    y = torch.full_like(x, float("nan"))
    BLOCK = max(32, 1 << (ncols - 1).bit_length())
    mk = mask if mask is not None else x
    K.soft_max_f32[(ne01 * ne02 * ne03, )](x, mk, sinks if sink else x, y, ncols, ne01, ne02, ne12, ne13, ncols,
                                           ne01 * ncols, ne12 * ne01 * ncols, scale, max_bias, m0, m1, n_head_log2,
                                           BLOCK=BLOCK, HAS_MASK=mask is not None, MASK_F16=mask_kind == "f16",
                                           HAS_SINK=sink, num_warps=min(8, max(1, BLOCK // 256)))
    xd = x.double() * scale
    if mask is not None:
        h = torch.arange(ne02, device="cuda", dtype=torch.float64)
        slope = torch.where(h < n_head_log2, m0 ** (h + 1), m1 ** (2 * (h - n_head_log2) + 1)) if max_bias > 0 else torch.ones_like(h)
        mm = mask.double()[torch.arange(ne03, device="cuda") % ne13][:, torch.arange(ne02, device="cuda") % ne12]
        xd = xd + slope[None, :, None, None] * mm
    if sink:
        s = sinks.double()[None, :, None, None].expand(ne03, ne02, ne01, 1)
        ref = torch.softmax(torch.cat([xd, s], -1), -1)[..., :ncols]
    else:
        ref = torch.softmax(xd, -1)
    assert (y.double() - ref).abs().max().item() < 1e-6


@pytest.mark.parametrize("qt", ["f32", "f16", QT.Q8_0, QT.Q4_0, QT.IQ4_XS])
@pytest.mark.parametrize("ne00,nrows,ne10,ne11", [(256, 50, 1, 1), (5120, 300, 7, 1), (1024, 20, 5, 3)])
def test_get_rows(qt, ne00, nrows, ne10, ne11):
    BLOCK = 1024
    ids = torch.randint(0, nrows, (ne11, ne10), device="cuda", dtype=torch.int32)
    dst = torch.full((ne11, ne10, ne00), float("nan"), device="cuda")
    grid = (ne10 * ne11, triton_cdiv(ne00, BLOCK))
    if qt in ("f32", "f16"):
        src = torch.randn(ne11, nrows, ne00, device="cuda")
        src = src.half() if qt == "f16" else src
        K.get_rows_f32[grid](src, ids, dst, ne00, ne10, ne11, ne00, nrows * ne00, ne11 * nrows * ne00, 1, ne10, ne10 * ne11,
                             ne00, ne10 * ne00, ne11 * ne10 * ne00, BLOCK=BLOCK, F16=qt == "f16", num_warps=4)
        ref = src.double()[torch.arange(ne11, device="cuda")[:, None], ids.long()]
    else:
        raws = [rand_q(qt, nrows, ne00, seed=s) for s in range(ne11)]
        raw = np.stack(raws)  # [ne11, nrows, bytes]
        rb = raw.shape[2]
        if qt == QT.IQ4_XS:
            srcv = torch.from_numpy(raw).cuda().view(torch.int32)
            u = rb // 4
            K.get_rows_iq4_xs[grid](srcv, ids, dst, ne00, ne10, ne11, u, nrows * u, ne11 * nrows * u, 1, ne10, ne10 * ne11,
                                    ne00, ne10 * ne00, ne11 * ne10 * ne00, BLOCK=BLOCK, KV_LO=K.KV_LO, KV_HI=K.KV_HI,
                                    num_warps=4)
        else:
            srcv = torch.from_numpy(raw).cuda().view(torch.uint16)
            u = rb // 2
            f = K.get_rows_q8_0 if qt == QT.Q8_0 else K.get_rows_q4_0
            f[grid](srcv, ids, dst, ne00, ne10, ne11, u, nrows * u, ne11 * nrows * u, 1, ne10, ne10 * ne11, ne00, ne10 * ne00,
                    ne11 * ne10 * ne00, BLOCK=BLOCK, num_warps=4)
        deq = torch.from_numpy(np.stack([dequantize(r, qt).reshape(nrows, ne00) for r in raws])).cuda().double()
        ref = deq[torch.arange(ne11, device="cuda")[:, None], ids.long()]
    assert (dst.double() - ref).abs().max().item() < 1e-6 * max(1.0, ref.abs().max().item())


@pytest.mark.parametrize("Hk,Hv,S,nseq,ntok", [(16, 48, 128, 1, 1), (16, 48, 128, 2, 5), (4, 8, 64, 1, 17), (8, 8, 128, 3, 3)])
@pytest.mark.parametrize("kda", [False, True])
@pytest.mark.parametrize("KS", [1, 3])
def test_gdn_seq(Hk, Hv, S, nseq, ntok, kda, KS):
    q = torch.randn(nseq, ntok, Hk, S, device="cuda") * 0.3
    k = torch.nn.functional.normalize(torch.randn(nseq, ntok, Hk, S, device="cuda"), dim=-1)
    v = torch.randn(nseq, ntok, Hv, S, device="cuda")
    gate = -torch.rand(nseq, ntok, Hv, S if kda else 1, device="cuda")
    beta = torch.rand(nseq, ntok, Hv, 1, device="cuda")
    s0 = torch.randn(nseq, Hv, S, S, device="cuda") * 0.1
    out = torch.full((nseq, ntok, Hv, S), float("nan"), device="cuda")
    slot_stride = nseq * Hv * S * S
    s1 = torch.full((KS, nseq, Hv, S, S), float("nan"), device="cuda")
    BC = 32
    K.gdn_seq[(Hv, nseq, S // BC)](q, k, v, gate, beta, s0, out, s1, Hv, ntok, Hk, 1, S, Hk * S, ntok * Hk * S, S, Hv * S,
                                   ntok * Hv * S, 1, Hv, ntok * Hv, S ** -0.5, slot_stride, KS, S=S, BC=BC, KDA=kda,
                                   num_warps=4)
    Sm = s0.double().transpose(-1, -2)  # [seq, h, i, col]
    hk = torch.arange(Hv, device="cuda") % Hk
    snaps = []
    for t in range(ntok):
        kk = k.double()[:, t][:, hk]; qq = q.double()[:, t][:, hk]
        g = torch.exp(gate.double()[:, t])  # [seq, h, 1 or S]
        if kda:
            Sm = Sm * g[..., :, None]
            kv = torch.einsum("shic,shi->shc", Sm, kk)
            delta = (v.double()[:, t] - kv) * beta.double()[:, t]
        else:
            kv = torch.einsum("shic,shi->shc", Sm, kk)
            delta = (v.double()[:, t] - g * kv) * beta.double()[:, t]
            Sm = g[..., None] * Sm
        Sm = Sm + kk[..., :, None] * delta[..., None, :]
        ref = torch.einsum("shic,shi->shc", Sm, qq) * S ** -0.5
        assert (out[:, t].double() - ref).abs().max().item() < 1e-4, t
        snaps.append(Sm.transpose(-1, -2))
    for sl in range(min(KS, ntok)):
        assert (s1[sl].double() - snaps[ntok - 1 - sl]).abs().max().item() < 1e-4, sl


@pytest.mark.parametrize("H,Hkv,D", [(24, 4, 256), (32, 8, 128)])
@pytest.mark.parametrize("n_q,n_kv,past", [(17, 17, 0), (128, 128, 0), (300, 812, 512), (64, 1000, 900)])
@pytest.mark.parametrize("BM,BN", [(16, 16), (64, 32)])
def test_fa_prefill(H, Hkv, D, n_q, n_kv, past, BM, BN):
    G = H // Hkv
    q = torch.randn(n_q, H, D, device="cuda")
    kc = (torch.randn(n_kv, Hkv, D, device="cuda") * .5).half(); vc = torch.randn(n_kv, Hkv, D, device="cuda").half()
    # causal mask with `past` cached tokens: query i sees kv j <= past + i; extra padding columns masked
    qi = torch.arange(n_q, device="cuda")[:, None]; kj = torch.arange(n_kv, device="cuda")[None, :]
    mask = torch.where(kj <= past + qi, 0.0, float("-inf")).half()
    out = torch.full((n_q, H, D), float("nan"), device="cuda")
    K.fa_prefill_f16[(H, triton_cdiv(n_q, BM))](q, kc, vc, mask, out, n_q, n_kv, H, G, H * D, D, Hkv * D, D, Hkv * D, D, n_kv,
                                                1.4426950408889634 / D**0.5, D=D, BM=BM, BN=BN, HAS_MASK=True, num_warps=4)
    kd, vd, qd = kc.double(), vc.double(), q.double()
    ref = torch.empty_like(qd)
    for h in range(H):
        s = qd[:, h] @ kd[:, h // G].T / D**0.5 + mask.double()
        ref[:, h] = torch.softmax(s, -1) @ vd[:, h // G]
    assert (out.double() - ref).abs().max().item() < 3e-3
