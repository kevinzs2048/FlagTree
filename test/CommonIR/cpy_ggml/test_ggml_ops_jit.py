"""JIT correctness of the CPY ggml-semantics kernels against gguf-py's numpy dequantization
(an implementation independent of these kernels), before AOT / llama.cpp integration."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.expanduser("~/commonir-amd/llamacpp/llama.cpp/gguf-py"))
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize
import cpy_ggml_ops as K

BLK = {QT.Q4_0: (32, 18), QT.Q8_0: (32, 34), QT.IQ4_XS: (256, 136)}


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
    err = np.abs(y.cpu().double().numpy() - ref).max() / (np.abs(ref).max() + 1e-30)
    assert err < 1e-5, err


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
    assert err < 1e-5, err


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
