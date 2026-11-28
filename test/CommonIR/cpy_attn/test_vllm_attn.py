import os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_common import make_case, reference, check, to_vllm_layout
import impls_vllm_attn as I

BS_ = [1, 3, 16]
CTX = [1, 15, 16, 17, 255, 256, 257, 1000, 4096, 16384]
GQA = [(32, 8), (32, 4)]
DT = [torch.bfloat16, torch.float16]


def _run(fn, B, ctx, vary, dtype, hq, hkv):
    c = make_case(B, ctx, Hq=hq, Hkv=hkv, dtype=dtype, seed=1, vary=vary)
    to_vllm_layout(c)
    out = torch.full((B, hq, c.D), float("nan"), device="cuda", dtype=dtype)
    fn(c, out)
    ok, err = check(out, reference(c), dtype)
    assert ok, err


@pytest.mark.parametrize("impl", ["vllm_rocm", "vllm_v2", "vllm_v1"])
@pytest.mark.parametrize("hq,hkv", GQA)
@pytest.mark.parametrize("dtype", DT)
@pytest.mark.parametrize("vary", [False, True])
@pytest.mark.parametrize("ctx", CTX)
@pytest.mark.parametrize("B", BS_)
def test_correct(impl, B, ctx, vary, dtype, hq, hkv):
    if impl == "vllm_v1" and ctx > I.V1_MAX_SEQ:
        pytest.skip("v1 is only used by vLLM for max_seq_len <= 8192 (logits in LDS)")
    _run(I.IMPLS[impl], B, ctx, vary, dtype, hq, hkv)


@pytest.mark.parametrize("impl", ["vllm_rocm", "vllm_v2", "vllm_v1"])
@pytest.mark.parametrize("dtype", DT)
def test_gqa1_rocm(impl, dtype):
    if impl != "vllm_rocm":
        pytest.skip()
    for B, ctx in ((3, 1000), (2, 4096)):
        _run(I.vllm_rocm, B, ctx, True, dtype, 8, 8)


@pytest.mark.parametrize("impl", ["vllm_rocm", "vllm_v2", "vllm_v1"])
@pytest.mark.parametrize("dtype", DT)
def test_cuda_graph(impl, dtype):
    fn = I.IMPLS[impl]
    cases = [make_case(B, ctx, dtype=dtype, seed=s, vary=True) for s, (B, ctx) in enumerate(((3, 1000), (16, 4096), (1, 257)))]
    outs = [torch.zeros(c.B, c.Hq, c.D, device="cuda", dtype=dtype) for c in cases]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm-up allocates scratch outside capture
        for c, o in zip(cases, outs):
            to_vllm_layout(c)
            fn(c, o)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c, o in zip(cases, outs):
            fn(c, o)
    for o in outs:
        o.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    for c, o in zip(cases, outs):
        ok, err = check(o, reference(c), dtype)
        assert ok, err
    # replay again after changing q in place: graph must read live inputs
    for c in cases:
        c.q.copy_(torch.randn_like(c.q, dtype=torch.float32).to(dtype))
    g.replay()
    torch.cuda.synchronize()
    for c, o in zip(cases, outs):
        ok, err = check(o, reference(c), dtype)
        assert ok, err
