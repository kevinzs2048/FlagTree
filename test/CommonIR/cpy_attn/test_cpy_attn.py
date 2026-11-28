"""CPY paged decode attention: correctness vs fp32 reference, split/merge edge cases, ticket reset,
CUDA-graph replay, and the strong C kernels on the same grid (they share the validation)."""
import pytest
import torch

import attn_common as A
import impls_attn as I

IMPLS = ["cpy", "strong", "strong2_w2", "coop_w1", "coop_w4"]
CTX = [1, 15, 16, 17, 255, 256, 257, 1000, 1024, 1025, 4096, 16384]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("G,Hkv", [(4, 8), (8, 4), (1, 8)])
@pytest.mark.parametrize("ctx", CTX)
@pytest.mark.parametrize("B,vary", [(1, False), (3, True), (16, False)])
def test_paged_decode(impl, dtype, G, Hkv, ctx, B, vary):
    if G == 1 and impl != "cpy":
        pytest.skip("strong C instantiated for G = 4, 8")
    c = A.make_case(B, ctx, Hq=Hkv * G, Hkv=Hkv, dtype=dtype, vary=vary)
    ref = A.reference(c)
    out = torch.full_like(c.q, float("nan"))
    for _ in range(3):  # repeated calls: the split ticket must reset itself
        out.fill_(float("nan"))
        I.IMPLS[impl](c, out)
        ok, err = A.check(out, ref, dtype)
        assert ok, err


@pytest.mark.parametrize("impl", IMPLS)
def test_split_config_extremes(impl, monkeypatch):
    """1-page splits (many partials, merge path) and one split per sequence (direct path)."""
    import cpy_attn
    c = A.make_case(2, 3000, dtype=torch.bfloat16, vary=True)
    ref = A.reference(c)
    for cfg in ({"target_wg": 100000, "min_pages": 1}, {"target_wg": 1, "max_pages": 64}):
        monkeypatch.setattr(cpy_attn, "CFG", {**cpy_attn.CFG, **cfg})
        monkeypatch.setattr(I, "SCFG", {**I.SCFG, **cfg})
        out = torch.full_like(c.q, float("nan"))
        I.IMPLS[impl](c, out)
        assert A.check(out, ref, torch.bfloat16)[0]


@pytest.mark.parametrize("impl", IMPLS)
def test_graph_replay(impl):
    cases = [A.make_case(3, 1000, vary=True, seed=1), A.make_case(16, 4096, seed=2), A.make_case(1, 257, seed=3)]
    outs = [torch.empty_like(c.q) for c in cases]
    for c, o in zip(cases, outs):
        I.IMPLS[impl](c, o)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c, o in zip(cases, outs):
            I.IMPLS[impl](c, o)
    for rep in range(2):
        for o in outs:
            o.fill_(float("nan"))
        if rep == 1:
            for c in cases:
                c.q.copy_(torch.randn_like(c.q))
        g.replay()
        torch.cuda.synchronize()
        for c, o in zip(cases, outs):
            assert A.check(o, A.reference(c), c.dtype)[0]
