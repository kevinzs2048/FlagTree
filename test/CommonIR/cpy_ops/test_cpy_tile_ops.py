"""tile.* variants of topk_softmax and cumsum: same checks as the plain kernels
(float64 reference for topk_softmax, fp64 reference for cumsum), over the layout /
chunk configurations the variants support. Run in both CommonIR modes."""
import os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(__file__))
import impls_ts as TS  # noqa: E402
import impls_scan as SC  # noqa: E402
import cpy_topk_softmax_tile as TT  # noqa: E402
import cpy_cumsum_tile as CT  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("lpr,nw", [(4, 1), (8, 1), (8, 2), (16, 4)])
@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.parametrize("E", [64, 128, 256])
@pytest.mark.parametrize("T", [1, 7, 33, 1000, 4097])
@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("renorm", [False, True])
def test_topk_softmax_tile(lpr, nw, stage, E, T, k, renorm):
    torch.manual_seed(E * 7 + T)
    g = torch.randn(T, E, device="cuda")
    w, i, s = TS.outputs(T, k)
    for _ in range(2):
        TT.topk_softmax_tile(w, i, s, g, renorm, lpr=lpr, num_warps=nw, stage=stage)
    torch.cuda.synchronize()
    assert TS.check(g, k, w, i, s, renorm)


@pytest.mark.parametrize("ch,sub,nw", [(2048, 2048, 4), (4096, 2048, 4), (8192, 4096, 4)])
@pytest.mark.parametrize("shape", [(1, 1), (1, 2047), (1, 2049), (3, 151936), (2, 100003), (1, 1 << 22)])
def test_cumsum_tile(ch, sub, nw, shape):
    torch.manual_seed(sum(shape))
    x = torch.randn(*shape, device="cuda")
    for _ in range(3):  # repeated calls: the look-back status words must clean themselves up
        y = CT.cumsum_tile(x, chunk=ch, sub=sub, num_warps=nw)
        torch.cuda.synchronize()
        ok, err = SC.check(x, y)
        assert ok, err
