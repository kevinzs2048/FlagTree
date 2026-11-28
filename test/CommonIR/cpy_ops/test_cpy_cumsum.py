"""CPY cumsum (two-pass and single-pass look-back): fp64 reference, repeated
calls (look-back state must self-clean), odd sizes, negative values."""
import os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(__file__))
import impls_scan as I  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("impl", ["cpy", "cpy_lb", "strong"])
@pytest.mark.parametrize("shape", [(1, 1), (1, 1023), (2, 2049), (3, 151936), (64, 151936), (1, 5_000_001), (7, 333333)])
def test_scan(impl, shape):
    torch.manual_seed(sum(shape))
    x = torch.randn(*shape, device="cuda")
    for _ in range(3):
        y = I.IMPLS[impl](x)
        torch.cuda.synchronize()
        ok, err = I.check(x, y)
        assert ok, err


def test_lookback_in_graph_replays():
    x = torch.rand(8, 151936, device="cuda")
    ys = []
    g = torch.cuda.CUDAGraph()
    I.IMPLS["cpy_lb"](x); torch.cuda.synchronize()
    with torch.cuda.graph(g):
        ys = [I.IMPLS["cpy_lb"](x) for _ in range(5)]
    for _ in range(3):
        g.replay(); torch.cuda.synchronize()
        for y in ys:
            assert I.check(x, y)[0]
