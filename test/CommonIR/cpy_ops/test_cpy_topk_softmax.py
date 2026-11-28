"""CPY topk_softmax: indices exact vs a float64 torch reference, weights within
2e-6, token_expert_indices exact, renormalize, both selection variants."""
import os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(__file__))
import impls_ts as I  # noqa: E402
import cpy_topk_softmax as K  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("packed", [0, 1])
@pytest.mark.parametrize("E", [8, 60, 64, 128, 256])
@pytest.mark.parametrize("T", [1, 7, 512, 3000])
@pytest.mark.parametrize("k", [1, 2, 8])
@pytest.mark.parametrize("renorm", [False, True])
def test_cpy(packed, E, T, k, renorm):
    if k > E:
        pytest.skip()
    old = dict(K.CFG)
    K.CFG.update(packed=packed, packed_small_T=-1 if packed == 0 else 10**9)
    try:
        torch.manual_seed(T * 3 + E + k)
        g = torch.randn(T, E, device="cuda") * 3
        w, i, s = I.outputs(T, k)
        K.topk_softmax_cpy(w, i, s, g, renorm)
        torch.cuda.synchronize()
        assert I.check(g, k, w, i, s, renorm)
    finally:
        K.CFG.clear(); K.CFG.update(old)
