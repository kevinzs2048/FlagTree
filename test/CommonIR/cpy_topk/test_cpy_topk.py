"""CPY vocabulary top-k on gfx1151: values must equal torch.topk exactly; indices
distinct and consistent with values. Includes heavy ties (bf16, constant rows)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import cpy_topk as K  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _check(x, k):
    v, i = K.topk_cpy(x, k)
    torch.cuda.synchronize()
    rv, _ = torch.topk(x.float(), k, dim=-1)
    assert torch.equal(v.float(), rv)
    assert torch.equal(x.gather(1, i).float(), v.float())
    assert all(len(set(r)) == k for r in i.cpu().tolist())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("B", [1, 3, 16])
@pytest.mark.parametrize("V", [151936, 32000, 4097, 2048])
@pytest.mark.parametrize("k", [1, 50, 64])
def test_random(dtype, B, V, k):
    torch.manual_seed(B * 7 + V + k)
    _check(torch.randn(B, V, device="cuda").to(dtype), k)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ties_and_signs(dtype):
    x = torch.zeros(4, 151936, device="cuda")
    x[1] = torch.randint(-3, 4, (151936, ), device="cuda").float()  # massive ties
    x[2] = -torch.rand(151936, device="cuda") - 1  # all negative
    x[3, ::997] = 1e30  # few huge values
    _check(x.to(dtype), 50)
