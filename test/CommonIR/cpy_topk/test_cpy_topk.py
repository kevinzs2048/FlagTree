"""CPY vocabulary top-k on gfx1151: values must equal torch.topk exactly; indices
distinct and consistent with values. Includes heavy ties (bf16, constant rows)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import cpy_topk as K  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _same(a, b):  # exact, NaN == NaN
    return torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(torch.nan_to_num(a, 0.0), torch.nan_to_num(b, 0.0))


def _check(x, k):
    v, i = K.topk_cpy(x, k)
    torch.cuda.synchronize()
    rv, _ = torch.topk(x.float(), k, dim=-1)
    assert _same(v.float(), rv)
    assert _same(x.gather(1, i).float(), v.float())
    assert all(len(set(r)) == k for r in i.cpu().tolist())
    assert i.min() >= 0 and i.max() < x.shape[1]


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_nan_inf(dtype):
    torch.manual_seed(1)
    x = torch.randn(5, 151936, device="cuda")
    x[0, ::5000] = float("nan")  # 31 NaNs, all must come first
    x[1, ::3000] = -float("nan")  # negative-signed NaNs rank like NaN in torch
    x[2, ::7] = float("inf")  # more +inf than k
    x[3] = -float("inf")
    x[3, 123] = 1.0
    x[4, :60] = float("nan")  # more NaNs than k
    _check(x.to(dtype), 50)


@pytest.mark.parametrize("k", [100, 1024, 2048])
def test_large_k(k):
    torch.manual_seed(k)
    _check(torch.randn(2, 8192, device="cuda"), k)


def test_k_limits_and_fresh_outputs():
    x = torch.randn(2, 100, device="cuda")
    with pytest.raises(RuntimeError):
        K.topk_cpy(x, 101)
    with pytest.raises(NotImplementedError):
        K.topk_cpy(torch.randn(1, 10000, device="cuda"), 4096)
    a = K.topk_cpy(x, 5)
    b = K.topk_cpy(x * 2, 5)
    assert a[0].data_ptr() != b[0].data_ptr()  # second call must not overwrite the first result
    assert torch.equal(a[0] * 2, b[0])


def test_no_cache_growth_on_new_inputs():
    n0 = len(K._cache)
    for _ in range(20):
        K.topk_cpy(torch.randn(3, 151936, device="cuda"), 50)
    assert len(K._cache) - n0 <= 1
