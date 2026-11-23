"""Masked tle.gpu.copy on the GPU path (CommonIR and native TLE): non-aligned
matmul with masked global->shared and shared->global copies, and an ``other``
fill value."""
import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

@triton.jit
def mm_masked(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM); offs_n = pid_n * BN + tl.arange(0, BN); offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_buf = tle.gpu.alloc([BM, BK], dtype=tl.float16, layout=None, scope=tle.gpu.smem)
    b_buf = tle.gpu.alloc([BK, BN], dtype=tl.float16, layout=None, scope=tle.gpu.smem)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        tle.gpu.copy(a_ptr + offs_m[:, None] * sam + kk[None, :] * sak, a_buf, [BM, BK],
                     mask=(offs_m[:, None] < M) & (kk[None, :] < K))
        tle.gpu.copy(b_ptr + kk[:, None] * sbk + offs_n[None, :] * sbn, b_buf, [BK, BN],
                     mask=(kk[:, None] < K) & (offs_n[None, :] < N))
        acc += tl.dot(a_buf.load(writable=False), b_buf.load(writable=False))
    c_buf = tle.gpu.alloc([BM, BN], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    c_buf.store(acc)
    tle.gpu.copy(c_buf, c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn, [BM, BN],
                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

@triton.jit
def fill_max(x_ptr, out_ptr, n, B: tl.constexpr):
    offs = tl.arange(0, B)
    buf = tle.gpu.alloc([B], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    tle.gpu.copy(x_ptr + offs, buf, [B], mask=offs < n, other=float("-inf"))
    v = buf.load(writable=False)
    tl.store(out_ptr + offs, v)
    tl.store(out_ptr + B, tl.max(v, axis=0))


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("M, N, K", [(1000, 777, 333), (64, 64, 64), (17, 130, 70)])
def test_masked_copy_matmul(M, N, K):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    sentinel = 12345.0
    c = torch.full((M + 1, N), sentinel, device="cuda", dtype=torch.float32)
    BM = BN = 64
    mm_masked[(triton.cdiv(M, BM), triton.cdiv(N, BN))](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0),
                                                        b.stride(1), c.stride(0), c.stride(1), BM=BM, BN=BN, BK=32)
    torch.testing.assert_close(c[:M], a.float() @ b.float(), atol=5e-2, rtol=1e-2)
    # The masked shared->global copy must not write past the last row.
    assert torch.all(c[M] == sentinel)


def test_masked_copy_other_fill():
    x = torch.randn(100, device="cuda") - 50
    out = torch.empty(129, device="cuda")
    fill_max[(1, )](x, out, 100, B=128)
    expected = torch.cat([x, torch.full((28, ), float("-inf"), device="cuda")])
    assert torch.equal(out[:128], expected)
    assert out[128].item() == x.max().item()
