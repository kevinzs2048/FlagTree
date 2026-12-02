"""Shared case generator + fp32 reference for paged decode attention (one query token per sequence).

Logical KV: per sequence, ctx tokens, Hkv heads, head dim D, stored in pages of BS tokens.
Canonical (flash / vLLM-V1) layout: k_cache, v_cache = [num_blocks, BS, Hkv, D].
vLLM v0 / ROCm custom layout (to_vllm_layout): K = [num_blocks, Hkv, D // X, BS, X] (X = 16 bytes / elt),
V = [num_blocks, Hkv, D, BS]. Layout conversion is done once, outside timing.
block_tables[b, j] = physical page of the j-th logical page of sequence b (random permutation).
Output: out[b, h, :] = softmax(scale * q[b, h] . K[b, :, h // G]) @ V[b, :, h // G], G = Hq // Hkv.
"""
import torch


class Case:
    pass


def make_case(B, ctx, Hq=32, Hkv=8, D=128, BS=16, dtype=torch.bfloat16, seed=0, vary=False, spare_blocks=7):
    g = torch.Generator(device="cuda").manual_seed(seed * 1000003 + B * 131 + ctx)
    c = Case()
    c.B, c.Hq, c.Hkv, c.D, c.BS, c.dtype = B, Hq, Hkv, D, BS, dtype
    if vary:  # ragged lengths in [1, ctx]
        sl = torch.randint(1, ctx + 1, (B, ), device="cuda", generator=g)
        sl[0] = ctx
    else:
        sl = torch.full((B, ), ctx, device="cuda")
    c.seq_lens = sl.to(torch.int32)
    c.max_seq_len = int(sl.max())
    maxblk = (c.max_seq_len + BS - 1) // BS
    nb = B * maxblk + spare_blocks
    c.num_blocks = nb
    perm = torch.randperm(nb, device="cuda", generator=g)[:B * maxblk]
    c.block_tables = perm.view(B, maxblk).to(torch.int32).contiguous()
    c.q = torch.randn(B, Hq, D, device="cuda", generator=g).to(dtype)
    c.k_cache = torch.randn(nb, BS, Hkv, D, device="cuda", generator=g).to(dtype)
    c.v_cache = torch.randn(nb, BS, Hkv, D, device="cuda", generator=g).to(dtype)
    c.scale = D**-0.5
    return c


def to_vllm_layout(c):
    if not hasattr(c, "k_vllm"):
        X = 16 // c.k_cache.element_size()
        nb, BS, Hkv, D = c.k_cache.shape
        c.k_vllm = c.k_cache.view(nb, BS, Hkv, D // X, X).permute(0, 2, 3, 1, 4).contiguous()
        c.v_vllm = c.v_cache.permute(0, 2, 3, 1).contiguous()
    return c.k_vllm, c.v_vllm


def reference(c):
    """fp32 math on the dtype-rounded inputs."""
    out = torch.empty(c.B, c.Hq, c.D, device="cuda", dtype=torch.float32)
    G = c.Hq // c.Hkv
    for b in range(c.B):
        L = int(c.seq_lens[b])
        nblk = (L + c.BS - 1) // c.BS
        pages = c.block_tables[b, :nblk].long()
        k = c.k_cache[pages].reshape(-1, c.Hkv, c.D)[:L].float()  # [L, Hkv, D]
        v = c.v_cache[pages].reshape(-1, c.Hkv, c.D)[:L].float()
        q = c.q[b].float().view(c.Hkv, G, c.D)
        s = torch.einsum("hgd,lhd->hgl", q, k) * c.scale
        p = torch.softmax(s, dim=-1)
        out[b] = torch.einsum("hgl,lhd->hgd", p, v).reshape(c.Hq, c.D)
    return out


def check(out, ref, dtype):
    """bf16 output rounding is ~2^-9 relative; allow a few ulps of the output scale."""
    err = (out.float() - ref).abs().max().item()
    tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    return err <= tol, err
