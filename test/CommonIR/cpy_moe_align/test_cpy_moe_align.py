"""CPY moe_align_block_size on gfx1151: exactness vs an independent CPU reference,
both dispatch paths (single-WG fused, multi-WG hist+scatter), both modes."""
import os
import sys

import pytest
import torch
import triton

sys.path.insert(0, os.path.dirname(__file__))
import cpy_moe_align as K  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _seg_sort(flat, exp, B):
    out = flat.clone()
    i = 0
    while i < exp.numel():
        j = i
        while j + 1 < exp.numel() and exp[j + 1] == exp[i]:
            j += 1
        out[i * B:(j + 1) * B] = torch.sort(out[i * B:(j + 1) * B]).values
        i = j + 1
    return out


def _reference(topk_ids, E, B):
    ids = topk_ids.flatten().cpu().tolist()
    per = [[] for _ in range(E)]
    for i, e in enumerate(ids):
        per[e].append(i)
    seg, exp = [], []
    for e in range(E):
        if per[e]:
            L = triton.cdiv(len(per[e]), B) * B
            seg += per[e] + [len(ids)] * (L - len(per[e]))
            exp += [e] * (L // B)
    e = torch.tensor(exp, dtype=torch.int32)
    return len(seg), e, _seg_sort(torch.tensor(seg, dtype=torch.int32), e, B)


@pytest.mark.parametrize("path", ["1wg", "mwg"])
@pytest.mark.parametrize("B", [16, 64])
@pytest.mark.parametrize("T", [1, 3, 128, 300, 2048, 8192])
@pytest.mark.parametrize("E,topk", [(256, 8), (64, 6)])
def test_exact(path, B, T, E, topk):
    g = torch.Generator(device="cuda").manual_seed(T * 7 + B)
    topk_ids = torch.rand(T, E, device="cuda", generator=g).topk(topk, dim=1).indices.to(torch.int32)
    numel = topk_ids.numel()
    max_pad = numel + E * (B - 1)
    sorted_ids = torch.full((max_pad, ), -5, dtype=torch.int32, device="cuda")
    expert_ids = torch.full((triton.cdiv(max_pad, B), ), -5, dtype=torch.int32, device="cuda")
    post = torch.full((1, ), -5, dtype=torch.int32, device="cuda")
    fn = K.moe_align_cpy_1wg if path == "1wg" else K.moe_align_cpy_mwg
    fn(topk_ids, E, B, sorted_ids, expert_ids, post)
    torch.cuda.synchronize()
    n_ref, e_ref, s_ref = _reference(topk_ids, E, B)
    n = int(post.item())
    assert n == n_ref
    e = expert_ids[:n // B].cpu()
    assert torch.equal(e, e_ref)
    assert torch.equal(_seg_sort(sorted_ids[:n].cpu(), e, B), s_ref)
    # every slot written: tail of sorted_ids = numel, tail of expert_ids = 0
    assert torch.all(sorted_ids[n:].cpu() == numel)
    assert torch.all(expert_ids[n // B:].cpu() == 0)
