"""Edge cases for every moe_align implementation (CPY and the C baselines):
invalid ids, non-power-of-two E and B, E < 32, odd numel, empty workgroups."""
import pytest, torch, triton
import impls, cpy_moe_align as K

IMPLS = {"cpy": K.moe_align_cpy, "cpy_1wg": K.moe_align_cpy_1wg, "cpy_mwg": K.moe_align_cpy_mwg,
         "hip_strong": impls.moe_align_hip_strong, "hip_strong2": impls.moe_align_hip_strong2,
         "hip_strong2_64": impls.moe_align_hip_strong2_64, "vllm_hip": impls.moe_align_hip}
CASES = [  # (T, E, topk, B, invalid_frac)
    (3421, 64, 6, 16, 0.0),  # odd numel, empty workgroups (the strong2 tail bug)
    (777, 256, 8, 16, 0.05),  # ids >= E mixed in
    (513, 200, 8, 24, 0.0),  # E and B not powers of two
    (300, 8, 2, 16, 0.0),  # E < 32
    (5, 256, 8, 64, 0.0),
    (40000, 256, 8, 16, 0.0),  # numel > 2^18
]


@pytest.mark.parametrize("name", list(IMPLS))
@pytest.mark.parametrize("case", CASES, ids=lambda c: "T%d-E%d-k%d-B%d-inv%g" % c)
def test_edge(name, case):
    T, E, k, B, inv = case
    if name == "vllm_hip" and E <= 64 and T * k < 1024:
        pytest.skip("vLLM uses its small-batch kernel here (not ported)")
    g = torch.Generator(device="cuda").manual_seed(T + E + B)
    ids = torch.rand(T, E, device="cuda", generator=g).topk(k, dim=1).indices.to(torch.int32)
    if inv:
        bad = torch.rand(ids.shape, device="cuda", generator=g) < inv
        ids = torch.where(bad, torch.full_like(ids, E + 3), ids)
    numel = ids.numel()
    max_pad = numel + E * (B - 1)
    o = dict(sorted_ids=torch.full((max_pad, ), impls.SENTINEL, dtype=torch.int32, device="cuda"),
             expert_ids=torch.full((triton.cdiv(max_pad, B), ), impls.SENTINEL, dtype=torch.int32, device="cuda"),
             post_pad=torch.full((1, ), impls.SENTINEL, dtype=torch.int32, device="cuda"),
             cumsum=torch.empty(E + 1, dtype=torch.int32, device="cuda"))
    IMPLS[name](ids, E, B, o["sorted_ids"], o["expert_ids"], o["post_pad"], o["cumsum"])
    torch.cuda.synchronize()
    assert impls.full_check(ids, E, B, o)
