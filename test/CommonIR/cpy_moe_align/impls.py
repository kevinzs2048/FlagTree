"""moe_align_block_size implementations for the single-op microbenchmark.

hip     vLLM v0.11.0 HIP kernels (moe_align_hip.hip), code object loaded via
        torch's own libamdhip64 (one HIP runtime in the process).
triton  FlagGems plain-Triton 4-stage path (TLE branch forced off).
"""
import ctypes as C
import glob
import os

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- HIP loader


class _Hip:

    def __init__(self, hsaco, names=("moe_align_block_size_kernel", "count_and_sort_expert_tokens_kernel",
                                     "empty_kernel")):
        torch.cuda.init()
        torch.empty(1, device="cuda")  # make torch create the context
        lib = glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so*"))[0]
        self.rt = C.CDLL(lib)
        self.mod = C.c_void_p()
        self._chk(self.rt.hipModuleLoad(C.byref(self.mod), hsaco.encode()), "hipModuleLoad")
        self.fn = {}
        for name in names:
            f = C.c_void_p()
            self._chk(self.rt.hipModuleGetFunction(C.byref(f), self.mod, name.encode()), name)
            self.fn[name] = f
        self.rt.hipModuleLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3

    @staticmethod
    def _chk(err, what):
        if err != 0:
            raise RuntimeError(f"{what} failed: hipError {err}")

    def launch(self, name, grid, block, shmem, args):
        holders = list(args)
        params = (C.c_void_p * len(holders))(*[C.cast(C.pointer(h), C.c_void_p) for h in holders])
        stream = torch.cuda.current_stream().cuda_stream
        self._chk(
            self.rt.hipModuleLaunchKernel(self.fn[name], grid, 1, 1, block, 1, 1, shmem, stream, params, None),
            name)


_hip = None


def hip():
    global _hip
    if _hip is None:
        _hip = _Hip(os.path.join(HERE, "moe_align_hip.hsaco"))
    return _hip


WARP = 32


def moe_align_hip(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, cumsum):
    """Same host logic as vLLM's moe_align_block_size() (large path)."""
    h = hip()
    numel = topk_ids.numel()
    padded = ((num_experts + WARP - 1) // WARP) * WARP
    assert padded < 1024
    shmem = (padded // WARP) * WARP * 4
    P = lambda t: C.c_void_p(t.data_ptr())
    h.launch("moe_align_block_size_kernel", 1, 1024, shmem, [
        P(topk_ids), P(sorted_ids), P(expert_ids), P(post_pad),
        C.c_int32(num_experts), C.c_int32(padded), C.c_int32(WARP), C.c_int32(block_size),
        C.c_size_t(numel), P(cumsum), C.c_int32(sorted_ids.numel())])
    blocks = min((numel + 255) // 256, 65535)
    h.launch("count_and_sort_expert_tokens_kernel", blocks, 256, 0, [
        P(topk_ids), P(sorted_ids), P(cumsum), C.c_size_t(numel), C.c_int32(num_experts)])


def hip_empty():
    hip().launch("empty_kernel", 1, 32, 0, [])


# ---------------------------------------------------------------- Triton (FlagGems)


def _gems():
    import importlib, sys
    importlib.import_module("flag_gems.fused.moe_align_block_size")
    M = sys.modules["flag_gems.fused.moe_align_block_size"]
    M.HAS_TLE = False  # plain Triton stages only
    return M


def moe_align_triton(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, cumsum=None):
    _gems().moe_align_block_size_triton(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad)


@triton.jit
def _triton_empty():
    pass


def triton_empty():
    _triton_empty[(1, )]()


# ---------------------------------------------------------------- shapes / checking


SENTINEL = -12345


def full_check(topk_ids, num_experts, block_size, o):
    """Whole-buffer check: segments (order-free within an expert), the sorted_ids
    tail == numel, expert_ids tail == 0, post_pad. Buffers must have been
    pre-filled with SENTINEL so a skipped write shows up."""
    n_ref, e_ref, s_ref = reference(topk_ids, num_experts, block_size)
    n, e, s = canonical(topk_ids, block_size, o["sorted_ids"], o["expert_ids"], o["post_pad"])
    numel = topk_ids.numel()
    return (n == n_ref and torch.equal(e, e_ref) and torch.equal(s, s_ref)
            and bool(torch.all(o["sorted_ids"][n:] == numel)) and bool(torch.all(o["expert_ids"][n // block_size:] == 0)))


def make_inputs(tokens, num_experts, topk, block_size, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + tokens)
    topk_ids = torch.rand(tokens, num_experts, device="cuda", generator=g).topk(topk, dim=1).indices.to(torch.int32)
    numel = topk_ids.numel()
    max_pad = numel + num_experts * (block_size - 1)
    out = dict(
        sorted_ids=torch.empty(max_pad, dtype=torch.int32, device="cuda"),
        expert_ids=torch.empty(triton.cdiv(max_pad, block_size), dtype=torch.int32, device="cuda"),
        post_pad=torch.empty(1, dtype=torch.int32, device="cuda"),
        cumsum=torch.empty(num_experts + 1, dtype=torch.int32, device="cuda"),
    )
    return topk_ids, out


def _seg_sort(flat, exp, block_size):
    """Sort token slots inside each expert segment (consecutive blocks with the
    same expert id); the order of tokens within an expert is unspecified."""
    out = flat.clone()
    nb = exp.numel()
    i = 0
    while i < nb:
        j = i
        while j + 1 < nb and exp[j + 1] == exp[i]:
            j += 1
        a, b = i * block_size, (j + 1) * block_size
        out[a:b] = torch.sort(out[a:b]).values
        i = j + 1
    return out


def canonical(topk_ids, block_size, sorted_ids, expert_ids, post_pad):
    n = int(post_pad.item())
    e = expert_ids[:n // block_size].cpu()
    return n, e, _seg_sort(sorted_ids[:n].cpu(), e, block_size)


def reference(topk_ids, num_experts, block_size):
    """Independent CPU reference (exact)."""
    ids = topk_ids.flatten().cpu().tolist()
    numel = len(ids)
    per = [[] for _ in range(num_experts)]
    for i, e in enumerate(ids):
        if 0 <= e < num_experts:  # ids >= num_experts are skipped
            per[e].append(i)
    seg, exp = [], []
    for e in range(num_experts):
        if not per[e]:
            continue
        L = triton.cdiv(len(per[e]), block_size) * block_size
        seg += per[e] + [numel] * (L - len(per[e]))
        exp += [e] * (L // block_size)
    e = torch.tensor(exp, dtype=torch.int32)
    return len(seg), e, _seg_sort(torch.tensor(seg, dtype=torch.int32), e, block_size)


# ---------------------------------------------------------------- FlagGems TLE (LDS atomics, grid barrier)


class _NoFallback:

    def __getitem__(self, grid):
        raise RuntimeError("TLE path fell back to the plain Triton stages")


def moe_align_tle(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, cumsum=None):
    M = _gems()
    import triton.experimental.tle.language as tle
    import triton.experimental.tle.language.gpu as tleg
    M.tle, M.tleg = tle, tleg  # FlagGems skips the import when the vendor has tle_enabled=False
    M.HAS_TLE = True
    saved = M.moe_align_block_size_stage1
    M.moe_align_block_size_stage1 = _NoFallback()
    try:
        M.moe_align_block_size_triton(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad)
    finally:
        M.moe_align_block_size_stage1 = saved
        M.HAS_TLE = False


# ---------------------------------------------------------------- strong HIP C (same algorithm as CPY)

_strong = None
_strong_hist = {}


def strong():
    global _strong
    if _strong is None:
        _strong = _Hip(os.path.join(HERE, "moe_align_strong.hsaco"), ("strong_fused", "strong_hist", "strong_scatter", "strong2_fused",
                                                                    "strong2_hist", "strong2_scatter"))
    return _strong


def moe_align_hip_strong(topk_ids, num_experts, block_size, sorted_ids, expert_ids, post_pad, cumsum=None,
                         min_numel=2048, tokens_per_wg=512, max_wg=40, ver=""):
    assert num_experts <= 256
    h = strong()
    numel = topk_ids.numel()
    P = lambda t: C.c_void_p(t.data_ptr())
    I = C.c_int32
    if numel < min_numel:
        h.launch(f"strong{ver}_fused", 1, 1024, 0, [P(topk_ids), P(sorted_ids), P(expert_ids), P(post_pad), I(numel),
                                              I(num_experts), I(block_size), I(sorted_ids.numel()),
                                              I(expert_ids.numel())])
        return
    nwg = max(2, min(max_wg, triton.cdiv(numel, tokens_per_wg)))
    assert nwg <= 64  # strong2_scatter keeps one hist column of <= 64 entries in registers
    chunk = triton.cdiv(triton.cdiv(numel, nwg), 512) * 512
    hist = _strong_hist.get(nwg)
    if hist is None:
        hist = _strong_hist[nwg] = torch.empty(nwg * 256, dtype=torch.int32, device="cuda")
    h.launch(f"strong{ver}_hist", nwg, 256, 0, [P(topk_ids), P(sorted_ids), P(hist), I(numel), I(num_experts),
                                          I(sorted_ids.numel()), I(chunk)])
    h.launch(f"strong{ver}_scatter", nwg, 256, 0, [P(topk_ids), P(sorted_ids), P(expert_ids), P(post_pad), P(hist),
                                             I(numel), I(num_experts), I(block_size), I(expert_ids.numel()),
                                             I(chunk)])


def moe_align_hip_strong2(*a, **k):
    moe_align_hip_strong(*a, ver="2", **k)


def moe_align_hip_strong2_64(*a, **k):
    moe_align_hip_strong(*a, ver="2", max_wg=64, **k)
