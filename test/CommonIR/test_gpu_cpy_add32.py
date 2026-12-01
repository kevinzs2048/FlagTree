"""CPY custom operator on the AMD CommonIR GPU path.

``cpy_add32`` is a vector add whose operands arrive through a C-layout
``AddArgs`` struct (three typed device pointers) instead of three pointer
arguments.  The compute body is the same CommonIR add as ``add32_ptrs``
(global -> shared copies, add, shared -> global copy); only the parameter
source differs.

  A  add32_ptrs    baseline: CommonIR add with x, y, out passed directly
  B  struct_probe  struct only: plain Triton, one element per input -> args.out
  C  cpy_add32     A's body fed from B's field reads
  D  cpy_addn      dynamic length through an ``n`` field, masked tail

Run in both modes; FLAGTREE_COMMON_IR=0 (native TLE) is the control.
"""
import ctypes as C
import os
import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
import triton._common_ir as cir

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")

FP = C.POINTER(C.c_float)


@tl.struct_type
class AddArgs(C.Structure):
    _fields_ = [("x", FP), ("y", FP), ("out", FP)]


@tl.struct_type
class AddArgsN(C.Structure):
    _fields_ = [("x", FP), ("y", FP), ("out", FP), ("n", C.c_int32)]


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------


@triton.jit
def _add32_body(x, y, out):
    offs = tl.arange(0, 32)
    a_buf = tle.gpu.alloc([32], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    b_buf = tle.gpu.alloc([32], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    c_buf = tle.gpu.alloc([32], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    tle.gpu.copy(x + offs, a_buf, [32])
    tle.gpu.copy(y + offs, b_buf, [32])
    c_buf.store(a_buf.load(writable=False) + b_buf.load(writable=False))
    tle.gpu.copy(c_buf, out + offs, [32])


@triton.jit
def add32_ptrs(x, y, out):
    _add32_body(x, y, out)


@triton.jit
def struct_probe(args):
    tl.store(args.out, tl.load(args.x) + tl.load(args.y))


@triton.jit
def cpy_add32(args):
    x = args.x
    y = args.y
    out = args.out
    _add32_body(x, y, out)


@triton.jit
def cpy_addn(args, BLOCK: tl.constexpr):
    x = args.x
    y = args.y
    out = args.out
    n = args.n
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a_buf = tle.gpu.alloc([BLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    b_buf = tle.gpu.alloc([BLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    c_buf = tle.gpu.alloc([BLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    tle.gpu.copy(x + offs, a_buf, [BLOCK], mask=mask, other=0.0)
    tle.gpu.copy(y + offs, b_buf, [BLOCK], mask=mask, other=0.0)
    c_buf.store(a_buf.load(writable=False) + b_buf.load(writable=False))
    tle.gpu.copy(c_buf, out + offs, [BLOCK], mask=mask)


# --------------------------------------------------------------------------
# Host helpers
# --------------------------------------------------------------------------

SENTINEL = -7777.0


def _fp(t):
    return C.cast(C.c_void_p(t.data_ptr()), FP)


def _guarded(n):
    """n output slots with one sentinel guard on each side."""
    return torch.full((n + 2, ), SENTINEL, device="cuda", dtype=torch.float32)


def _inputs():
    x = torch.arange(1, 33, device="cuda", dtype=torch.float32)
    return x, 10 * x


# --------------------------------------------------------------------------
# ABI
# --------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [AddArgs, AddArgsN])
def test_abi_matches_ctypes(cls):
    st = cls._triton_struct_type
    assert st.size == C.sizeof(cls)
    assert st.align == C.alignment(cls)
    for name, _ty, off in st.fields:
        assert off == getattr(cls, name).offset, name
    assert [n for n, _, _ in st.fields] == [n for n, _ in cls._fields_]


# --------------------------------------------------------------------------
# A: baseline
# --------------------------------------------------------------------------


def test_a_baseline_ptrs():
    x, y = _inputs()
    out = _guarded(32)
    add32_ptrs[(1, )](x, y, out[1:33])
    torch.cuda.synchronize()
    ref = x.cpu() + y.cpu()
    assert torch.equal(out[1:33].cpu(), ref)
    assert out[0].item() == SENTINEL and out[33].item() == SENTINEL


# --------------------------------------------------------------------------
# B: struct only
# --------------------------------------------------------------------------


def test_b_struct_probe_uses_current_descriptor():
    x, y = _inputs()
    out = torch.full((2, ), SENTINEL, device="cuda")
    view = AddArgs(_fp(x[3:]), _fp(y[3:]), _fp(out[0:])).to_device("cuda")
    struct_probe[(1, )](view)
    torch.cuda.synchronize()
    assert out.tolist() == [44.0, SENTINEL]
    # Same descriptor buffer, new contents: different input element and output slot.
    AddArgs(_fp(x[5:]), _fp(y[5:]), _fp(out[1:])).to_device(buffer=view.buffer)
    struct_probe[(1, )](view)
    torch.cuda.synchronize()
    assert out.tolist() == [44.0, 66.0]


# --------------------------------------------------------------------------
# C: cpy_add32 (acceptance 1 and 2)
# --------------------------------------------------------------------------


def test_c_cpy_add32_all_elements():
    x, y = _inputs()
    out = _guarded(32)
    view = AddArgs(_fp(x), _fp(y), _fp(out[1:33])).to_device("cuda")
    cpy_add32[(1, )](view)
    torch.cuda.synchronize()
    ref = x.cpu() + y.cpu()
    assert torch.equal(ref, 11 * torch.arange(1, 33, dtype=torch.float32))
    assert torch.equal(out[1:33].cpu(), ref)
    assert out[0].item() == SENTINEL and out[33].item() == SENTINEL


@pytest.mark.parametrize("update", ["in_place", "fresh"])
def test_c_cpy_add32_uses_this_descriptor(update):
    x, y = _inputs()
    out1, out2 = _guarded(32), _guarded(32)
    view = AddArgs(_fp(x), _fp(y), _fp(out1[1:33])).to_device("cuda")
    cpy_add32[(1, )](view)
    torch.cuda.synchronize()
    first = out1.clone()
    y2 = -x.clone()
    args2 = AddArgs(_fp(x), _fp(y2), _fp(out2[1:33]))
    view2 = args2.to_device(buffer=view.buffer) if update == "in_place" else args2.to_device("cuda")
    cpy_add32[(1, )](view2)
    torch.cuda.synchronize()
    assert torch.equal(out2[1:33].cpu(), torch.zeros(32))
    assert out2[0].item() == SENTINEL and out2[33].item() == SENTINEL
    assert torch.equal(out1, first)
    assert torch.equal(first[1:33].cpu(), x.cpu() + y.cpu())


# --------------------------------------------------------------------------
# D: dynamic length (acceptance 4)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [17, 31, 32, 33])
def test_d_cpy_addn(n):
    x = torch.arange(1, n + 1, device="cuda", dtype=torch.float32)
    y = 10 * x
    out = _guarded(n)
    view = AddArgsN(_fp(x), _fp(y), _fp(out[1:n + 1]), n).to_device("cuda")
    cpy_addn[(triton.cdiv(n, 32), )](view, BLOCK=32)
    torch.cuda.synchronize()
    assert torch.equal(out[1:n + 1].cpu(), x.cpu() + y.cpu())
    assert out[0].item() == SENTINEL and out[n + 1].item() == SENTINEL


# --------------------------------------------------------------------------
# Acceptance 3: the path actually taken
# --------------------------------------------------------------------------


def _asm(k, st):
    t = k.asm.get(st, "")
    return t if isinstance(t, str) else t.decode(errors="replace")


def test_path_evidence():
    x, y = _inputs()
    out = _guarded(32)
    view = AddArgs(_fp(x), _fp(y), _fp(out[1:33])).to_device("cuda")
    k = cpy_add32[(1, )](view)
    torch.cuda.synchronize()
    assert k.metadata.target.arch == "gfx1151"
    src, ttir, ttgir = _asm(k, "source"), _asm(k, "ttir"), _asm(k, "ttgir")
    # Custom types live in the CommonIR tile dialect, so the struct access is a
    # tile op in both modes; only tile.copy/tile.alloc depend on the switch.
    assert "tile.struct_gep" in src
    if cir.ENABLED:
        # Frontend emitted CommonIR; the AMD make_ttir consumed it.
        assert "tile.copy" in src and "tile.alloc" in src
    assert "tile." not in ttir
    assert "!tile.struct" not in ttir and "struct_gep" not in ttir
    assert "tt.int_to_ptr" in ttir and "!tt.ptr<f32>" in ttir
    assert ttgir.count("ttg.local_alloc") == 3
    # Same data path as the baseline: identical LDS traffic in the ISA.
    kb = add32_ptrs[(1, )](x, y, _guarded(32)[1:33])
    ops = lambda t: sorted(re.findall(r"^\s+(ds_\w+|global_\w+|buffer_\w+)", t, re.M))
    lds = lambda t: [o for o in ops(t) if o.startswith("ds_")]
    assert lds(_asm(k, "amdgcn")) == lds(_asm(kb, "amdgcn"))
    dump = os.environ.get("CPY_DUMP_DIR")
    if dump:
        os.makedirs(dump, exist_ok=True)
        tag = f"m{int(bool(cir.ENABLED))}"
        for st in ("source", "ttir", "ttgir", "llir", "amdgcn"):
            with open(os.path.join(dump, f"cpy_add32_{tag}.{st}"), "w") as f:
                f.write(_asm(k, st))
            with open(os.path.join(dump, f"add32_ptrs_{tag}.{st}"), "w") as f:
                f.write(_asm(kb, st))
