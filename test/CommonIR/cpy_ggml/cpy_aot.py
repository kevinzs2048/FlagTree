"""CPY AOT: compile CPY (Triton DSL + C struct) kernels ahead of time into a plain C/C++ library.

For each kernel specialization we call the same triton.compile() the JIT uses, with the same
signature / constexpr / attrs the JIT launcher would derive, so the code object is the one the
JIT would have produced. We then emit:

  <lib>.h    C header: struct typedefs generated from the @tl.struct_type ctypes classes
             (static_assert on size/offset of every field), one launch function per kernel.
  <lib>.cpp  embeds every code object, loads modules lazily (thread safe), launches with
             hipModuleLaunchKernel. Runtime dependency: libamdhip64 only.
  <lib>.json manifest: hashes of each code object (to diff against a JIT cache), metadata.

No torch / Python / Triton at run time. The build needs Triton, not a GPU.

Signature strings use the JIT's own spelling, e.g. '*fp32', '*bf16', 'i32', 'fp32',
'*' + StructClass._triton_struct_type.signature() for a struct argument.
Pointer attributes: 'D' = 16-byte aligned (tt.divisibility 16), 'S' = buffer below 2 GB
(tt.pointer_range 32, lets the AMD backend use buffer instructions). The JIT sets both for
ordinary torch tensors; the C caller must honour what the specialization assumes.
"""
import ctypes as C
import hashlib
import inspect
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_CTY = {"i1": "int8_t", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t", "u8": "uint8_t",
        "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t", "fp16": "uint16_t", "bf16": "uint16_t",
        "fp32": "float", "fp64": "double"}


def c_type(sig: str) -> str:
    sig = sig.split(":")[0] if not sig.startswith("*struct<") else sig
    if sig.startswith("*"):
        if sig.startswith("*struct<"):
            return f"const struct {sig[8:sig.index('>')]}*"
        return "void*"
    return _CTY[sig]


@dataclass
class Spec:
    fn: object  # triton JITFunction
    name: str  # C symbol suffix
    signature: Dict[str, str]  # non-constexpr args, in kernel order
    constexprs: Dict[str, object]
    num_warps: int = 4
    num_stages: int = 2
    ptr_attrs: str = "DS"  # applied to every pointer argument
    arch: str = "gfx1151"
    options: Dict[str, object] = field(default_factory=dict)


def compile_spec(s: Spec):
    names = s.fn.arg_names
    sig, consts, attrs = {}, {}, {}
    for i, n in enumerate(names):
        if n in s.constexprs:
            sig[n] = "constexpr"
            consts[(i, )] = s.constexprs[n]
        elif n in s.signature and not s.signature[n].startswith("*") and ":" in s.signature[n]:
            # integer with a divisibility hint, e.g. "i32:16" (as the JIT derives for multiples of 16);
            # the C caller must guarantee it
            base, hint = s.signature[n].split(":")
            assert hint == "16", f"{s.name}: only :16 hints are supported"
            sig[n] = base
            attrs[(i, )] = [["tt.divisibility", 16]]
        elif n in s.signature:
            sig[n] = s.signature[n]
            if s.signature[n].startswith("*") and not s.signature[n].startswith("*struct<"):
                a = []
                if "D" in s.ptr_attrs:
                    a.append(["tt.divisibility", 16])
                if "S" in s.ptr_attrs:
                    a.append(["tt.pointer_range", 32])
                if a:
                    attrs[(i, )] = a
        else:
            # defaulted constexpr parameters (CH1: tl.constexpr = 64 ...)
            p = s.fn.params[i]._param
            if s.fn.params[i].is_constexpr and p.default is not inspect.Parameter.empty:
                sig[n] = "constexpr"
                consts[(i, )] = p.default
            else:
                raise ValueError(f"{s.name}: no type or value for argument {n}")
    target = GPUTarget("hip", s.arch, 32)
    backend = triton.compiler.make_backend(target)
    opts = backend.parse_options({"num_warps": s.num_warps, "num_stages": s.num_stages, **s.options})
    ck = triton.compile(ASTSource(fn=s.fn, signature=sig, constexprs=consts, attrs=attrs), target=target,
                        options=opts.__dict__)
    md = ck.metadata
    if getattr(md, "global_scratch_size", 0) or getattr(md, "profile_scratch_size", 0):
        raise RuntimeError(f"{s.name}: kernels needing global/profile scratch are not supported")
    args = [(n, t) for n, t in sig.items() if t != "constexpr"]
    hinted = [n for n, t in s.signature.items() if ":" in t and not t.startswith("*")]
    return dict(spec=s, hsaco=ck.asm["hsaco"], shared=md.shared, kname=md.name, args=args,
                num_warps=s.num_warps, hinted=hinted)


def struct_decl(cls) -> str:
    """C declaration of a @tl.struct_type ctypes class, with layout checks."""
    lines = [f"struct {cls.__name__} {{"]
    for fname, fty in cls._fields_:
        if issubclass(fty, C._Pointer):
            ct = "void*"
        else:
            ct = {C.c_int32: "int32_t", C.c_int64: "int64_t", C.c_uint32: "uint32_t", C.c_uint64: "uint64_t",
                  C.c_float: "float", C.c_double: "double", C.c_int8: "int8_t", C.c_uint8: "uint8_t",
                  C.c_int16: "int16_t", C.c_uint16: "uint16_t"}[fty]
        lines.append(f"  {ct} {fname};")
    lines.append("};")
    lines.append(f"static_assert(sizeof(struct {cls.__name__}) == {C.sizeof(cls)}, \"{cls.__name__} size\");")
    for fname, _ in cls._fields_:
        off = getattr(cls, fname).offset
        lines.append(f"static_assert(offsetof(struct {cls.__name__}, {fname}) == {off}, \"{cls.__name__}.{fname}\");")
    return "\n".join(lines)


def emit(lib: str, out_dir: str, compiled: List[dict], structs=()):
    os.makedirs(out_dir, exist_ok=True)
    proto = []
    for k in compiled:
        params = ", ".join(f"{c_type(t)} {n}" for n, t in k["args"])
        if k.get("hinted"):
            proto.append(f"/* {k['spec'].name}: caller guarantees {', '.join(k['hinted'])} % 16 == 0 */")
        proto.append(f"hipError_t {lib}_{k['spec'].name}(hipStream_t stream, unsigned gx, unsigned gy, unsigned gz"
                     f"{', ' + params if params else ''});")
    h = [f"/* generated by cpy_aot.py -- {lib} */", "#pragma once", "#include <hip/hip_runtime.h>",
         "#include <stddef.h>", "#include <stdint.h>", "#ifdef __cplusplus", 'extern "C" {', "#endif"]
    h += [struct_decl(s) for s in structs]
    h += proto
    h += [f"/* load every code object now (call outside HIP graph capture); returns the first error */",
          f"hipError_t {lib}_init(void);"]
    h += [f"/* number of kernels in this library */", f"#define {lib.upper()}_NUM_KERNELS {len(compiled)}",
          "#ifdef __cplusplus", "}", "#endif"]
    open(os.path.join(out_dir, lib + ".h"), "w").write("\n".join(h) + "\n")

    cpp = [f"/* generated by cpy_aot.py -- {lib} */", f'#include "{lib}.h"', "#include <mutex>", ""]
    for k in compiled:
        nm = k["spec"].name
        blob = ",".join(str(b) for b in k["hsaco"])
        cpp += [f"static const unsigned char {nm}_hsaco[{len(k['hsaco'])}] __attribute__((aligned(16))) = {{{blob}}};",
                f"static hipModule_t {nm}_mod; static hipFunction_t {nm}_fn; static std::once_flag {nm}_once;",
                f"static hipError_t {nm}_err = hipSuccess;"]
        params = ", ".join(f"{c_type(t)} {n}" for n, t in k["args"])
        ptrs = ", ".join([f"(void*)&{n}" for n, _ in k["args"]] + ["(void*)&gs", "(void*)&ps"])
        cpp += [f"extern \"C\" hipError_t {lib}_{nm}(hipStream_t stream, unsigned gx, unsigned gy, unsigned gz"
                f"{', ' + params if params else ''}) {{",
                f"  std::call_once({nm}_once, [] {{",
                f"    {nm}_err = hipModuleLoadData(&{nm}_mod, {nm}_hsaco);",
                f"    if ({nm}_err == hipSuccess) {nm}_err = hipModuleGetFunction(&{nm}_fn, {nm}_mod, \"{k['kname']}\");",
                "  });",
                f"  if ({nm}_err != hipSuccess) return {nm}_err;",
                "  if (gx * gy * gz == 0) return hipSuccess;",
                "  hipDeviceptr_t gs = 0, ps = 0;",
                f"  void* args[] = {{{ptrs}}};",
                f"  return hipModuleLaunchKernel({nm}_fn, gx, gy, gz, {32 * k['num_warps']}, 1, 1, {k['shared']}, "
                "stream, args, nullptr);", "}", ""]
    cpp += [f"extern \"C\" hipError_t {lib}_init(void) {{", "  hipError_t e = hipSuccess;"]
    for k in compiled:
        nm = k["spec"].name
        cpp += [f"  std::call_once({nm}_once, [] {{",
                f"    {nm}_err = hipModuleLoadData(&{nm}_mod, {nm}_hsaco);",
                f"    if ({nm}_err == hipSuccess) {nm}_err = hipModuleGetFunction(&{nm}_fn, {nm}_mod, \"{k['kname']}\");",
                "  });",
                f"  if (e == hipSuccess) e = {nm}_err;"]
    cpp += ["  return e;", "}", ""]
    open(os.path.join(out_dir, lib + ".cpp"), "w").write("\n".join(cpp) + "\n")
    man = [dict(name=k["spec"].name, kernel=k["kname"], md5=hashlib.md5(k["hsaco"]).hexdigest(), shared=k["shared"],
                num_warps=k["num_warps"], args=k["args"], int_div16=k.get("hinted", []), constexprs={a: str(v) for a, v in k["spec"].constexprs.items()},
                ptr_attrs=k["spec"].ptr_attrs) for k in compiled]
    json.dump(man, open(os.path.join(out_dir, lib + ".json"), "w"), indent=1)
    return man
