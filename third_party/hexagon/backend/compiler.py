#!/usr/bin/env python3
"""
FlagTree CommonIR -> Hexagon C++17 Standalone Compiler Driver.

Pipeline:
  [TTIR / CommonIR MLIR]
    -> flagtree-hexagon-opt
         --tile-lower-structs="keep-for-c-emit=true"
         --triton-to-hexagon-commonir="target=<spec>"
         --hexagon-bundle-vtcm-handoff="target=<spec>"
         --commonir-to-hexagon-c="target=<spec> async-hmx=<bool> output-file=<out.cpp>"
    -> hexagon-clang++ (ZERO QuRT/HAP include paths!)
    -> Binary Audit:
         1. hexagon-llvm-objdump: 0 forbidden IEEE HVX / vcvt on v73-noieee
         2. hexagon-nm -u: 0 qurt_*, 0 HAP_*, 0 compute_resource_*, 0 malloc/free, 0 hexkl
"""

from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

HEXAGON_DIR = Path(__file__).resolve().parent.parent
FLAGTREE_DIR = HEXAGON_DIR.parent.parent
ROOT_DIR = Path(os.environ.get("FLAGTREE_HEXAGON_ROOT", str(FLAGTREE_DIR.parent)))
BUILD_DIR = Path(os.environ.get("FLAGTREE_HEXAGON_BUILD_DIR", str(ROOT_DIR / "build")))
OPT_BIN = Path(
    os.environ.get(
        "FLAGTREE_HEXAGON_OPT",
        str(BUILD_DIR / "third_party/hexagon/tools/flagtree-hexagon-opt"),
    )
)
RUNTIME_DIR = HEXAGON_DIR / "runtime"


def _resolve_hexagon_tools_root() -> Path:
    if env := os.environ.get("HEXAGON_TOOLS_ROOT"):
        return Path(env)
    if cxx := shutil.which("hexagon-clang++"):
        return Path(cxx).resolve().parent.parent
    if sdk := os.environ.get("HEXAGON_SDK_ROOT"):
        cand = Path(sdk) / "tools/HEXAGON_Tools"
        if cand.exists():
            tools = sorted(cand.glob("*/Tools"))
            if tools:
                return tools[-1]
    raise EnvironmentError(
        "HEXAGON_TOOLS_ROOT is not set and `hexagon-clang++` was not found in PATH. "
        "Export HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools."
    )


HEXAGON_TOOLS_ROOT = _resolve_hexagon_tools_root()
HEXAGON_CXX = HEXAGON_TOOLS_ROOT / "bin/hexagon-clang++"
HEXAGON_OBJDUMP = HEXAGON_TOOLS_ROOT / "bin/hexagon-llvm-objdump"
HEXAGON_NM = HEXAGON_TOOLS_ROOT / "bin/hexagon-nm"

TARGET_SPECS: Dict[str, Dict] = {
    "v73-noieee": {"march": "v73", "ieee": False, "threads": 4},
    "v73-ieee":   {"march": "v73", "ieee": True,  "threads": 4},
    "v79":        {"march": "v79", "ieee": True,  "threads": 4},
    "v81":        {"march": "v81", "ieee": True,  "threads": 6},
}

# Forbidden on QCS8550 (v73-noieee): IEEE destination .sf/.hf ALU ops & hf<->sf vcvt!
# (QFloat `vX.qf32 = vmpy(vY.sf, vZ.sf)` and `vX.sf = vY.qf32` are VALID and fast!)
FORBIDDEN_IEEE_RE = re.compile(
    r"\bv\d+(?::\d+)?\.(sf|hf)\s*=\s*(vadd|vsub|vmpy|vdmpy|vmpyi|vmpa)\b|\bvcvt\b[^\n]*(hf|sf)"
)
FORBIDDEN_SYM_RE = re.compile(
    r"^(qurt_|HAP_|compute_resource_|malloc$|free$|calloc$|realloc$|aligned_alloc$|mlirAsyncRuntime|hexkl_)"
)


@dataclass
class AuditResult:
    so_path: str
    so_bytes: int
    target: str
    forbidden_ieee_insns: int
    forbidden_symbols: List[str]
    undef_symbols: List[str]
    passed: bool


def compile_mlir_to_hexagon_so(
    mlir_path: str | Path,
    out_dir: str | Path,
    name: Optional[str] = None,
    target: str = "v73-noieee",
    async_hmx: bool = True,
    strict_audit: bool = True,
) -> AuditResult:
    mlir_path = Path(mlir_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or mlir_path.stem
    cpp_path = out_dir / f"{stem}.cpp"
    so_path = out_dir / f"libfthx_{stem}.so"

    spec = TARGET_SPECS[target]
    march = spec["march"]
    ieee = spec["ieee"]

    # 1. Run official C++ MLIR pass pipeline via flagtree-hexagon-opt!
    opt_cmd = [
        str(OPT_BIN),
        str(mlir_path),
        '--tile-lower-structs=keep-for-c-emit=true',
        f'--triton-to-hexagon-commonir=target={target}',
        f'--hexagon-bundle-vtcm-handoff=target={target}',
        f'--commonir-to-hexagon-c=target={target} async-hmx={"true" if async_hmx else "false"} output-file={cpp_path}',
        "-o", "/dev/null",
    ]
    res = subprocess.run(opt_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"flagtree-hexagon-opt failed for {mlir_path}:\n{res.stderr}")

    # 2. Cross-compile Layer-2 pure-ISA operator .so (ZERO QuRT/HAP include dirs!)
    pic_dir = HEXAGON_TOOLS_ROOT / f"target/hexagon/lib/{march}/G0/pic"
    if not pic_dir.exists():
        pic_dir = HEXAGON_TOOLS_ROOT / "target/hexagon/lib/v73/G0/pic"

    cxx_cmd = [
        str(HEXAGON_CXX),
        "-O3", "-std=c++17", "-fPIC", "-shared",
        f"-m{march}", "-mhvx", "-mhvx-length=128B", "-mhvx-qfloat",
    ]
    if not ieee:
        cxx_cmd.append("-mno-hvx-ieee-fp")
    else:
        cxx_cmd.append("-mhvx-ieee-fp")
    cxx_cmd += [
        "-G0", "-mhmx",
        "-Drestrict=__restrict", "-fno-exceptions", "-fno-rtti",
        "-Wl,-Bsymbolic",
        f"-I{RUNTIME_DIR}",  # ONLY hexagon_rt_abi.h + hexagon_isa_ops.h! ZERO QuRT/HAP!
        str(cpp_path),
        "-o", str(so_path),
        "-nostdlib", str(pic_dir / "libgcc.a"),
        "-Wl,--no-as-needed", str(pic_dir / "libc.so"),
    ]
    res = subprocess.run(cxx_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"hexagon-clang++ failed for {cpp_path}:\n{res.stderr}")

    # 3. Binary audit via hexagon-llvm-objdump & hexagon-nm
    obj = subprocess.run([str(HEXAGON_OBJDUMP), "-d", str(so_path)],
                         capture_output=True, text=True, check=True)
    ieee_hits = len(FORBIDDEN_IEEE_RE.findall(obj.stdout)) if not ieee else 0

    nm = subprocess.run([str(HEXAGON_NM), "-u", str(so_path)],
                        capture_output=True, text=True, check=True)
    undef_syms = sorted({line.strip().split()[-1] for line in nm.stdout.splitlines() if line.strip()})
    bad_syms = [s for s in undef_syms if FORBIDDEN_SYM_RE.search(s)]

    passed = (ieee_hits == 0) and (len(bad_syms) == 0)
    audit = AuditResult(
        so_path=str(so_path),
        so_bytes=so_path.stat().st_size,
        target=target,
        forbidden_ieee_insns=ieee_hits,
        forbidden_symbols=bad_syms,
        undef_symbols=undef_syms,
        passed=passed,
    )
    if strict_audit and not passed:
        raise RuntimeError(f"Binary audit FAILED for {so_path}: {asdict(audit)}")
    return audit


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Compile Triton/CommonIR MLIR to pure-ISA Hexagon .so")
    ap.add_argument("mlir", nargs="+")
    ap.add_argument("--out-dir", default=str(ROOT_DIR / "build/hexagon_dsp"))
    ap.add_argument("--target", default="v73-noieee", choices=list(TARGET_SPECS.keys()))
    ap.add_argument("--no-async-hmx", action="store_true")
    args = ap.parse_args()

    results = []
    for p in args.mlir:
        a = compile_mlir_to_hexagon_so(
            p, args.out_dir, target=args.target, async_hmx=not args.no_async_hmx
        )
        print(f"[PASS] {Path(a.so_path).name:38s} | {a.so_bytes:6d} B | "
              f"ieee={a.forbidden_ieee_insns} | bad_syms={len(a.forbidden_symbols)} | "
              f"undef={a.undef_symbols}")
        results.append(asdict(a))
    print(json.dumps({"compiled": len(results), "all_passed": all(r["passed"] for r in results)}))
