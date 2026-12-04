#!/usr/bin/env python3
"""
FlagTree Hexagon Backend & FlagMega Asset-Reuse Exporter (Phase 5B).

Provides:
  1. `FlagTreeHexagonBackend`: Formal FlagTree-compatible compiler backend class
     wrapping the official C++ MLIR pass pipeline (`flagtree-hexagon-opt`) and
     Hexagon SDK cross-compiler (`hexagon-clang++`) with strict Layer-2 binary audit.
  2. `export_flagmega_bundle(...)`: Packages audited pure-ISA Layer-2 `.so` kernels,
     generated C++17 sources, Layer-1 `libflagtree_hexagon_rt.so`, and a structured
     `manifest.json` so FlagMega (`HexagonSession` / FastRPC dmabuf transport) can
     directly discover, load, and reuse FlagTree CommonIR compiled operator assets.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from compiler import (
    AuditResult,
    ROOT_DIR,
    TARGET_SPECS,
    compile_mlir_to_hexagon_so,
)


@dataclass
class ExportedKernelAsset:
    name: str
    so_filename: str
    cpp_filename: str
    so_bytes: int
    sha256: str
    target: str
    entry_symbol: str
    dispatch_magic: str
    forbidden_ieee_insns: int
    forbidden_symbols: List[str]
    undef_symbols: List[str]
    audit_passed: bool
    abi_notes: str = ""


class FlagTreeHexagonBackend:
    """FlagTree-compatible Hexagon CommonIR -> Pure-ISA C++17 compiler backend."""

    backend_name: str = "hexagon_commonir"
    dispatch_magic: int = 0x46544858  # "FTHX"
    entry_symbol: str = "flagtree_kernel_launch"

    def __init__(self, target: str = "v73-noieee", async_hmx: bool = True):
        if target not in TARGET_SPECS:
            raise ValueError(f"Unsupported Hexagon target {target!r}; choose from {list(TARGET_SPECS)}")
        self.target = target
        self.async_hmx = async_hmx
        self.spec = dict(TARGET_SPECS[target])

    @staticmethod
    def supports_target(target: str) -> bool:
        return target in TARGET_SPECS

    def compile_mlir(
        self,
        mlir_path: str | Path,
        out_dir: str | Path,
        name: Optional[str] = None,
        strict_audit: bool = True,
    ) -> AuditResult:
        return compile_mlir_to_hexagon_so(
            mlir_path=mlir_path,
            out_dir=out_dir,
            name=name,
            target=self.target,
            async_hmx=self.async_hmx,
            strict_audit=strict_audit,
        )

    def export_flagmega_bundle(
        self,
        kernels: Sequence[Tuple[str, str | Path, str]],
        bundle_dir: str | Path,
        runtime_so: Optional[str | Path] = None,
    ) -> Dict:
        """Compile, audit, and package Layer-2 kernels for direct FlagMega asset reuse.

        Args:
            kernels: List of (kernel_name, mlir_path, abi_notes) tuples.
            bundle_dir: Output directory for the reusable asset bundle.
            runtime_so: Optional path to Layer-1 `libflagtree_hexagon_rt.so`.
        """
        bundle_dir = Path(bundle_dir)
        so_dir = bundle_dir / "kernels"
        src_dir = bundle_dir / "generated_cpp"
        so_dir.mkdir(parents=True, exist_ok=True)
        src_dir.mkdir(parents=True, exist_ok=True)

        work_dir = bundle_dir / "_build_tmp"
        work_dir.mkdir(parents=True, exist_ok=True)

        assets: List[ExportedKernelAsset] = []
        for kname, mlir_path, abi_notes in kernels:
            res = self.compile_mlir(mlir_path, work_dir, name=kname, strict_audit=True)
            so_src = Path(res.so_path)
            cpp_src = work_dir / f"{kname}.cpp"
            so_dst = so_dir / so_src.name
            cpp_dst = src_dir / cpp_src.name
            shutil.copy2(so_src, so_dst)
            if cpp_src.exists():
                shutil.copy2(cpp_src, cpp_dst)
            digest = hashlib.sha256(so_dst.read_bytes()).hexdigest()
            assets.append(
                ExportedKernelAsset(
                    name=kname,
                    so_filename=f"kernels/{so_src.name}",
                    cpp_filename=f"generated_cpp/{cpp_src.name}",
                    so_bytes=res.so_bytes,
                    sha256=digest,
                    target=self.target,
                    entry_symbol=self.entry_symbol,
                    dispatch_magic=f"0x{self.dispatch_magic:08x}",
                    forbidden_ieee_insns=res.forbidden_ieee_insns,
                    forbidden_symbols=res.forbidden_symbols,
                    undef_symbols=res.undef_symbols,
                    audit_passed=res.passed,
                    abi_notes=abi_notes,
                )
            )

        shutil.rmtree(work_dir, ignore_errors=True)

        rt_rel = None
        if runtime_so is None:
            for cand in [
                ROOT_DIR / "build/hexagon_dsp/libflagtree_hexagon_rt.so",
                ROOT_DIR / "build/runtime/libflagtree_hexagon_rt.so",
            ]:
                if cand.exists():
                    runtime_so = cand
                    break
        if runtime_so and Path(runtime_so).exists():
            rt_dst = bundle_dir / Path(runtime_so).name
            shutil.copy2(runtime_so, rt_dst)
            rt_rel = rt_dst.name

        manifest = {
            "schema": "flagtree.hexagon.flagmega_asset_bundle.v1",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backend": self.backend_name,
            "target": self.target,
            "target_spec": self.spec,
            "async_hmx": self.async_hmx,
            "layer1_runtime_so": rt_rel,
            "flagmega_integration": {
                "transport": "FlagMega HexagonSession (FastRPC dmabuf)",
                "dispatch_header_magic": f"0x{self.dispatch_magic:08x}",
                "layer2_symbol": self.entry_symbol,
                "invariants": [
                    "0 QuRT symbols in Layer-2 .so",
                    "0 HAP symbols in Layer-2 .so",
                    "0 malloc/free in Layer-2 .so",
                    "0 forbidden IEEE HVX / vcvt on v73-noieee",
                    "0 op-level microkernels (100% pure-generative SSA + ISA primitives)",
                ],
            },
            "kernels": [asdict(a) for a in assets],
        }
        manifest_path = bundle_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest


DEFAULT_QWEN3_4B_KERNEL_SUITE: List[Tuple[str, str, str]] = [
    ("rmsnorm", "test_rmsnorm.mlir", "bufs=[X, W, Y, RowDesc]"),
    ("vec_add", "test_vec_add.mlir", "bufs=[A, B, Y, ElemDesc]"),
    ("vec_mul", "test_vec_mul.mlir", "bufs=[A, B, Y, ElemDesc]"),
    ("qknorm_rope_kv", "test_qknorm_rope_kv.mlir", "bufs=[Qin, Kin, Vin, qw, kw, cos, sin, Qo32, Qo16, Kc, Vc, QkRopeDesc]"),
    ("gqa_decode_attn", "test_gqa_decode_attn.mlir", "bufs=[Q, Kc, Vc, O, GqaDecodeDesc]"),
    ("flash_attn_prefill", "test_flash_attn_prefill.mlir", "bufs=[Q_f16, K_f16, V_f16, O_f32, FlashAttnDesc]"),
    ("quant_w4a16_bias", "test_quant_w4a16_bias.mlir", "bufs=[X, Wq, Ws, bias, Y, QuantGemmDesc] (M=1..16 vrmpy, M>=32 Hybrid-HMX)"),
    ("quant_w4a16_bias_silu", "test_quant_w4a16_bias_silu.mlir", "bufs=[X, Wq, Ws, bias, Y, QuantGemmDesc] (Fused Bias+SiLU)"),
    ("quant_w4a16_bias_residual", "test_quant_w4a16_bias_residual.mlir", "bufs=[X, Wq, Ws, bias, Res, Y, QuantGemmDesc] (Fused Bias+2D Residual)"),
    ("quant_q8_0_bias", "test_quant_q8_0_bias.mlir", "bufs=[X, Wq, Ws, bias, Y, QuantGemmDesc] (Q8_0 Decode+Hybrid-HMX)"),
    ("quant_q8_0_bias_silu", "test_quant_q8_0_bias_silu.mlir", "bufs=[X, Wq, Ws, bias, Y, QuantGemmDesc] (Q8_0 Fused Bias+SiLU)"),
    ("generic_silu_weighted_sum", "test_generic_scf_loop.mlir", "bufs=[X[K,C], W[K,C], B[C], Y[C], GenericLoopDesc] (Generic scf.for)"),
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export FlagTree Hexagon -> FlagMega reusable asset bundle")
    parser.add_argument("--target", default="v73-noieee", choices=list(TARGET_SPECS.keys()))
    parser.add_argument("--out", default=str(ROOT_DIR / "build/flagmega_asset_bundle"))
    args = parser.parse_args()

    test_dir = ROOT_DIR / "FlagTree/third_party/hexagon/test"
    suite = [(name, test_dir / mlir, notes) for name, mlir, notes in DEFAULT_QWEN3_4B_KERNEL_SUITE]
    backend = FlagTreeHexagonBackend(target=args.target)
    manifest = backend.export_flagmega_bundle(suite, args.out)
    print(f"[FlagTree->FlagMega Bundle] Exported {len(manifest['kernels'])} audited kernels to {args.out}")
    for k in manifest["kernels"]:
        print(f"  - {k['name']:28s} {k['so_bytes']:6d}B  ieee={k['forbidden_ieee_insns']}  forbid={k['forbidden_symbols']}  sha256={k['sha256'][:12]}")
