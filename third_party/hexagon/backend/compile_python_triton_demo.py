#!/usr/bin/env python3
"""
End-to-end test: Compile real Python `@triton.jit` kernels directly to
Layer-2 Pure-ISA Hexagon v73 .so binaries through FlagTree C++ MLIR passes!
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import triton_jit as triton
from triton_jit import tl


@triton.jit
def quick_gelu_residual_triton(x_ptr, res_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    res = tl.load(res_ptr + offs)
    # QuickGELU + Residual: x / (1 + exp(-1.702 * x)) + res
    scaled = -1.702 * x
    sig = 1.0 / (1.0 + tl.exp(scaled))
    out = x * sig + res
    tl.store(out_ptr + offs, out)


@triton.jit
def rmsnorm_triton(x_ptr, w_ptr, out_ptr, rows, cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row_off = pid * cols
    col_offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row_off + col_offs)
    w = tl.load(w_ptr + col_offs)
    x2 = x * x
    s = tl.sum(x2, axis=0)
    # Using cols passed as runtime scalar: mean = s / cols, inv = rsqrt(mean + 1e-5)
    inv = tl.rsqrt(s / cols + 1e-5)
    out = x * inv * w
    tl.store(out_ptr + row_off + col_offs, out)


def main():
    out_dir = Path(
        os.environ.get(
            "FLAGTREE_HEXAGON_OUT_DIR",
            str(Path(__file__).resolve().parents[4] / "build/hexagon_dsp"),
        )
    )

    m1, a1 = quick_gelu_residual_triton.compile(
        signature={"x_ptr": "!tt.ptr<f32>", "res_ptr": "!tt.ptr<f32>",
                   "out_ptr": "!tt.ptr<f32>", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 16384},  # triggers auto-sub-tiling 16384 -> 4096!
        out_dir=out_dir,
        target="v73-noieee",
    )
    print(f"[Python @triton.jit PASS] {m1.name} -> {Path(a1.so_path).name} "
          f"({a1.so_bytes} B, ieee={a1.forbidden_ieee_insns}, undef={a1.undef_symbols})")

    # Also test cross-gen v81 (6 HVX threads, native IEEE FP) from the exact same Python @triton.jit!
    _, a1_v81 = quick_gelu_residual_triton.compile(
        signature={"x_ptr": "!tt.ptr<f32>", "res_ptr": "!tt.ptr<f32>",
                   "out_ptr": "!tt.ptr<f32>", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 16384},
        out_dir=out_dir.parent / "hexagon_dsp_v81",
        target="v81",
    )
    print(f"[Python @triton.jit PASS v81] {Path(a1_v81.so_path).name} "
          f"({a1_v81.so_bytes} B, bad_syms={a1_v81.forbidden_symbols}, undef={a1_v81.undef_symbols})")


if __name__ == "__main__":
    main()
