#!/usr/bin/env bash
# ============================================================================
# FlagTree CommonIR -> Hexagon Backend: One-Command Build, Lit Test & Audit
#
# Usage:
#   # 1. Build compiler + run all 21 MLIR FileCheck lit tests (host only, no SDK needed):
#   ./third_party/hexagon/scripts/build_and_test.sh
#
#   # 2. Full flow (compiler + 21 lit + Layer-2 12-kernel FlagMega bundle + 4-gen audit):
#   HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools \
#     ./third_party/hexagon/scripts/build_and_test.sh --with-dsp
#
#   # 3. Also rebuild Layer-1 runtime libflagtree_hexagon_rt.so (requires HEXAGON_SDK_ROOT):
#   HEXAGON_TOOLS_ROOT=... HEXAGON_SDK_ROOT=... \
#     ./third_party/hexagon/scripts/build_and_test.sh --with-dsp --with-rt
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
HEXAGON_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FLAGTREE_DIR="$(cd "$HEXAGON_DIR/../.." && pwd)"
ROOT_DIR="${FLAGTREE_HEXAGON_ROOT:-$(cd "$FLAGTREE_DIR/.." && pwd)}"
BUILD_DIR="${FLAGTREE_HEXAGON_BUILD_DIR:-$ROOT_DIR/build}"

WITH_DSP=0
WITH_RT=0
TARGET="${HEXAGON_TARGET:-v73-noieee}"

for arg in "$@"; do
  case "$arg" in
    --with-dsp) WITH_DSP=1 ;;
    --with-rt)  WITH_RT=1 ;;
    --target=*) TARGET="${arg#*=}" ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

# 1. Configure CMake if build directory is not initialized yet
if [ ! -f "$BUILD_DIR/build.ninja" ]; then
  if [ -z "${LLVM_DIR:-}" ]; then
    LLVM_CAND="$(find "${HOME}/.triton/llvm" -maxdepth 3 -name "LLVMConfig.cmake" 2>/dev/null | head -n 1 || true)"
    if [ -n "$LLVM_CAND" ]; then
      LLVM_DIR="$(dirname "$LLVM_CAND")"
      MLIR_DIR="${MLIR_DIR:-$(dirname "$LLVM_DIR")/mlir}"
    fi
  fi
  : "${LLVM_DIR:?Set LLVM_DIR=/path/to/llvm/lib/cmake/llvm before configuring a fresh build}"
  MLIR_DIR="${MLIR_DIR:-$(dirname "$LLVM_DIR")/mlir}"

  echo "[1/4] Configuring FlagTree (FLAGTREE_BACKEND=hexagon) in $BUILD_DIR..."
  cmake -G Ninja -S "$FLAGTREE_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts \
    -DFLAGTREE_BACKEND=hexagon \
    -DLLVM_DIR="$LLVM_DIR" \
    -DMLIR_DIR="$MLIR_DIR"
fi

# 2. Build flagtree-hexagon-opt
echo "[2/4] Building flagtree-hexagon-opt..."
ninja -C "$BUILD_DIR" flagtree-hexagon-opt
OPT_BIN="$BUILD_DIR/third_party/hexagon/tools/flagtree-hexagon-opt"

# 3. Run all MLIR FileCheck lit tests
FILECHECK_BIN="${FILECHECK:-}"
if [ -z "$FILECHECK_BIN" ]; then
  if [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    CACHED_LLVM="$(grep -m1 '^LLVM_DIR:' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2 || true)"
    if [ -n "$CACHED_LLVM" ] && [ -x "$(dirname "$(dirname "$(dirname "$CACHED_LLVM")")")/bin/FileCheck" ]; then
      FILECHECK_BIN="$(dirname "$(dirname "$(dirname "$CACHED_LLVM")")")/bin/FileCheck"
    fi
  fi
fi
if [ -z "$FILECHECK_BIN" ]; then
  FILECHECK_BIN="$(command -v FileCheck || true)"
fi
: "${FILECHECK_BIN:?FileCheck not found; export FILECHECK=/path/to/FileCheck}"

echo "[3/4] Running MLIR FileCheck lit tests..."
PASS=0
TOTAL=0
for f in "$HEXAGON_DIR"/test/test_*.mlir; do
  TOTAL=$((TOTAL + 1))
  CMD="$(grep -m1 "RUN:" "$f" | sed -E 's/.*RUN:[[:space:]]*//' | sed -E "s|%opt|$OPT_BIN|g; s|%FileCheck|$FILECHECK_BIN|g; s|%s|$f|g")"
  eval "$CMD"
  PASS=$((PASS + 1))
done
echo "=== LIT SUMMARY: $PASS / $TOTAL PASSED ==="

# 4. Optional DSP cross-compile, binary audit & FlagMega asset bundle export
if [ "$WITH_RT" -eq 1 ]; then
  echo "[4a/4] Building Layer-1 runtime (libflagtree_hexagon_rt.so)..."
  "$HEXAGON_DIR/runtime/build_rt.sh" "$BUILD_DIR/hexagon_dsp"
fi

if [ "$WITH_DSP" -eq 1 ]; then
  : "${HEXAGON_TOOLS_ROOT:?Set HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools for --with-dsp}"
  echo "[4/4] Exporting audited 12-kernel FlagMega reusable asset bundle ($TARGET)..."
  FLAGTREE_HEXAGON_BUILD_DIR="$BUILD_DIR" \
    python3 "$HEXAGON_DIR/backend/hexagon_backend.py" \
      --target "$TARGET" \
      --out "$BUILD_DIR/flagmega_asset_bundle"

  echo "[4/4] Running 4-generation cross-compile audit (v73-noieee / v73-ieee / v79 / v81)..."
  FLAGTREE_HEXAGON_BUILD_DIR="$BUILD_DIR" python3 - <<PY
import sys, shutil
sys.path.insert(0, "$HEXAGON_DIR/backend")
from compiler import compile_mlir_to_hexagon_so

test_dir = "$HEXAGON_DIR/test"
xdir = "$BUILD_DIR/_xcheck_tmp"
for name, mlir in [
    ("rmsnorm", "test_rmsnorm.mlir"),
    ("flash_attn_prefill", "test_flash_attn_prefill.mlir"),
    ("quant_w4a16_bias_residual", "test_quant_w4a16_bias_residual.mlir"),
    ("gqa_decode_attn", "test_gqa_decode_attn.mlir"),
    ("generic_silu_weighted_sum", "test_generic_scf_loop.mlir"),
]:
    for tgt in ["v73-noieee", "v73-ieee", "v79", "v81"]:
        r = compile_mlir_to_hexagon_so(f"{test_dir}/{mlir}", xdir, name=f"{name}_{tgt}", target=tgt, strict_audit=True)
        assert r.passed, f"Audit failed for {name} ({tgt})"
    print(f"  [4-GEN OK] {name:28s} (v73-noieee / v73-ieee / v79 / v81)")
shutil.rmtree(xdir, ignore_errors=True)
PY
fi

echo "[DONE] FlagTree Hexagon build & verification completed cleanly."
