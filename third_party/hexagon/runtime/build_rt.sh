#!/usr/bin/env bash
set -euo pipefail
if [ -n "${HEXAGON_SDK_ENV:-}" ] && [ -f "$HEXAGON_SDK_ENV" ]; then
  # shellcheck disable=SC1090
  source "$HEXAGON_SDK_ENV"
fi
: "${HEXAGON_TOOLS_ROOT:?Set HEXAGON_TOOLS_ROOT (or HEXAGON_SDK_ENV) before running build_rt.sh}"
: "${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT (or HEXAGON_SDK_ENV) before running build_rt.sh}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/../../../../build/hexagon_dsp}"
mkdir -p "$OUT_DIR"

CXX="$HEXAGON_TOOLS_ROOT/bin/hexagon-clang++"
OBJDUMP="$HEXAGON_TOOLS_ROOT/bin/hexagon-llvm-objdump"
NM="$HEXAGON_TOOLS_ROOT/bin/hexagon-nm"
PIC="$HEXAGON_TOOLS_ROOT/target/hexagon/lib/v73/G0/pic"

INC_FLAGS=(
  "-I$SCRIPT_DIR"
  "-I$HEXAGON_SDK_ROOT/incs"
  "-I$HEXAGON_SDK_ROOT/incs/stddef"
  "-I$HEXAGON_SDK_ROOT/rtos/qurt/computev73/include/qurt"
  "-I$HEXAGON_SDK_ROOT/rtos/qurt/computev73/include/posix"
  "-I$HEXAGON_SDK_ROOT/ipc/fastrpc/rtld/ship/inc"
)

COMMON_FLAGS=(
  -O3 -std=c++17 -fPIC -shared
  -mv73 -mhvx -mhvx-length=128B -mhvx-qfloat -mno-hvx-ieee-fp -G0 -mhmx
  -Drestrict=__restrict -fno-exceptions -fno-rtti
  -Wl,-Bsymbolic
)

LINK_FLAGS=(
  -nostdlib "$PIC/libgcc.a" -Wl,--no-as-needed "$PIC/libc.so"
)

OUT_SO="$OUT_DIR/libflagtree_hexagon_rt.so"
"$CXX" "${COMMON_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$SCRIPT_DIR/flagtree_hexagon_rt.cpp" \
  -o "$OUT_SO" "${LINK_FLAGS[@]}"

echo "[OK] Built Layer-1 runtime: $OUT_SO ($(stat -c%s "$OUT_SO") bytes)"
echo "[Audit] IEEE HVX instructions in runtime:"
("$OBJDUMP" -d "$OUT_SO" | grep -E "vadd.*\.sf|vsub.*\.sf|vmpy.*\.sf|vdmpy.*\.sf|vcvt.*hf|vcvt.*sf" || true) | wc -l
echo "[Audit] Undefined symbols in runtime:"
"$NM" -u "$OUT_SO" | awk '{print $2}' | sort -u | tr '\n' ' '
echo ""
