# FlagTree Hexagon CommonIR Backend (`third_party/hexagon`)

Standalone, **strictly pure-generative** FlagTree CommonIR (`tile.*`) → Qualcomm Hexagon cDSP C++17 compiler backend supporting **Hexagon v73-noieee (QCS8550), v73-ieee (QCS9075), v79, and v81**.

Emitted Layer-2 operator `.so` kernels contain **zero QuRT, zero HAP, zero `malloc`/`free`, zero forbidden IEEE HVX/`vcvt` instructions (on `v73-noieee`), and zero op-level microkernels**, and are directly **asset-reusable with FlagMega** over FlagMega's `HexagonSession` / FastRPC dmabuf transport.

---

## 1. Architecture Overview

```text
Python @triton.jit / TTIR / FLIR CommonIR MLIR (tile.* + PR #1421 !tile.struct)
  │
  ▼  flagtree-hexagon-opt (C++ MLIR Pass Pipeline)
  ├─ --tile-lower-structs="keep-for-c-emit=true"     (FLIR: preserve verified struct/GEP)
  ├─ --triton-to-hexagon-commonir="target=<spec>"    (auto-subtile & schedule selection)
  ├─ --hexagon-bundle-vtcm-handoff="target=<spec>"   (cross-stage VTCM resident handoff)
  └─ --commonir-to-hexagon-c="target=<spec> ..."     (modular pure-ISA C++17 emitter)
  │
  ▼  hexagon-clang++ (-O3 -std=c++17 -fPIC -shared -nostdlib, ZERO QuRT/HAP headers)
  ├─ Binary Audit Gate:
  │    • hexagon-llvm-objdump: 0 forbidden IEEE HVX .sf/.hf ALU / vcvt on v73-noieee
  │    • hexagon-nm -u:        0 qurt_*, HAP_*, malloc/free, hexkl_*
  │
  ▼  Decoupled 2-Layer Execution (Asset-Reusable with FlagMega)
  ├─ Layer 1 (`libflagtree_hexagon_rt.so`): thin runtime bridge on FlagMega `HexagonSession`
  │    (4T HVX pool, 5th-thread async HMX queue, VTCM lease, UDMA ring, `dlopen` dispatcher)
  └─ Layer 2 (`libfthx_<op>.so` + `manifest.json`): pure-ISA operator binaries
```

### Supported Topologies (Modular C++ Emitters)
| Topology | C++ Unit | Capabilities |
|---|---|---|
| **A / B** | `lib/EmitElemAndRow.cpp` | 1D 4T double-buffered UDMA streaming; Row-parallel reduction (`RMSNorm`, `LayerNorm`, `Softmax`, `SwiGLU`) + multi-stage VTCM resident handoff (0 DDR round-trip) |
| **C / D** | `lib/EmitHmxAndFlash.cpp` | 5th-thread async `HVX ∥ HMX` Ping-Pong B-Block FP16 GEMM (`7.23 TFLOPS`) + arbitrary fused SSA epilogue; FlashAttention Prefill (`QK^T → Causal Mask + Online Softmax → PV`, 0 intermediate `S/P` DDR) |
| **E / F / G** | `lib/EmitQuantAndAttn.cpp` | Unified `W4A16` (INT4) & `Q8_0` (INT8) Decode (`vrmpy` + L2-bypass UDMA) & Prefill (`M≥32` auto-dispatches to 5th-thread async HMX via zero-transpose online HVX dequant + UDMA `w_stage` + balanced K-tiling) + fused Bias/SiLU/2D-Residual SSA epilogue; GQA FlashAttention Decode (`vdeal`-tree + direct `Vhf×Vhf`); Fused QK-Norm + NeoX RoPE + KV-Cache Append |
| **H** | `lib/EmitGenericLoop.cpp` | Generic composable `scf.for` (`iter_args` + `scf.yield`) tile-loop emitter — lowers arbitrary new CommonIR loops to 4T `U=4` HVX with zero hardcoded op templates |

---

## 2. Directory Layout

```text
third_party/hexagon/
├── CMakeLists.txt                   # Hooked via FLAGTREE_BACKEND=hexagon
├── README.md                        # This document
├── include/hexagon/
│   ├── Passes.td / Passes.h         # MLIR pass definitions
│   └── TargetSpec.h                 # Multi-gen specs (v73-noieee, v73-ieee, v79, v81)
├── lib/
│   ├── TritonToHexagonCommonIRPass.cpp
│   ├── HexagonBundleVtcmHandoffPass.cpp
│   ├── HexagonEmitterCommon.h       # PR #1421 StructRegistry, HVX SF/QF32 SSA emitter, IR analysis
│   ├── EmitElemAndRow.cpp           # Topologies A & B
│   ├── EmitHmxAndFlash.cpp          # Topologies C & D
│   ├── EmitQuantAndAttn.cpp         # Topologies E, F & G
│   ├── EmitGenericLoop.cpp          # Topology H (generic scf.for)
│   └── CommonIRToHexagonCPass.cpp   # Pass driver
├── tools/
│   └── flagtree-hexagon-opt.cpp     # Standalone MLIR pass pipeline tool
├── runtime/
│   ├── hexagon_rt_abi.h             # Stable C ABI vtable between Layer 1 & Layer 2
│   ├── hexagon_isa_ops.h            # Pure register-level HVX/HMX/UDMA ISA primitives (0 QuRT/HAP)
│   ├── flagtree_hexagon_rt.cpp      # Layer-1 runtime host/cDSP bridge (QuRT/HMX/VTCM)
│   └── build_rt.sh                  # Cross-compiles libflagtree_hexagon_rt.so
├── backend/
│   ├── compiler.py                  # MLIR -> C++17 -> .so driver + strict binary audit
│   ├── hexagon_backend.py           # FlagTreeHexagonBackend + FlagMega asset bundle exporter
│   ├── driver.py                    # HexagonBundleDriver over FlagMega HexagonSession
│   ├── triton_jit.py                # Python @triton.jit AST -> TTIR frontend
│   └── compile_python_triton_demo.py
├── scripts/
│   └── build_and_test.sh            # One-command build, 21 lit tests, bundle export & 4-gen audit
├── test/
│   └── test_*.mlir                  # 21 MLIR FileCheck lit tests
└── benchmarks/
    └── bench_qcs8550_phase*.py      # Live QCS8550 verification & benchmark suites
```

---

## 3. Prerequisites

1. **Host MLIR / LLVM Toolchain** (same LLVM/MLIR build used by FlagTree, e.g. `~/.triton/llvm/llvm-*/lib/cmake/{llvm,mlir}` + `FileCheck`, CMake ≥ 3.20, Ninja, C++17 compiler).
2. **FLIR submodule** checked out at `FlagTree/third_party/flir` (requires `--tile-lower-structs="keep-for-c-emit=true"`).
3. **Optional — Hexagon Cross-Compilation (for Layer-2 `.so` & Layer-1 runtime)**:
   - `HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools` (for `hexagon-clang++`, `hexagon-llvm-objdump`, `hexagon-nm`)
   - `HEXAGON_SDK_ROOT=/path/to/HEXAGON_SDK` (only needed when rebuilding Layer-1 `libflagtree_hexagon_rt.so`)

---

## 4. Build, Test & Export Commands

### Quick Start (One Command)
```bash
# Host compiler + all 21 MLIR FileCheck lit tests (no Hexagon SDK required):
./FlagTree/third_party/hexagon/scripts/build_and_test.sh

# Full build + 21 lit + 12-kernel audited FlagMega asset bundle + 4-gen cross-compile audit:
HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools \
  ./FlagTree/third_party/hexagon/scripts/build_and_test.sh --with-dsp

# Also rebuild Layer-1 runtime libflagtree_hexagon_rt.so:
HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools \
HEXAGON_SDK_ROOT=/path/to/HEXAGON_SDK \
  ./FlagTree/third_party/hexagon/scripts/build_and_test.sh --with-dsp --with-rt
```

### Manual CMake Build (`FLAGTREE_BACKEND=hexagon`)
```bash
cmake -G Ninja -S FlagTree -B build \
  -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts \
  -DFLAGTREE_BACKEND=hexagon \
  -DLLVM_DIR=/path/to/llvm/lib/cmake/llvm \
  -DMLIR_DIR=/path/to/llvm/lib/cmake/mlir

ninja -C build flagtree-hexagon-opt
```

### Export FlagMega-Reusable Asset Bundle (`manifest.json` + Pure-ISA `.so`)
```bash
export HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools
python3 FlagTree/third_party/hexagon/backend/hexagon_backend.py \
  --target v73-noieee \
  --out build/flagmega_asset_bundle
```

The exported directory contains:
- `manifest.json` (kernel catalog, SHA256 digests, ABI buffer layout notes, binary audit status)
- `libflagtree_hexagon_rt.so` (Layer-1 runtime bridge)
- `kernels/libfthx_*.so` (12 audited pure-ISA Layer-2 operator binaries)
- `generated_cpp/*.cpp` (emitted C++17 sources for inspection)

### Running on Qualcomm QCS8550 via FlagMega `HexagonSession`
```bash
# On QCS8550 device (inside FlagMega runtime environment):
source /path/to/flagmega/run/env.sh
export ADSP_LIBRARY_PATH="/path/to/flagmega_asset_bundle/kernels;/path/to/flagmega_asset_bundle;${ADSP_LIBRARY_PATH:-}"
export FLAGTREE_BUNDLE_DIR="/path/to/flagmega_asset_bundle"
python3 third_party/hexagon/benchmarks/bench_qcs8550_phase5.py
```

Or programmatically from Python via `HexagonBundleDriver`:
```python
from driver import HexagonBundleDriver

with HexagonBundleDriver("/path/to/flagmega_asset_bundle") as drv:
    print(drv.list_kernels())
    drv.launch("quant_w4a16_bias_residual", [bX, bWq, bWs, bBias, bRes, bY, bDesc])
```

---

## 5. Multi-Generation Target Matrix

| Target Spec | `-march` | HVX Threads | Native IEEE HVX FP | Notes |
|---|---|---:|:---:|---|
| `v73-noieee` | `v73` | 4 | No (`-mno-hvx-ieee-fp`) | Qualcomm QCS8550; uses QFloat `Vqf32` state machine, 0 `vcvt` |
| `v73-ieee` | `v73` | 4 | Yes (`-mhvx-ieee-fp`) | Qualcomm QCS9075 |
| `v79` | `v79` | 4 | Yes (`-mhvx-ieee-fp`) | Next-gen Snapdragon cDSP |
| `v81` | `v81` | 6 | Yes (`-mhvx-ieee-fp`) | 6-thread HVX cDSP |

---

## 6. Verified Live QCS8550 Performance Snapshot (`v73-noieee`)

All numbers measured live on Qualcomm QCS8550 cDSP inside FlagMega `HexagonSession` from pure-ISA compiler-emitted `.so` kernels:

| Workload | Live QCS8550 Result | Accuracy (vs NumPy FP32) |
|---|---|---|
| **FP16 HMX Async GEMM (`512×2048²`)** | **7.228 TFLOPS** | `< 2.5e-3` |
| **FlashAttention Prefill (`H=8, S=1024, D=128`)** | **2.185 ms** (`1.966 TFLOPS` causal eq) | `max_err = 3.95e-4` |
| **W4A16 Hybrid-HMX Prefill (`512×9728×2560`, SAME weights as Decode)** | **3.884 ms (`6.566 TFLOPS`, 90.8% raw HMX)** | `max_err = 2.48e-3` |
| **W4A16 Decode (`M=1, 9728×2560`)** | **301.1 µs (`46.82 GB/s`)** | `max_err = 2.6e-6` (Q8_0) |
| **GQA FlashAttention Decode (`32Q/8KV, D=128, L=1024`)** | **229.6 µs (`18.41 GB/s`)** | `max_err = 1.46e-5` |
| **Generic `scf.for` Tile-Loop (`sum_k silu(X)*W + B`, `K=8, C=16384`)** | **58.2 µs (`20.28 GB/s`)** | `max_err = 1.81e-5` |
| **Qwen3-4B W4A16 Single-Layer Decode (36L proj., 10 dispatches)** | **`1.367 ms/L` → `20.3 tok/s` (`L=128`)**<br>**`1.601 ms/L` → `17.4 tok/s` (`L=1024`)**<br>**`1.857 ms/L` → `15.0 tok/s` (`L=2048`)** | **`cosine_sim = 0.999931`** (`L=512`) |
| **Qwen3-4B W4A16 Single-Layer Prefill (`S=512`, 36L proj.)** | **`29.30 ms/L` → `485.5 tok/s` (`1.055 s` TTFT)** | Per-op verified (`≤ 4.02e-3`) |
