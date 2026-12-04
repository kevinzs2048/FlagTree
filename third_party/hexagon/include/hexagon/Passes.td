//===- Passes.td - FlagTree Hexagon CommonIR pass definitions --*- tablegen -*-===//

#ifndef FLAGTREE_HEXAGON_PASSES_TD
#define FLAGTREE_HEXAGON_PASSES_TD

include "mlir/Pass/PassBase.td"

def TritonToHexagonCommonIR : Pass<"triton-to-hexagon-commonir", "mlir::ModuleOp"> {
  let summary = "Lower standard Triton IR (tt.*) to chip-neutral CommonIR (tile.*) for Hexagon";
  let description = [{
    Deterministically lowers standard `@triton.jit` functions (`tt.func`) into
    CommonIR (`tile.alloc`, `tile.copy`, `tile.to_tensor`, `tile.store_tensor`,
    `tile.reduce`, `tile.broadcast`, `tile.cube_launch`, `tile.set_flag`,
    `tile.wait_flag`) targeting Hexagon VTCM + HVX + HMX:
      - Distributes Triton program_id grid across `target.num_hvx_threads`
        with double-buffered UserDMA pipelines.
      - Deterministically auto-sub-tiles whenever a Triton BLOCK_SIZE exceeds
        `target.vtcm_usable_bytes / target.num_hvx_threads`.
      - Preserves explicit CommonIR (`tile.*`) functions untouched.
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"v73-noieee\"",
           "Hexagon target spec: v73-noieee, v73-ieee, v79, v81">,
    Option<"vtcmBudgetBytes", "vtcm-budget-bytes", "uint32_t", /*default=*/"0",
           "Override usable VTCM budget in bytes (0 = target default)">
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::tile::CommonIRDialect"
  ];
}

def HexagonBundleVtcmHandoff : Pass<"hexagon-bundle-vtcm-handoff", "mlir::ModuleOp"> {
  let summary = "Analyze multi-kernel CommonIR bundles and plan cross-op VTCM handoffs";
  let description = [{
    Detects multi-function CommonIR bundles (functions sharing a `tile.alloc`
    handoff buffer or annotated with `hexagon.bundle_group`) and computes
    cross-op VTCM liveness so intermediate tensors remain strictly in VTCM
    with zero intermediate DDR round-trip and a single FastRPC launch.
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"v73-noieee\"",
           "Hexagon target spec: v73-noieee, v73-ieee, v79, v81">
  ];
}

def CommonIRToHexagonC : Pass<"commonir-to-hexagon-c", "mlir::ModuleOp"> {
  let summary = "Pure-generative lowering from CommonIR (tile.*) + PR #1421 structs to Hexagon C++17";
  let description = [{
    Generates standalone, pure-ISA Hexagon C++17 operator source code directly
    from CommonIR (`tile.*`), Triton/Arith/Math/SCF SSA graphs, and preserved
    PR #1421 `!tile.struct` / `!tile.array` types:
      - ZERO operator-level microkernels (pure-generative fused HVX loops)
      - ZERO QuRT/HAP calls in generated operator code (uses Layer-1 rt vtable)
      - Automatic SF/QF32 register-state tracking & cancellation normalization
        on v73-noieee; native IEEE HVX on v73-ieee / v79 / v81
      - Cold-guarded scalar tails for arbitrary unaligned shapes
      - Pure-ISA HMX + 4T HVX vshuff online packing + 5th-thread async HVX||HMX
        overlap with compiler-generated fused SSA epilogue
      - Native C++ struct emission with static_assert(sizeof/offsetof) and
        automatic ARM64(64b) -> DSP(32b) dmabuf pointer relocation
  }];
  let options = [
    Option<"target", "target", "std::string", /*default=*/"\"v73-noieee\"",
           "Hexagon target spec: v73-noieee, v73-ieee, v79, v81">,
    Option<"outputFile", "output-file", "std::string", /*default=*/"\"\"",
           "Path to write generated C++17 file (empty = attach as module attr)">,
    Option<"asyncHmx", "async-hmx", "bool", /*default=*/"true",
           "Enable 5th-thread asynchronous HMX || 4T HVX overlap pipeline">
  ];
}

#endif // FLAGTREE_HEXAGON_PASSES_TD
