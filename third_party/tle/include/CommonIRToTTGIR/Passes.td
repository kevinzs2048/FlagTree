#ifndef TRITON_TLE_COMMON_IR_TO_TTGIR_PASSES
#define TRITON_TLE_COMMON_IR_TO_TTGIR_PASSES

include "mlir/Pass/PassBase.td"

def TleCommonIRToTTGIR : Pass<"convert-common-ir-to-ttgir", "mlir::ModuleOp"> {
  let summary = "convert GPU CommonIR buffers to TritonGPU descriptors";
  let options = [Option<"enableAsyncCopy", "enable-async-copy", "bool", "false",
                        "Use native async global-to-shared copies on SM80+">];
  let description = [{
    Converts the target-independent CommonIR produced by tle.gpu primitives into
    the TritonGPU descriptor form. In particular, tile.alloc becomes
    ttg.local_alloc with a ttg.memdesc result. Temporary CommonIR buffer bridges
    are resolved to that descriptor before existing TLE operations are lowered.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::tile::CommonIRDialect"];
}

def TleSelectAutoSharedLayout
    : Pass<"tle-select-auto-shared-layout", "mlir::ModuleOp"> {
  let summary = "pick consumer-driven shared layouts for tle.auto_shared_layout allocations";
  let description = [{
    Runs after the backend has chosen dot operand encodings. For every
    ttg.local_alloc tagged `tle.auto_shared_layout` whose loads all feed the
    same dot operand, replaces the frontend placeholder layout with
    SwizzledSharedEncodingAttr::get(dotOperandEncoding, ...), i.e. the layout
    the backend's own pipeliner composes for that operand. Allocations with
    other users are left unchanged.
  }];
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
}

#endif
