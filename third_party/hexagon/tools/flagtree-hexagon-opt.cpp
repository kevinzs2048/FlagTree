//===- flagtree-hexagon-opt.cpp - FlagTree Hexagon MLIR optimizer/codegen -===//
//
// Standalone MLIR driver for the FlagTree CommonIR -> Hexagon C++17 backend.
// Registers Triton, FLIR CommonIR (tile), standard MLIR dialects, FLIR
// transforms (including tile-lower-structs with keep-for-c-emit), and all
// Hexagon CommonIR passes.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Passes.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir-ext/Dialect/CommonIR/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<
      mlir::arith::ArithDialect,
      mlir::cf::ControlFlowDialect,
      mlir::func::FuncDialect,
      mlir::index::IndexDialect,
      mlir::math::MathDialect,
      mlir::memref::MemRefDialect,
      mlir::scf::SCFDialect,
      mlir::tensor::TensorDialect,
      mlir::ub::UBDialect,
      mlir::triton::TritonDialect,
      mlir::triton::tile::CommonIRDialect>();

  mlir::registerCanonicalizerPass();
  mlir::registerCSEPass();
  mlir::triton::registerTritonPasses();
  mlir::triton::tile::registerCommonIRTransformsPasses();
  mlir::triton::hexagon::registerHexagonPasses();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "FlagTree Hexagon CommonIR optimizer & C++17 codegen\n",
                        registry));
}
