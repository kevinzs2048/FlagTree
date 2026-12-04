//===- Passes.h - FlagTree Hexagon CommonIR passes --------------*- C++ -*-===//

#ifndef FLAGTREE_HEXAGON_PASSES_H
#define FLAGTREE_HEXAGON_PASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <memory>
#include <string>

namespace mlir::triton::hexagon {

#define GEN_PASS_DECL
#include "hexagon/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "hexagon/Passes.h.inc"

} // namespace mlir::triton::hexagon

#endif // FLAGTREE_HEXAGON_PASSES_H
