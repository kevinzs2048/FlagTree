// MIT License
//
// Copyright (c) 2025 The FlagOS Contributors

// Select a consumer-driven shared-memory layout for TLE/CommonIR buffers whose
// layout was left to the compiler (tle.gpu.alloc(..., layout=None)).
//
// The frontend cannot pick a good swizzle: it depends on the MMA encoding that
// the backend's accelerate-matmul pass chooses later. The frontend therefore
// emits a placeholder layout and tags the allocation with
// `tle.auto_shared_layout`. After the backend has selected the dot operand
// encodings, this pass replaces the placeholder with the layout the backend's
// own pipeliner would compose for the same operand
// (SwizzledSharedEncodingAttr::get(dotOperandEncoding, ...), which dispatches
// to AMD MFMA/WMMA and NVIDIA MMAv2/v3 rules).
//
// The rewrite is purely physical: every access goes through local_load /
// local_store / async copies whose lowering follows the memdesc type, so the
// program semantics are unchanged. Allocations with any other kind of user are
// left untouched.

#include "tle/include/CommonIRToTTGIR/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tle-select-auto-shared-layout"

namespace mlir::triton {

#define GEN_PASS_DEF_TLESELECTAUTOSHAREDLAYOUT
#include "tle/include/CommonIRToTTGIR/Passes.h.inc"

namespace {

namespace ttg = mlir::triton::gpu;

constexpr llvm::StringLiteral kAutoSharedLayoutAttr("tle.auto_shared_layout");

// The dot operand encoding a local_load result is consumed in, either directly
// or through one convert_layout.
static ttg::DotOperandEncodingAttr getConsumedDotEncoding(ttg::LocalLoadOp load) {
  auto type = cast<RankedTensorType>(load.getType());
  if (auto enc = dyn_cast<ttg::DotOperandEncodingAttr>(type.getEncoding()))
    return enc;
  if (!load->hasOneUse())
    return {};
  auto cvt = dyn_cast<ttg::ConvertLayoutOp>(*load->getUsers().begin());
  if (!cvt)
    return {};
  return dyn_cast<ttg::DotOperandEncodingAttr>(cvt.getType().getEncoding());
}

struct AllocUses {
  SmallVector<Value> memdescs; // alloc result followed by every view result
  SmallVector<ttg::LocalLoadOp> loads;
  bool hasAsyncCopy = false;
};

// Collect the alloc and its views. Fails on any user this pass cannot prove to
// be layout agnostic (calls, region-carried descriptors, transposes, ...).
static LogicalResult collectUses(ttg::LocalAllocOp alloc, AllocUses &uses) {
  SmallVector<Value> worklist{alloc.getResult()};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    uses.memdescs.push_back(value);
    for (Operation *user : value.getUsers()) {
      if (isa<ttg::MemDescIndexOp, ttg::MemDescSubsliceOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (auto load = dyn_cast<ttg::LocalLoadOp>(user)) {
        uses.loads.push_back(load);
        continue;
      }
      if (isa<ttg::AsyncCopyGlobalToLocalOp>(user)) {
        uses.hasAsyncCopy = true;
        continue;
      }
      if (isa<ttg::LocalStoreOp, ttg::LocalDeallocOp>(user))
        continue;
      LLVM_DEBUG(llvm::dbgs() << "unsupported user: " << *user << "\n");
      return failure();
    }
  }
  return success();
}

// Rebuild `encoding` for a memdesc of `rank` dims from the rank-2 operand
// layout: same swizzle, trailing two dims ordered as in the operand, leading
// (stage) dims slowest.
static Attribute makeEncoding(ttg::SwizzledSharedEncodingAttr operandLayout,
                              ttg::MemDescType type) {
  unsigned rank = type.getRank();
  if (rank == 2 && ttg::getCTALayout(type.getEncoding()) ==
                       operandLayout.getCTALayout())
    return operandLayout;
  SmallVector<unsigned> order;
  for (unsigned dim : operandLayout.getOrder())
    order.push_back(dim + rank - 2);
  for (int dim = static_cast<int>(rank) - 3; dim >= 0; --dim)
    order.push_back(dim);
  return ttg::SwizzledSharedEncodingAttr::get(
      type.getContext(), operandLayout.getVec(), operandLayout.getPerPhase(),
      operandLayout.getMaxPhase(), order,
      ttg::getCTALayout(type.getEncoding()));
}

static void selectLayout(ttg::LocalAllocOp alloc) {
  auto allocType = alloc.getType();
  AllocUses uses;
  if (allocType.getRank() < 2 || failed(collectUses(alloc, uses)) ||
      uses.loads.empty())
    return;

  ttg::DotOperandEncodingAttr dotEnc;
  RankedTensorType operandType;
  for (ttg::LocalLoadOp load : uses.loads) {
    auto enc = getConsumedDotEncoding(load);
    auto type = cast<RankedTensorType>(load.getType());
    if (!enc || type.getRank() != 2)
      return;
    if (dotEnc && (enc != dotEnc || type.getShape() != operandType.getShape()))
      return;
    dotEnc = enc;
    operandType = type;
  }

  // Trailing-two-dim order of the placeholder (row-major by default).
  auto oldOrder = ttg::getOrder(
      cast<ttg::SharedEncodingTrait>(allocType.getEncoding()),
      allocType.getShape());
  SmallVector<unsigned> order;
  unsigned base = allocType.getRank() - 2;
  for (unsigned dim : oldOrder)
    if (dim >= base)
      order.push_back(dim - base);

  auto operandLayout = ttg::SwizzledSharedEncodingAttr::get(
      alloc.getContext(), dotEnc, operandType.getShape(), order,
      ttg::getCTALayout(operandType.getEncoding()),
      operandType.getElementType().getIntOrFloatBitWidth());
  LLVM_DEBUG(llvm::dbgs() << "selected " << operandLayout << " for " << alloc
                          << "\n");
  // Direct-to-LDS async copies need a layout the copy can write coalesced
  // (the native pipeliner prefers padded layouts there); do not hand them an
  // MMA swizzle this pass has not checked against the copy.
  if (uses.hasAsyncCopy && operandLayout.getMaxPhase() != 1)
    return;

  SmallVector<Type> oldTypes;
  for (Value value : uses.memdescs) {
    auto type = cast<ttg::MemDescType>(value.getType());
    oldTypes.push_back(type);
    value.setType(ttg::MemDescType::get(
        type.getShape(), type.getElementType(),
        makeEncoding(operandLayout, type), type.getMemorySpace(),
        type.getMutableMemory(), type.getAllocShape()));
  }

  // A swizzled layout restricts which subslices are legal ("may not split
  // along the swizzling pattern"). Re-verify the views under the new layout
  // and keep the placeholder if any of them no longer holds.
  bool viewsValid = true;
  {
    ScopedDiagnosticHandler silence(alloc.getContext(),
                                    [](Diagnostic &) { return success(); });
    for (Value value : uses.memdescs)
      if (auto slice = value.getDefiningOp<ttg::MemDescSubsliceOp>())
        if (failed(mlir::verify(slice, /*verifyRecursively=*/false)))
          viewsValid = false;
  }
  if (!viewsValid) {
    LLVM_DEBUG(llvm::dbgs() << "keeping placeholder: a subslice would split "
                               "the selected swizzle pattern\n");
    for (auto [value, type] : llvm::zip(uses.memdescs, oldTypes))
      value.setType(type);
    return;
  }
  alloc->removeAttr(kAutoSharedLayoutAttr);
}

class SelectAutoSharedLayoutPass
    : public impl::TleSelectAutoSharedLayoutBase<SelectAutoSharedLayoutPass> {
public:
  void runOnOperation() override {
    SmallVector<ttg::LocalAllocOp> allocs;
    getOperation().walk([&](ttg::LocalAllocOp alloc) {
      if (alloc->hasAttr(kAutoSharedLayoutAttr))
        allocs.push_back(alloc);
    });
    for (ttg::LocalAllocOp alloc : allocs)
      selectLayout(alloc);
  }
};

} // namespace
} // namespace mlir::triton
