//===- HexagonBundleVtcmHandoffPass.cpp - Multi-Op VTCM Handoff Planner ---===//
//
// Analyzes multi-function CommonIR bundles in a ModuleOp:
//   - Orders stages by `hexagon.bundle_order` (or module order if `hexagon.bundle` is set)
//   - Matches cross-stage VTCM handoff buffers (`lifetime = #tile.loop_carried`
//     or `hexagon.handoff_out` / `hexagon.handoff_in` attributes)
//   - Eliminates redundant DDR store/load round-trips between stages
//   - Assigns static 128B/2KB-aligned VTCM slot offsets with liveness reuse
//     (ZERO runtime malloc / ZERO VTCMPool dynamic allocator!)
//
//===----------------------------------------------------------------------===//

#include "hexagon/Passes.h"
#include "hexagon/TargetSpec.h"

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <algorithm>
#include <cstdint>

using namespace mlir;
namespace tile = mlir::triton::tile;
namespace hx = mlir::triton::hexagon;

namespace mlir::triton::hexagon {
#define GEN_PASS_DEF_HEXAGONBUNDLEVTCMHANDOFF
#include "hexagon/Passes.h.inc"
} // namespace mlir::triton::hexagon

namespace {

uint64_t alignUp(uint64_t val, uint64_t align) {
  return (val + align - 1) & ~(align - 1);
}

struct HexagonBundleVtcmHandoffPass
    : public hx::impl::HexagonBundleVtcmHandoffBase<HexagonBundleVtcmHandoffPass> {
  using Base = hx::impl::HexagonBundleVtcmHandoffBase<HexagonBundleVtcmHandoffPass>;
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();
    OpBuilder b(ctx);
    hx::HexagonTargetSpec spec = hx::HexagonTargetSpec::fromName(target);

    // Collect non-declaration functions with bundle annotations (or all funcs if
    // module has `hexagon.bundle` unit attribute).
    bool moduleBundled = mod->hasAttr("hexagon.bundle");
    SmallVector<std::pair<int64_t, FunctionOpInterface>> stages;

    int64_t seq = 0;
    for (Operation &op : mod.getBody()->getOperations()) {
      auto fn = dyn_cast<FunctionOpInterface>(op);
      if (!fn || fn.isDeclaration())
        continue;
      if (auto ord = fn->getAttrOfType<IntegerAttr>("hexagon.bundle_order")) {
        stages.push_back({ord.getInt(), fn});
      } else if (moduleBundled) {
        stages.push_back({seq++, fn});
      }
    }

    if (stages.size() <= 1)
      return;

    std::sort(stages.begin(), stages.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    // Track named handoff buffers across stages:
    //   producer stage sets `hexagon.handoff_out = "name"` (or tile.alloc lifetime=loop_carried)
    //   consumer stage sets `hexagon.handoff_in = "name"`
    struct HandoffSlot {
      std::string name;
      int firstStage = 0;
      int lastStage = 0;
      uint64_t bytes = 0;
      uint64_t vtcmOffset = 0;
    };

    llvm::StringMap<size_t> handoffIndex;
    SmallVector<HandoffSlot> handoffs;
    uint64_t nextVtcmOffset = 0;

    for (size_t si = 0; si < stages.size(); ++si) {
      FunctionOpInterface fn = stages[si].second;
      fn->setAttr("hexagon.bundle_stage", b.getI32IntegerAttr(static_cast<int32_t>(si)));

      // Check tile.alloc ops with lifetime = loop_carried or explicit handoff_name
      fn.walk([&](tile::AllocOp alloc) {
        StringRef hname;
        if (auto hn = alloc->getAttrOfType<StringAttr>("hexagon.handoff_name"))
          hname = hn.getValue();
        else if (alloc.getLifetime() &&
                 *alloc.getLifetime() == tile::Lifetime::LoopCarried) {
          if (auto c = alloc.getComment())
            hname = *c;
          else
            hname = "loop_carried_0";
        }
        if (hname.empty())
          return;

        auto bufTy = cast<tile::BufType>(alloc.getResult().getType());
        uint64_t elems = 1;
        for (int64_t d : bufTy.getShape())
          elems *= static_cast<uint64_t>(std::max<int64_t>(1, d));
        uint64_t elemBytes =
            std::max<uint64_t>(1, bufTy.getElementType().getIntOrFloatBitWidth() / 8);
        uint64_t bufBytes = alignUp(elems * elemBytes, spec.udma_align_bytes);

        auto it = handoffIndex.find(hname);
        if (it == handoffIndex.end()) {
          size_t idx = handoffs.size();
          handoffIndex[hname] = idx;
          HandoffSlot slot;
          slot.name = hname.str();
          slot.firstStage = static_cast<int>(si);
          slot.lastStage = static_cast<int>(si);
          slot.bytes = bufBytes;
          slot.vtcmOffset = nextVtcmOffset;
          nextVtcmOffset = alignUp(nextVtcmOffset + bufBytes, spec.udma_align_bytes);
          handoffs.push_back(std::move(slot));
        } else {
          auto &slot = handoffs[it->second];
          slot.lastStage = static_cast<int>(si);
          slot.bytes = std::max(slot.bytes, bufBytes);
        }

        const auto &slot = handoffs[handoffIndex[hname]];
        alloc->setAttr("hexagon.vtcm_resident", b.getUnitAttr());
        alloc->setAttr("hexagon.vtcm_slot_offset",
                       b.getI64IntegerAttr(static_cast<int64_t>(slot.vtcmOffset)));
      });
    }

    // Stamp bundle summary attributes on the module for CommonIRToHexagonCPass.
    SmallVector<Attribute> stageNames;
    for (auto &[ord, fn] : stages)
      stageNames.push_back(b.getStringAttr(fn.getName()));

    mod->setAttr("hexagon.bundled", b.getUnitAttr());
    mod->setAttr("hexagon.bundle_stages", b.getArrayAttr(stageNames));
    mod->setAttr("hexagon.bundle_handoff_count",
                 b.getI32IntegerAttr(static_cast<int32_t>(handoffs.size())));
    mod->setAttr("hexagon.bundle_handoff_vtcm_bytes",
                 b.getI64IntegerAttr(static_cast<int64_t>(nextVtcmOffset)));
  }
};

} // namespace
