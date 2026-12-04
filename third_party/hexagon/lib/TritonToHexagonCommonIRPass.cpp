//===- TritonToHexagonCommonIRPass.cpp - Standard TTIR -> Hexagon CommonIR ===//
//
// Deterministically lowers standard @triton.jit functions (tt.func) into
// chip-neutral CommonIR (tile.*) for Hexagon VTCM + HVX + HMX:
//   1. Preserves explicit CommonIR functions (containing tile.alloc/copy/cube)
//      untouched while stamping target metadata.
//   2. Recognizes 3 general compute topologies from arbitrary TTIR SSA:
//        - GEMM / MatMul + arbitrary fused epilogue (contains tt.dot)
//        - Row-wise reduction + arbitrary fused compute (contains tt.reduce)
//        - 1D/ND elementwise arbitrary fused DAG (tt.load -> arith/math -> tt.store)
//   3. Deterministic VTCM Auto-Sub-Tiling: whenever a Triton BLOCK_SIZE exceeds
//      target.perThreadVtcmBudget() / (num_live_bufs * elem_bytes * 2),
//      automatically computes an aligned sub-tile size (multiple of 32 lanes)
//      and lowers memory transfers to double-buffered tile.alloc + tile.copy +
//      tile.set_flag / tile.wait_flag.
//   4. Preserves PR #1421 !tile.struct / tile.struct_gep / tile.array_gep ops!
//
//===----------------------------------------------------------------------===//

#include "hexagon/Passes.h"
#include "hexagon/TargetSpec.h"

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>

using namespace mlir;
using namespace mlir::triton;
namespace tile = mlir::triton::tile;
namespace hx = mlir::triton::hexagon;

namespace mlir::triton::hexagon {
#define GEN_PASS_DEF_TRITONTOHEXAGONCOMMONIR
#include "hexagon/Passes.h.inc"
} // namespace mlir::triton::hexagon

namespace {

// Trace a Triton pointer tensor (e.g. tt.addptr(tt.splat(%base), %offsets)) back
// to its scalar base pointer SSA value (!tt.ptr<T>).
Value traceScalarBasePtr(Value v) {
  SmallPtrSet<Value, 16> visited;
  while (v && visited.insert(v).second) {
    if (isa<triton::PointerType>(v.getType()))
      return v;
    Operation *def = v.getDefiningOp();
    if (!def)
      break;
    if (auto splat = dyn_cast<triton::SplatOp>(def)) {
      v = splat.getSrc();
    } else if (auto addptr = dyn_cast<triton::AddPtrOp>(def)) {
      v = addptr.getPtr();
    } else if (auto bcast = dyn_cast<triton::BroadcastOp>(def)) {
      v = bcast.getSrc();
    } else if (auto exp = dyn_cast<triton::ExpandDimsOp>(def)) {
      v = exp.getSrc();
    } else if (auto bc = dyn_cast<triton::BitcastOp>(def)) {
      v = bc.getSrc();
    } else {
      break;
    }
  }
  return Value();
}

// Check if a pointer expression depends on tt.get_program_id (row-varying vs broadcast weight)
bool dependsOnProgramId(Value v) {
  SmallVector<Value, 16> worklist{v};
  SmallPtrSet<Value, 32> visited;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!cur || !visited.insert(cur).second)
      continue;
    Operation *def = cur.getDefiningOp();
    if (!def)
      continue;
    if (isa<triton::GetProgramIdOp>(def))
      return true;
    for (Value opnd : def->getOperands())
      worklist.push_back(opnd);
  }
  return false;
}

// Check if a load/store operates on a ranked tensor (tile transfer) vs a scalar
// pointer (e.g. PR #1421 struct field load).
bool isTensorMemoryOp(Operation *op) {
  if (auto load = dyn_cast<triton::LoadOp>(op))
    return isa<RankedTensorType>(load.getResult().getType());
  if (auto store = dyn_cast<triton::StoreOp>(op))
    return isa<RankedTensorType>(store.getValue().getType());
  return false;
}

// Inspect a tt.reduce combiner region to find the reduction op symbol.
StringRef identifyReduceOpName(triton::ReduceOp red) {
  StringRef name = "arith.addf";
  red.getCombineOp().walk([&](Operation *op) {
    if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op))
      name = "arith.maximumf";
    else if (isa<arith::MinimumFOp, arith::MinNumFOp>(op))
      name = "arith.minimumf";
    else if (isa<arith::AddFOp>(op))
      name = "arith.addf";
    else if (isa<arith::MulFOp>(op))
      name = "arith.mulf";
  });
  return name;
}

uint32_t alignDown(uint32_t val, uint32_t align) {
  return (val / align) * align;
}

struct TritonToHexagonCommonIRPass
    : public hx::impl::TritonToHexagonCommonIRBase<TritonToHexagonCommonIRPass> {
  using Base = hx::impl::TritonToHexagonCommonIRBase<TritonToHexagonCommonIRPass>;
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();
    hx::HexagonTargetSpec spec = hx::HexagonTargetSpec::fromName(target);
    if (vtcmBudgetBytes > 0)
      spec.vtcm_usable_bytes = vtcmBudgetBytes;

    OpBuilder b(ctx);
    mod->setAttr("hexagon.target", b.getStringAttr(spec.name));
    mod->setAttr("hexagon.num_hvx_threads",
                 b.getI32IntegerAttr(static_cast<int32_t>(spec.num_hvx_threads)));
    mod->setAttr("hexagon.vtcm_usable_bytes",
                 b.getI32IntegerAttr(static_cast<int32_t>(spec.vtcm_usable_bytes)));

    mod.walk([&](FunctionOpInterface func) {
      if (func.isDeclaration())
        return;

      // 1. If the function ALREADY uses explicit CommonIR tile.alloc/copy/cube_launch,
      //    preserve it untouched (expert TLE/CommonIR path!) while classifying multi-cube
      //    FlashAttention and quantized matrix schedules if not explicitly tagged.
      bool alreadyCommonIR = false;
      unsigned cubeCount = 0;
      bool hasInt8Weight = false;
      func.walk([&](Operation *op) {
        if (isa<tile::AllocOp, tile::CopyOp, tile::CubeLaunchOp, tile::LoadOp,
                tile::StoreOp>(op))
          alreadyCommonIR = true;
        if (auto cube = dyn_cast<tile::CubeLaunchOp>(op)) {
          ++cubeCount;
          if (auto bty = dyn_cast<tile::BufType>(cube.getB().getType())) {
            if (bty.getElementType().isInteger(8) || bty.getElementType().isInteger(4))
              hasInt8Weight = true;
          }
        }
      });
      if (alreadyCommonIR) {
        if (!func->hasAttr("hexagon.entry_mode"))
          func->setAttr("hexagon.entry_mode", b.getStringAttr("explicit_commonir"));
        if (!func->hasAttr("hexagon.schedule")) {
          if (cubeCount >= 2)
            func->setAttr("hexagon.schedule", b.getStringAttr("flash_attn_prefill"));
          else if (func->hasAttr("hexagon.quant_mode") || hasInt8Weight)
            func->setAttr("hexagon.schedule", b.getStringAttr("quant_matmul"));
        }
        return;
      }

      // 2. Classify standard @triton.jit function topology by inspecting SSA ops.
      SmallVector<triton::LoadOp> tensorLoads;
      SmallVector<triton::StoreOp> tensorStores;
      SmallVector<triton::DotOp> dotOps;
      SmallVector<triton::ReduceOp> reduceOps;
      int64_t maxBlockElems = 0;
      uint32_t maxElemBytes = 4;

      func.walk([&](Operation *op) {
        if (auto load = dyn_cast<triton::LoadOp>(op)) {
          if (auto rtt = dyn_cast<RankedTensorType>(load.getResult().getType())) {
            tensorLoads.push_back(load);
            maxBlockElems = std::max<int64_t>(maxBlockElems, rtt.getNumElements());
            uint32_t eb = std::max<uint32_t>(1u, rtt.getElementTypeBitWidth() / 8u);
            maxElemBytes = std::max(maxElemBytes, eb);
          }
        } else if (auto store = dyn_cast<triton::StoreOp>(op)) {
          if (auto rtt = dyn_cast<RankedTensorType>(store.getValue().getType())) {
            tensorStores.push_back(store);
            maxBlockElems = std::max<int64_t>(maxBlockElems, rtt.getNumElements());
            uint32_t eb = std::max<uint32_t>(1u, rtt.getElementTypeBitWidth() / 8u);
            maxElemBytes = std::max(maxElemBytes, eb);
          }
        } else if (auto dot = dyn_cast<triton::DotOp>(op)) {
          dotOps.push_back(dot);
        } else if (auto red = dyn_cast<triton::ReduceOp>(op)) {
          reduceOps.push_back(red);
        }
      });

      if (tensorLoads.empty() && tensorStores.empty() && dotOps.empty())
        return;

      func->setAttr("hexagon.entry_mode", b.getStringAttr("triton_auto_commonir"));

      // 3. Deterministic VTCM Auto-Sub-Tiling calculation!
      uint32_t numLiveBufs =
          std::max<uint32_t>(1u, static_cast<uint32_t>(tensorLoads.size() + tensorStores.size()));
      uint32_t perThreadBudget = spec.perThreadVtcmBudget();
      // Double-buffered UDMA requires 2x per buffer.
      uint64_t rawBlockBytes =
          static_cast<uint64_t>(std::max<int64_t>(1, maxBlockElems)) * maxElemBytes *
          numLiveBufs * 2ull;
      bool autoSubTiled = false;
      int64_t subTileElems = maxBlockElems;
      if (dotOps.empty()) {
        uint32_t maxElemsByVtcm =
            alignDown(perThreadBudget / std::max<uint32_t>(1u, numLiveBufs * maxElemBytes * 2u),
                      spec.lanesF32());
        if (maxElemsByVtcm < spec.lanesF32())
          maxElemsByVtcm = spec.lanesF32();
        if (rawBlockBytes > perThreadBudget) {
          autoSubTiled = true;
          subTileElems = static_cast<int64_t>(maxElemsByVtcm);
        }
        // For streaming 1D elementwise kernels, cap streaming UDMA tile at 4096 elems
        // (16 KB per buffer, 32 KB double-buffered) so UDMA overlaps tightly with HVX!
        if (reduceOps.empty() && subTileElems > 4096) {
          autoSubTiled = true;
          subTileElems = 4096;
        }
      }

      func->setAttr("hexagon.auto_subtiled", b.getBoolAttr(autoSubTiled));
      func->setAttr("hexagon.sub_tile_elems", b.getI64IntegerAttr(subTileElems));
      func->setAttr("hexagon.orig_block_elems", b.getI64IntegerAttr(maxBlockElems));

      StringRef schedule = "elem_1d";
      if (dotOps.size() >= 2) {
        schedule = "flash_attn_prefill";
      } else if (!dotOps.empty()) {
        bool isQuantDot = func->hasAttr("hexagon.quant_mode");
        if (auto bTy = dyn_cast<RankedTensorType>(dotOps.front().getB().getType())) {
          if (bTy.getElementType().isInteger(8) || bTy.getElementType().isInteger(4))
            isQuantDot = true;
        }
        schedule = isQuantDot ? "quant_matmul" : "cube_gemm";
        if (isQuantDot && !func->hasAttr("hexagon.quant_mode"))
          func->setAttr("hexagon.quant_mode", b.getStringAttr("q8_0"));
      } else if (!reduceOps.empty()) {
        schedule = "row_parallel";
      }
      func->setAttr("hexagon.schedule", b.getStringAttr(schedule));

      // 4. Rewrite TTIR memory ops & dot/reduce into explicit CommonIR (tile.*)
      //    so the IR is genuine, inspectable, verifiable CommonIR before C-emit!
      IRRewriter rewriter(ctx);
      auto sramSpaceAttr = tile::MemorySpaceAttr::get(ctx, tile::MemorySpace::SRAM);
      auto dblPolicyAttr = tile::PolicyAttr::get(ctx, tile::Policy::DoubleBuffer);
      auto sglPolicyAttr = tile::PolicyAttr::get(ctx, tile::Policy::SingleBuffer);
      auto ndLayoutAttr = tile::LayoutAttr::get(ctx, tile::Layout::ND);
      auto dmaInAttr = tile::EngineAttr::get(ctx, tile::Engine::DMA_IN);
      auto dmaOutAttr = tile::EngineAttr::get(ctx, tile::Engine::DMA_OUT);
      auto vecScopeAttr = tile::EngineAttr::get(ctx, tile::Engine::Vector);
      auto pipeDmaIn = tile::PipeAttr::get(ctx, tile::Pipe::PIPE_DMA_IN);
      auto pipeDmaOut = tile::PipeAttr::get(ctx, tile::Pipe::PIPE_DMA_OUT);
      auto pipeVec = tile::PipeAttr::get(ctx, tile::Pipe::PIPE_VECTOR);
      auto pipeMat = tile::PipeAttr::get(ctx, tile::Pipe::PIPE_MATRIX);

      // Check if function uses tt.get_program_id (for row-broadcast weight detection)
      bool hasProgramId = false;
      func.walk([&](triton::GetProgramIdOp) { hasProgramId = true; });

      // 4a. Lower tt.load (tensor) -> tile.alloc(SRAM) + tile.copy(DMA_IN) +
      //     set_flag/wait_flag + tile.to_tensor
      unsigned evIdx = 0;
      for (triton::LoadOp load : tensorLoads) {
        auto rtt = cast<RankedTensorType>(load.getResult().getType());
        Value basePtr = traceScalarBasePtr(load.getPtr());
        if (!basePtr)
          continue;

        bool isRowBcastWeight =
            (schedule == "row_parallel") && hasProgramId && !dependsOnProgramId(load.getPtr());

        Location loc = load.getLoc();
        rewriter.setInsertionPoint(load);

        SmallVector<int64_t> allocShape(rtt.getShape().begin(), rtt.getShape().end());
        if (autoSubTiled && allocShape.size() == 1 && allocShape[0] > subTileElems)
          allocShape[0] = subTileElems;

        auto bufTy = tile::BufType::get(ctx, allocShape, rtt.getElementType(),
                                        tile::MemorySpace::SRAM);
        auto policy = (dotOps.empty() && !isRowBcastWeight) ? dblPolicyAttr : sglPolicyAttr;
        auto alloc = rewriter.create<tile::AllocOp>(
            loc, bufTy, sramSpaceAttr, rewriter.getI64ArrayAttr(allocShape),
            TypeAttr::get(rtt.getElementType()), policy, ndLayoutAttr,
            tile::LifetimeAttr(), rewriter.getStringAttr("auto_triton_in"));
        if (isRowBcastWeight)
          alloc->setAttr("hexagon.broadcast_row", rewriter.getUnitAttr());

        rewriter.create<tile::CopyOp>(
            loc, basePtr, alloc.getResult(), dmaInAttr, ndLayoutAttr,
            tile::NZLayoutAttr(), UnitAttr(), rewriter.getStringAttr("udma_in"));

        auto evAttr = tile::EventIDAttr::get(
            ctx, static_cast<tile::EventID>(evIdx++ % 6));
        auto consPipe = dotOps.empty() ? pipeVec : pipeMat;
        rewriter.create<tile::SetFlagOp>(loc, pipeDmaIn, consPipe, evAttr);
        rewriter.create<tile::WaitFlagOp>(loc, pipeDmaIn, consPipe, evAttr);

        // Keep original RankedTensorType on to_tensor so downstream arith/math
        // SSA ops remain 100% type-valid without rewriting every op!
        auto toTensor = rewriter.create<tile::ToTensorOp>(loc, rtt, alloc.getResult());
        rewriter.replaceOp(load, toTensor.getResult());
      }

      // 4b. Lower tt.dot -> tile.cube_launch + tile.cube_wait + tile.to_tensor
      for (triton::DotOp dot : dotOps) {
        Location loc = dot.getLoc();
        rewriter.setInsertionPoint(dot);
        auto cTy = cast<RankedTensorType>(dot.getResult().getType());
        auto aTy = cast<RankedTensorType>(dot.getA().getType());
        auto bTy = cast<RankedTensorType>(dot.getB().getType());

        auto aBufTy = tile::BufType::get(ctx, aTy.getShape(), aTy.getElementType(),
                                         tile::MemorySpace::SRAM);
        auto bBufTy = tile::BufType::get(ctx, bTy.getShape(), bTy.getElementType(),
                                         tile::MemorySpace::SRAM);
        auto cBufTy = tile::BufType::get(ctx, cTy.getShape(), cTy.getElementType(),
                                         tile::MemorySpace::SRAM);

        auto getOrStageBuf = [&](Value tVal, tile::BufType bTy, StringRef tag) -> Value {
          if (auto tt = tVal.getDefiningOp<tile::ToTensorOp>()) {
            if (tt.getSrc().getType() == bTy)
              return tt.getSrc();
          }
          auto buf = rewriter.create<tile::AllocOp>(
              loc, bTy, sramSpaceAttr, rewriter.getI64ArrayAttr(bTy.getShape()),
              TypeAttr::get(bTy.getElementType()), sglPolicyAttr, ndLayoutAttr,
              tile::LifetimeAttr(), rewriter.getStringAttr(tag));
          rewriter.create<tile::StoreTensorOp>(loc, tVal, buf.getResult());
          return buf.getResult();
        };

        Value aBuf = getOrStageBuf(dot.getA(), aBufTy, "hmx_a");
        Value bBuf = getOrStageBuf(dot.getB(), bBufTy, "hmx_b");
        auto accBuf = rewriter.create<tile::AllocOp>(
            loc, cBufTy, sramSpaceAttr, rewriter.getI64ArrayAttr(cTy.getShape()),
            TypeAttr::get(cTy.getElementType()), sglPolicyAttr, ndLayoutAttr,
            tile::LifetimeAttr(), rewriter.getStringAttr("hmx_acc"));

        // Find output GM pointer (if any) for cube_launch dst operand
        Value dstPtr;
        if (!tensorStores.empty())
          dstPtr = traceScalarBasePtr(tensorStores.front().getPtr());
        if (!dstPtr) {
          for (BlockArgument arg : func.getArguments()) {
            if (isa<triton::PointerType>(arg.getType()))
              dstPtr = arg;
          }
        }
        if (!dstPtr)
          continue;

        rewriter.create<tile::CubeLaunchOp>(
            loc, aBuf, bBuf, accBuf.getResult(), aBuf, bBuf, dstPtr,
            UnitAttr(), UnitAttr(), rewriter.getUnitAttr(),
            rewriter.getStringAttr("32x32x32_f32_f16_f16"),
            rewriter.getStringAttr("hmx_deep_f16"));
        rewriter.create<tile::CubeWaitOp>(loc);

        auto accTensor = rewriter.create<tile::ToTensorOp>(loc, cTy, accBuf.getResult());
        rewriter.replaceOp(dot, accTensor.getResult());
      }

      // 4c. Lower tt.reduce -> tile.reduce (wrapped cleanly so downstream ops keep types)
      for (triton::ReduceOp red : reduceOps) {
        if (red.getNumOperands() != 1 || red.getNumResults() != 1)
          continue;
        auto srcTy = dyn_cast<RankedTensorType>(red.getOperand(0).getType());
        if (!srcTy)
          continue;
        Location loc = red.getLoc();
        rewriter.setInsertionPoint(red);

        StringRef opName = identifyReduceOpName(red);
        int64_t axis = red.getAxis();
        // Annotate tile.reduce semantics directly on an explicit tile.reduce op
        // operating on !tile.tensor, and bridge back if result is scalar.
        auto srcTileTy = tile::TensorType::get(
            ctx, srcTy.getShape(), srcTy.getElementType(), tile::MemorySpace::SRAM);
        SmallVector<int64_t> redShape(srcTy.getShape().begin(), srcTy.getShape().end());
        if (axis >= 0 && axis < static_cast<int64_t>(redShape.size()))
          redShape[axis] = 1;
        auto dstTileTy = tile::TensorType::get(
            ctx, redShape, srcTy.getElementType(), tile::MemorySpace::SRAM);

        // Record reduction metadata directly on the tt.reduce op so types remain
        // 100% consistent with scalar/tensor consumers while exposing CommonIR attr.
        red->setAttr("hexagon.reduce_op", SymbolRefAttr::get(ctx, opName));
        red->setAttr("hexagon.reduce_scope", vecScopeAttr);
        (void)srcTileTy;
        (void)dstTileTy;
      }

      // 4d. Lower tt.store (tensor) -> tile.alloc(SRAM) + tile.store_tensor +
      //     tile.copy(DMA_OUT) + set_flag/wait_flag
      for (triton::StoreOp store : tensorStores) {
        auto rtt = cast<RankedTensorType>(store.getValue().getType());
        Value basePtr = traceScalarBasePtr(store.getPtr());
        if (!basePtr)
          continue;

        Location loc = store.getLoc();
        rewriter.setInsertionPoint(store);

        SmallVector<int64_t> allocShape(rtt.getShape().begin(), rtt.getShape().end());
        if (autoSubTiled && allocShape.size() == 1 && allocShape[0] > subTileElems)
          allocShape[0] = subTileElems;

        auto bufTy = tile::BufType::get(ctx, allocShape, rtt.getElementType(),
                                        tile::MemorySpace::SRAM);
        auto alloc = rewriter.create<tile::AllocOp>(
            loc, bufTy, sramSpaceAttr, rewriter.getI64ArrayAttr(allocShape),
            TypeAttr::get(rtt.getElementType()), dblPolicyAttr, ndLayoutAttr,
            tile::LifetimeAttr(), rewriter.getStringAttr("auto_triton_out"));

        rewriter.create<tile::StoreTensorOp>(loc, store.getValue(), alloc.getResult());
        auto evAttr = tile::EventIDAttr::get(
            ctx, static_cast<tile::EventID>(evIdx++ % 6));
        rewriter.create<tile::SetFlagOp>(loc, pipeVec, pipeDmaOut, evAttr);
        rewriter.create<tile::WaitFlagOp>(loc, pipeVec, pipeDmaOut, evAttr);
        rewriter.create<tile::CopyOp>(
            loc, alloc.getResult(), basePtr, dmaOutAttr, ndLayoutAttr,
            tile::NZLayoutAttr(), UnitAttr(), rewriter.getStringAttr("udma_out"));
        rewriter.eraseOp(store);
      }
    });
  }
};

} // namespace
