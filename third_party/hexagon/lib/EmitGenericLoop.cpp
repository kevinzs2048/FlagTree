//===- EmitGenericLoop.cpp - Topology H: Generic Composable scf.for Tile-Loop Emitter ===//
#include "HexagonEmitterCommon.h"

namespace mlir::triton::hexagon::emitter {

// ============================================================================
// 6F. Emit Topology H: Generic Composable scf.for Tile-Loop Emitter
//     - Lowers ANY CommonIR scf.for (with iter_args + scf.yield) + arbitrary
//       inside-loop & post-loop SSA graphs via HvxSsaEmitter (U=4 + U=1 tail!)
//     - 4T HVX parallel outer vector grid + l2fetch next-slice prefetch + v_store_nt
// ============================================================================
void emitGenericTileLoopKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                                      const hx::HexagonTargetSpec &spec) {
  scf::ForOp loopOp = st.loopOp;
  const uint32_t nIn = static_cast<uint32_t>(st.inputs.size());
  const uint32_t nOut = static_cast<uint32_t>(st.outputs.size());
  const uint32_t nIter = static_cast<uint32_t>(loopOp.getNumRegionIterArgs());

  os << "// === Phase 5B: Generic Composable scf.for Tile-Loop Kernel: " << st.name << " ===\n";
  os << "// 100% Pure-Generative SSA Lowering (scf.for + iter_args + scf.yield -> 4T HVX U=4)\n\n";

  os << "struct GenericLoopDesc {\n";
  os << "    int32_t k_slices, cols, iters, elapsed_us, status;\n";
  os << "};\n\n";

  os << "struct GenericLoopCtx {\n";
  for (uint32_t i = 0; i < nIn; ++i)
    os << "    const float *in" << i << ";\n";
  for (uint32_t o = 0; o < nOut; ++o)
    os << "    float *out" << o << ";\n";
  os << "    uint32_t k_slices, cols;\n";
  os << "};\n\n";

  // Helper to resolve initial constant float for each scf.for iter_arg
  auto initFloatExpr = [&](Value initVal) -> std::string {
    if (auto cst = initVal.getDefiningOp<arith::ConstantOp>()) {
      if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue())) {
        if (dense.isSplat() && isa<FloatType>(dense.getElementType())) {
          float v = dense.getSplatValue<APFloat>().convertToFloat();
          if (v == 0.0f) return "Q6_V_vzero()";
          return "ft_hx::v_splat_f32(" + fmtFloat(v) + ")";
        }
      } else if (auto flt = dyn_cast<FloatAttr>(cst.getValue())) {
        float v = flt.getValue().convertToFloat();
        if (v == 0.0f) return "Q6_V_vzero()";
        return "ft_hx::v_splat_f32(" + fmtFloat(v) + ")";
      }
    }
    return "Q6_V_vzero()";
  };

  auto emitLoopChunkFn = [&](int U, const std::string &fnName) {
    os << "static inline void " << fnName << "(const GenericLoopCtx *c, uint32_t col0) {\n";
    os << "    const uint32_t K = c->k_slices, cols = c->cols;\n";
    for (uint32_t ia = 0; ia < nIter; ++ia) {
      std::string initExpr = initFloatExpr(loopOp.getInitArgs()[ia]);
      os << "    HVX_Vector loop_acc_" << ia << "[" << U << "] = { ";
      for (int u = 0; u < U; ++u)
        os << (u ? ", " : "") << initExpr;
      os << " };\n";
    }

    // Build inside-loop SSA emitter
    HvxSsaEmitter emLoop(spec, U, false);
    for (uint32_t ia = 0; ia < nIter; ++ia)
      emLoop.bindVectorInput(loopOp.getRegionIterArgs()[ia], "loop_acc_" + std::to_string(ia), RegFmt::SF);
    for (auto &[val, idx] : st.toTensorToInputIdx) {
      if (st.loopInputIdxs.contains(idx))
        emLoop.bindVectorInput(val, "lin_" + std::to_string(idx), RegFmt::SF);
    }
    for (Operation *op : st.loopBodyOps)
      emLoop.emitOp(op);

    auto yieldOp = cast<scf::YieldOp>(loopOp.getBody()->getTerminator());
    SmallVector<VecVal> yieldVecs;
    for (uint32_t ia = 0; ia < nIter; ++ia)
      yieldVecs.push_back(emLoop.ensureSF(yieldOp.getOperand(ia)));

    os << emLoop.preloop;
    os << "    for (uint32_t k = 0; k < K; ++k) {\n";
    if (U >= 4) {
      os << "        if (k + 1u < K) {\n";
      for (uint32_t i = 0; i < nIn; ++i) {
        if (st.loopInputIdxs.contains(static_cast<int>(i)))
          os << "            ft_hx::l2fetch_2d(c->in" << i << " + (k + 1u) * cols + col0, "
             << (U * 128u) << "u, 1u, " << (U * 128u) << "u);\n";
      }
      os << "        }\n";
    }
    for (uint32_t i = 0; i < nIn; ++i) {
      if (!st.loopInputIdxs.contains(static_cast<int>(i))) continue;
      os << "        HVX_Vector lin_" << i << "[" << U << "];\n";
      for (int u = 0; u < U; ++u)
        os << "        lin_" << i << "[" << u << "] = *reinterpret_cast<const HVX_UVector *>(c->in"
           << i << " + k * cols + col0 + " << (u * 32u) << "u);\n";
    }
    os << emLoop.body;
    for (uint32_t ia = 0; ia < nIter; ++ia) {
      for (int u = 0; u < U; ++u)
        os << "        loop_acc_" << ia << "[" << u << "] = " << emLoop.lane(yieldVecs[ia], u) << ";\n";
    }
    os << "    }\n";

    // Build post-loop SSA epilogue emitter
    HvxSsaEmitter emPost(spec, U, false);
    for (uint32_t ia = 0; ia < nIter; ++ia)
      emPost.bindVectorInput(loopOp.getResult(ia), "loop_acc_" + std::to_string(ia), RegFmt::SF);
    for (auto &[val, idx] : st.toTensorToInputIdx) {
      if (!st.loopInputIdxs.contains(idx))
        emPost.bindVectorInput(val, "pin_" + std::to_string(idx), RegFmt::SF);
    }
    for (Operation *op : st.postLoopOps)
      emPost.emitOp(op);

    SmallVector<std::pair<int, VecVal>> postOuts;
    for (auto &[val, oidx] : st.storeTensorToOutIdx)
      postOuts.push_back({oidx, emPost.ensureSF(val)});

    for (uint32_t i = 0; i < nIn; ++i) {
      if (st.loopInputIdxs.contains(static_cast<int>(i))) continue;
      os << "    HVX_Vector pin_" << i << "[" << U << "];\n";
      for (int u = 0; u < U; ++u)
        os << "    pin_" << i << "[" << u << "] = *reinterpret_cast<const HVX_UVector *>(c->in"
           << i << " + col0 + " << (u * 32u) << "u);\n";
    }
    os << emPost.preloop;
    os << emPost.body;
    for (auto &[oidx, ov] : postOuts) {
      for (int u = 0; u < U; ++u)
        os << "    ft_hx::v_store_nt(c->out" << oidx << " + col0 + " << (u * 32u) << "u, "
           << emPost.lane(ov, u) << ");\n";
    }
    os << "}\n\n";
  };

  emitLoopChunkFn(4, "generic_loop_chunk_u4");
  emitLoopChunkFn(1, "generic_loop_chunk_u1");

  os << "static void generic_loop_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    const auto *c = static_cast<const GenericLoopCtx *>(vctx);\n";
  os << "    const uint32_t nvecs = c->cols >> 5;\n";
  os << "    const uint32_t v_begin = (nvecs * tid) / nthreads;\n";
  os << "    const uint32_t v_end   = (nvecs * (tid + 1u)) / nthreads;\n";
  os << "    uint32_t v = v_begin;\n";
  os << "    for (; v + 4u <= v_end; v += 4u)\n";
  os << "        generic_loop_chunk_u4(c, v * 32u);\n";
  os << "    for (; v < v_end; ++v)\n";
  os << "        generic_loop_chunk_u1(c, v * 32u);\n";
  os << "}\n\n";

  os << "extern \"C\" int flagtree_kernel_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                        const FlagTreeLaunchArgs *args) {\n";
  os << "    if (!rt || !args || args->num_bufs < " << (nIn + nOut + 1u) << "u) return -1;\n";
  os << "    auto *desc = reinterpret_cast<GenericLoopDesc *>(args->bufs[args->num_bufs - 1u]);\n";
  os << "    const uint32_t K = static_cast<uint32_t>(desc->k_slices);\n";
  os << "    const uint32_t cols = static_cast<uint32_t>(desc->cols);\n";
  os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  os << "    if ((cols & 31u) != 0u) { desc->status = -2; return -2; }\n";
  os << "    GenericLoopCtx ctx{};\n";
  for (uint32_t i = 0; i < nIn; ++i) {
    int aidx = (st.inputs[i].gmArgIdx >= 0) ? st.inputs[i].gmArgIdx : static_cast<int>(i);
    os << "    ctx.in" << i << " = reinterpret_cast<const float *>(args->bufs[" << aidx << "]);\n";
  }
  for (uint32_t o = 0; o < nOut; ++o) {
    int aidx = (st.outputs[o].gmArgIdx >= 0) ? st.outputs[o].gmArgIdx : static_cast<int>(nIn + o);
    os << "    ctx.out" << o << " = reinterpret_cast<float *>(args->bufs[" << aidx << "]);\n";
  }
  os << "    ctx.k_slices = K; ctx.cols = cols;\n";
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        rt->parallel_for(rt->impl, generic_loop_worker, &ctx);\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    desc->status = 0;\n";
  os << "    return 0;\n}\n";
}


} // namespace mlir::triton::hexagon::emitter
