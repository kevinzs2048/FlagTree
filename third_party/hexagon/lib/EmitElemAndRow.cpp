//===- EmitElemAndRow.cpp - Topologies A & B: 1D UDMA Streaming & Row-Parallel VTCM Handoff ===//
#include "HexagonEmitterCommon.h"

namespace mlir::triton::hexagon::emitter {

// ============================================================================
// 4. Emit Topology A: 1D Streaming Double-Buffered 4T UDMA + Pure-Gen HVX
// ============================================================================
void emitElem1DKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                             const hx::HexagonTargetSpec &spec,
                             const StructRegistry &structs) {
  const uint32_t tileElems = static_cast<uint32_t>(
      std::clamp<int64_t>(st.subTileElems, 128, 4096));
  const uint32_t tileBytes = tileElems * 4u;
  const uint32_t nIn = static_cast<uint32_t>(st.inputs.size());
  const uint32_t nOut = static_cast<uint32_t>(st.outputs.size());
  const uint32_t perThreadVtcm = 2u * (nIn + nOut) * tileBytes;

  // Locate descriptor struct (last pointer arg if it is a !tile.struct)
  int descBufIdx = -1;
  std::string descStructName;
  tile::StructType descStructTy;
  {
    int pIdx = 0;
    for (BlockArgument arg : st.fn.getArguments()) {
      if (auto pty = dyn_cast<triton::PointerType>(arg.getType())) {
        if (auto sty = dyn_cast<tile::StructType>(pty.getPointeeType())) {
          descBufIdx = pIdx;
          descStructName = structs.names.lookup(sty);
          descStructTy = sty;
        }
        ++pIdx;
      }
    }
  }

  // Build U=4, U=1, and Cold Scalar loop bodies from pure SSA!
  auto buildLoopCode = [&](int U, bool scalar, std::string &preOut, std::string &bodyOut) {
    HvxSsaEmitter em(spec, U, scalar);
    for (auto &[val, sb] : st.scalarLoads)
      if (!sb.isRelocatedPtr)
        em.bindScalarInput(val, sb.expr);

    // Bind loaded inputs LAZILY (emitted on first use -> eliminates 8+ live V-regs across exp/rcp!)
    for (auto &[val, idx] : st.toTensorToInputIdx) {
      if (scalar) {
        em.bindScalarInput(val, "s_in" + std::to_string(idx) + "[i]");
      } else {
        em.bindLazyVectorLoad(val, "v_in" + std::to_string(idx));
      }
    }
    // Emit arbitrary SSA compute DAG!
    for (Operation *op : st.computeOps)
      em.emitOp(op);

    // Emit stores
    for (auto &[val, outIdx] : st.storeTensorToOutIdx) {
      if (scalar) {
        em.body += "        s_out" + std::to_string(outIdx) + "[i] = " +
                   em.getScalarExpr(val) + ";\n";
      } else {
        VecVal res = em.ensureSF(val);
        for (int u = 0; u < U; ++u)
          em.body += "        v_out" + std::to_string(outIdx) + "[vi + " +
                     std::to_string(u) + "] = " + em.lane(res, u) + ";\n";
      }
    }
    preOut = em.preloop;
    bodyOut = em.body;
  };

  // Hexagon HVX Vqf32 ALU has 4-cycle latency -> U=4 saturates all 4 pipeline stages!
  const int mainU = 4;

  std::string pre4, body4, pre1, body1, preS, bodyS;
  buildLoopCode(mainU, false, pre4, body4);
  buildLoopCode(1, false, pre1, body1);
  buildLoopCode(1, true, preS, bodyS);

  // Cold scalar tail helper (noinline + cold -> zero HVX register pressure on hot loop!)
  os << "__attribute__((noinline, cold))\n";
  os << "static void compute_tail_scalar(uint32_t start, uint32_t end";
  for (uint32_t i = 0; i < nIn; ++i)
    os << ", const float *__restrict s_in" << i;
  for (uint32_t o = 0; o < nOut; ++o)
    os << ", float *__restrict s_out" << o;
  if (!descStructName.empty())
    os << ", const FlagTreeLaunchArgs *args";
  os << ") {\n";
  os << "    for (uint32_t i = start; i < end; ++i) {\n";
  os << bodyS;
  os << "    }\n}\n\n";

  // Hot pure-gen HVX tile compute function
  os << "static inline void compute_tile_hvx(uint32_t n";
  for (uint32_t i = 0; i < nIn; ++i)
    os << ", const float *__restrict p_in" << i;
  for (uint32_t o = 0; o < nOut; ++o)
    os << ", float *__restrict p_out" << o;
  if (!descStructName.empty())
    os << ", const FlagTreeLaunchArgs *args";
  os << ") {\n";
  for (uint32_t i = 0; i < nIn; ++i)
    os << "    const HVX_Vector *__restrict v_in" << i
       << " = reinterpret_cast<const HVX_Vector *>(p_in" << i << ");\n";
  for (uint32_t o = 0; o < nOut; ++o)
    os << "    HVX_Vector *__restrict v_out" << o
       << " = reinterpret_cast<HVX_Vector *>(p_out" << o << ");\n";
  os << "    const uint32_t nvec = n >> 5;\n";
  os << "    uint32_t vi = 0;\n";
  os << "    {\n" << pre4;
  os << "        for (; vi + " << mainU << " <= nvec; vi += " << mainU << ") {\n" << body4 << "        }\n    }\n";
  os << "    {\n" << pre1;
  os << "        for (; vi < nvec; ++vi) {\n" << body1 << "        }\n    }\n";
  os << "    if (__builtin_expect((n & 31u) != 0u, 0)) {\n";
  os << "        compute_tail_scalar(nvec << 5, n";
  for (uint32_t i = 0; i < nIn; ++i) os << ", p_in" << i;
  for (uint32_t o = 0; o < nOut; ++o) os << ", p_out" << o;
  if (!descStructName.empty()) os << ", args";
  os << ");\n    }\n}\n\n";

  // Worker context + double-buffered UDMA worker
  os << "struct ElemCtx {\n";
  os << "    const FlagTreeHexagonRt *rt;\n";
  os << "    const FlagTreeLaunchArgs *args;\n";
  os << "    uint8_t *vtcm;\n";
  os << "    uint32_t total_n;\n";
  for (uint32_t i = 0; i < nIn; ++i)
    os << "    const float *in" << i << ";\n";
  for (uint32_t o = 0; o < nOut; ++o)
    os << "    float *out" << o << ";\n";
  os << "};\n\n";

  os << "static void elem_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    const auto *c = static_cast<const ElemCtx *>(vctx);\n";
  os << "    constexpr uint32_t kTile = " << tileElems << "u;\n";
  os << "    constexpr uint32_t kTileBytes = " << tileBytes << "u;\n";
  os << "    constexpr uint32_t kThreadVtcm = " << perThreadVtcm << "u;\n";
  os << "    uint32_t chunk = ((c->total_n + nthreads - 1u) / nthreads);\n";
  os << "    chunk = (chunk + 31u) & ~31u;\n";
  os << "    const uint32_t start = tid * chunk;\n";
  os << "    if (start >= c->total_n) return;\n";
  os << "    const uint32_t end = (start + chunk < c->total_n) ? (start + chunk) : c->total_n;\n";
  os << "    const uint32_t my_n = end - start;\n";
  os << "    uint8_t *tbase = c->vtcm + tid * kThreadVtcm;\n";
  uint32_t off = 0;
  for (uint32_t i = 0; i < nIn; ++i) {
    os << "    float *s_in" << i << "[2] = { reinterpret_cast<float *>(tbase + " << off
       << "u), reinterpret_cast<float *>(tbase + " << (off + tileBytes) << "u) };\n";
    off += 2u * tileBytes;
  }
  for (uint32_t o = 0; o < nOut; ++o) {
    os << "    float *s_out" << o << "[2] = { reinterpret_cast<float *>(tbase + " << off
       << "u), reinterpret_cast<float *>(tbase + " << (off + tileBytes) << "u) };\n";
    off += 2u * tileBytes;
  }
  os << "    const uint32_t ntiles = (my_n + kTile - 1u) / kTile;\n";
  os << "    FlagTreeUdmaDesc *in_done[2] = {nullptr, nullptr};\n";
  os << "    FlagTreeUdmaDesc *out_done[2] = {nullptr, nullptr};\n";
  os << "    auto issue_in = [&](uint32_t t, uint32_t s) {\n";
  os << "        const uint32_t off_e = start + t * kTile;\n";
  os << "        const uint32_t cnt = (off_e + kTile <= end) ? kTile : (end - off_e);\n";
  os << "        const uint32_t bytes = cnt * 4u;\n";
  os << "        FlagTreeUdmaDesc *last = nullptr;\n";
  for (uint32_t i = 0; i < nIn; ++i)
    os << "        last = ft_hx::udma_copy_1d(c->rt, tid, c->in" << i
       << " + off_e, s_in" << i << "[s], bytes, true);\n";
  os << "        in_done[s] = last;\n";
  os << "    };\n";
  os << "    issue_in(0u, 0u);\n";
  os << "    for (uint32_t t = 0; t < ntiles; ++t) {\n";
  os << "        const uint32_t cur = t & 1u, nxt = cur ^ 1u;\n";
  os << "        if (t + 1u < ntiles) {\n";
  os << "            ft_hx::udma_wait_desc(out_done[nxt]);\n";
  os << "            out_done[nxt] = nullptr;\n";
  os << "            issue_in(t + 1u, nxt);\n";
  os << "        }\n";
  os << "        ft_hx::udma_wait_desc(in_done[cur]);\n";
  os << "        in_done[cur] = nullptr;\n";
  os << "        const uint32_t off_e = start + t * kTile;\n";
  os << "        const uint32_t cnt = (off_e + kTile <= end) ? kTile : (end - off_e);\n";
  os << "        compute_tile_hvx(cnt";
  for (uint32_t i = 0; i < nIn; ++i) os << ", s_in" << i << "[cur]";
  for (uint32_t o = 0; o < nOut; ++o) os << ", s_out" << o << "[cur]";
  if (!descStructName.empty()) os << ", c->args";
  os << ");\n";
  os << "        FlagTreeUdmaDesc *olast = nullptr;\n";
  for (uint32_t o = 0; o < nOut; ++o)
    os << "        olast = ft_hx::udma_copy_1d(c->rt, tid, s_out" << o
       << "[cur], c->out" << o << " + off_e, cnt * 4u, true);\n";
  os << "        out_done[cur] = olast;\n";
  os << "    }\n";
  os << "    ft_hx::udma_wait_desc(out_done[0]);\n";
  os << "    ft_hx::udma_wait_desc(out_done[1]);\n";
  os << "}\n\n";

  // Layer-2 pure entry point (ZERO QuRT, ZERO HAP!)
  os << "extern \"C\" int flagtree_kernel_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                        const FlagTreeLaunchArgs *args) {\n";
  os << "    if (!rt || !args) return -1;\n";
  // Standard descriptor layout (either PR#1421 struct or default 16B LaunchDesc in last buf!)
  if (!descStructName.empty() && descBufIdx >= 0) {
    os << "    auto *desc = reinterpret_cast<" << descStructName
       << " *>(args->bufs[" << descBufIdx << "]);\n";
    os << "    const uint32_t total_n = static_cast<uint32_t>(desc->n);\n";
    os << "    const int32_t mode = desc->mode;\n";
    os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  } else {
    os << "    struct DefaultDesc { int32_t n; int32_t mode; int32_t iters; int32_t elapsed_us; };\n";
    os << "    auto *desc = reinterpret_cast<DefaultDesc *>(args->bufs[args->num_bufs - 1u]);\n";
    os << "    const uint32_t total_n = static_cast<uint32_t>(desc->n);\n";
    os << "    const int32_t mode = desc->mode;\n";
    os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  }
  os << "    ElemCtx ctx{};\n";
  os << "    ctx.rt = rt;\n";
  os << "    ctx.args = args;\n";
  os << "    ctx.total_n = total_n;\n";
  for (uint32_t i = 0; i < nIn; ++i)
    os << "    ctx.in" << i << " = "
       << (st.inputs[i].gmExpr.empty()
               ? ("reinterpret_cast<const float *>(args->bufs[" + std::to_string(i) + "])")
               : st.inputs[i].gmExpr)
       << ";\n";
  for (uint32_t o = 0; o < nOut; ++o)
    os << "    ctx.out" << o << " = "
       << (st.outputs[o].gmExpr.empty()
               ? ("reinterpret_cast<float *>(args->bufs[" + std::to_string(nIn + o) + "])")
               : st.outputs[o].gmExpr)
       << ";\n";

  os << "    if (mode == 1) {\n";
  os << "        uint64_t t0 = rt->time_us();\n";
  os << "        for (int32_t it = 0; it < iters; ++it) {\n";
  os << "            compute_tail_scalar(0u, total_n";
  for (uint32_t i = 0; i < nIn; ++i) os << ", ctx.in" << i;
  for (uint32_t o = 0; o < nOut; ++o) os << ", ctx.out" << o;
  if (!descStructName.empty()) os << ", args";
  os << ");\n        }\n";
  os << "        desc->elapsed_us = static_cast<int32_t>(rt->time_us() - t0);\n";
  os << "        return 0;\n";
  os << "    }\n";
  os << "    void *lease = nullptr;\n";
  os << "    uint32_t got_vtcm = 0;\n";
  os << "    const uint32_t req_vtcm = " << perThreadVtcm << "u * rt->num_hvx_threads;\n";
  os << "    ctx.vtcm = rt->vtcm_acquire(rt->impl, req_vtcm, 0, &got_vtcm, &lease);\n";
  os << "    if (!ctx.vtcm) return -2;\n";
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        if (mode == 2) elem_worker(&ctx, 0u, 1u);\n";
  os << "        else rt->parallel_for(rt->impl, elem_worker, &ctx);\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    rt->vtcm_release(rt->impl, lease);\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    return 0;\n}\n";
}

// ============================================================================
// 5. Emit Topology B: Row-Parallel (Single-Op or Multi-Op Bundled VTCM Handoff!)
//    Handles Softmax, RMSNorm, LayerNorm, AND multi-stage bundles (e.g.
//    RMSNorm -> Residual with PR#1421 struct ptr relocation & 0 DDR round-trip!)
// ============================================================================
void emitRowParallelKernel(llvm::raw_ostream &os,
                                  MutableArrayRef<AnalyzedStage> stages,
                                  const hx::HexagonTargetSpec &spec,
                                  const StructRegistry &structs) {
  // Collect all external GM inputs (per-row vs broadcast-weight) and GM outputs,
  // plus VTCM handoff buffers shared between stages!
  struct ExtBuf {
    std::string cname;
    std::string gmExpr;
    bool isOutput = false;
    bool isRowBroadcast = false; // e.g., weight vector w[cols] shared across all rows!
    int argIdx = -1;
  };
  SmallVector<ExtBuf> extInputs;
  SmallVector<ExtBuf> extOutputs;
  llvm::StringMap<int> handoffIdxMap;
  SmallVector<std::string> handoffNames;
  // Map (stageIdx, localInIdx) -> (isHandoff, index)
  std::vector<std::vector<std::pair<bool, int>>> stageInBind(stages.size());
  std::vector<std::vector<std::pair<bool, int>>> stageOutBind(stages.size());

  // Identify PR#1421 descriptor struct if any
  int descBufIdx = -1;
  std::string descStructName;
  bool hasXViewShape = false;
  bool hasRowsDone = false;
  for (auto &st : stages) {
    int pIdx = 0;
    for (BlockArgument arg : st.fn.getArguments()) {
      if (auto pty = dyn_cast<triton::PointerType>(arg.getType())) {
        if (auto sty = dyn_cast<tile::StructType>(pty.getPointeeType())) {
          descBufIdx = pIdx;
          descStructName = structs.names.lookup(sty);
          if (sty.getFieldIndex("x_view") >= 0) hasXViewShape = true;
          if (sty.getFieldIndex("rows_done") >= 0) hasRowsDone = true;
        }
        ++pIdx;
      }
    }
  }

  for (size_t si = 0; si < stages.size(); ++si) {
    auto &st = stages[si];
    for (size_t i = 0; i < st.inputs.size(); ++i) {
      const auto &bi = st.inputs[i];
      if (bi.isVtcmHandoff) {
        auto it = handoffIdxMap.find(bi.handoffName);
        int hi = (it != handoffIdxMap.end()) ? it->second : static_cast<int>(handoffNames.size());
        if (it == handoffIdxMap.end()) {
          handoffIdxMap[bi.handoffName] = hi;
          handoffNames.push_back(bi.handoffName);
        }
        stageInBind[si].push_back({true, hi});
      } else {
        // Check if this input is a 1D broadcast weight (shape rank 1 with comment "weight" or attr)
        bool isWeight = false;
        if (auto alloc = bi.bufVal.getDefiningOp<tile::AllocOp>()) {
          if (alloc->hasAttr("hexagon.broadcast_row"))
            isWeight = true;
          else if (auto c = alloc.getComment(); c && c->contains("weight"))
            isWeight = true;
        }
        // Deduplicate by gmExpr
        int found = -1;
        for (size_t k = 0; k < extInputs.size(); ++k) {
          if (!bi.gmExpr.empty() && extInputs[k].gmExpr == bi.gmExpr) {
            found = static_cast<int>(k);
            break;
          }
        }
        if (found < 0) {
          found = static_cast<int>(extInputs.size());
          ExtBuf eb;
          eb.cname = "in" + std::to_string(found);
          eb.gmExpr = bi.gmExpr.empty()
                          ? ("reinterpret_cast<const float *>(args->bufs[" +
                             std::to_string(found) + "])")
                          : bi.gmExpr;
          eb.isRowBroadcast = isWeight;
          eb.argIdx = bi.gmArgIdx;
          extInputs.push_back(eb);
        }
        stageInBind[si].push_back({false, found});
      }
    }
    for (size_t o = 0; o < st.outputs.size(); ++o) {
      const auto &bi = st.outputs[o];
      if (bi.isVtcmHandoff) {
        auto it = handoffIdxMap.find(bi.handoffName);
        int hi = (it != handoffIdxMap.end()) ? it->second : static_cast<int>(handoffNames.size());
        if (it == handoffIdxMap.end()) {
          handoffIdxMap[bi.handoffName] = hi;
          handoffNames.push_back(bi.handoffName);
        }
        stageOutBind[si].push_back({true, hi});
      } else {
        int found = static_cast<int>(extOutputs.size());
        ExtBuf eb;
        eb.cname = "out" + std::to_string(found);
        eb.gmExpr = bi.gmExpr.empty()
                        ? ("reinterpret_cast<float *>(args->bufs[" +
                           std::to_string(extInputs.size() + found) + "])")
                        : bi.gmExpr;
        eb.isOutput = true;
        eb.argIdx = bi.gmArgIdx;
        extOutputs.push_back(eb);
        stageOutBind[si].push_back({false, found});
      }
    }
  }

  // For each stage, emit its pure-generative row compute function!
  // Splits stage ops into passes separated by tile.reduce / tt.reduce ops:
  //   Pass r: compute ops leading up to reduce[r] -> horizontal reduce across cols
  //   Scalar post-reduce ops (e.g. sum / cols + eps -> rsqrt)
  //   Final pass: compute ops producing stage outputs!
  constexpr uint32_t kMaxRowCols = 4096u;
  constexpr uint32_t kRowSlotBytes = kMaxRowCols * 4u;

  for (size_t si = 0; si < stages.size(); ++si) {
    auto &st = stages[si];

    // Walk operations in program order and partition into:
    //   - Reduction phases (each ending at a tile.reduce or tt.reduce)
    //   - Scalar ops operating on reduction scalar results
    //   - Final elementwise vector phase producing tile.store_tensor
    struct RedPhase {
      Operation *redOp = nullptr;
      bool isMax = false;
      Value redSrc;
      Value redRes;
      SmallVector<Operation *> vecOps;
    };
    SmallVector<RedPhase> redPhases;
    SmallVector<Operation *> postScalarOps;
    SmallVector<Operation *> finalVecOps;

    DenseSet<Value> scalarVals;
    for (auto &[val, sb] : st.scalarLoads)
      if (!sb.isRelocatedPtr)
        scalarVals.insert(val);
    for (BlockArgument arg : st.fn.getArguments())
      if (arg.getType().isIntOrFloat())
        scalarVals.insert(arg);

    SmallVector<Operation *> pendingVecOps;
    bool seenAnyReduce = false;
    DenseMap<Value, std::string> redScalarNames;
    DenseMap<Value, Value> aliasMap; // e.g., tile.broadcast of reduced tensor -> reduced scalar

    // Walk top-level body ops in order (skip ops inside tt.reduce combiner regions!)
    st.fn.walk([&](Operation *op) {
      if (op->getParentOp() && isa<triton::ReduceOp>(op->getParentOp()))
        return;
      if (auto red = dyn_cast<tile::ReduceOp>(op)) {
        RedPhase rp;
        rp.redOp = op;
        rp.isMax = red.getOp().contains("max");
        rp.redSrc = red.getSrc();
        rp.redRes = red.getResult();
        rp.vecOps = pendingVecOps;
        pendingVecOps.clear();
        redPhases.push_back(std::move(rp));
        scalarVals.insert(red.getResult());
        seenAnyReduce = true;
      } else if (auto tred = dyn_cast<triton::ReduceOp>(op)) {
        RedPhase rp;
        rp.redOp = op;
        if (auto attr = tred->getAttrOfType<SymbolRefAttr>("hexagon.reduce_op"))
          rp.isMax = attr.getRootReference().getValue().contains("max");
        rp.redSrc = tred.getOperand(0);
        rp.redRes = tred.getResults()[0];
        rp.vecOps = pendingVecOps;
        pendingVecOps.clear();
        redPhases.push_back(std::move(rp));
        scalarVals.insert(tred.getResults()[0]);
        seenAnyReduce = true;
      } else if (isComputeSSAOp(op)) {
        // Any op producing a scalar (non-tensor) float/int after a reduction is
        // ALWAYS a per-row scalar op (e.g., mean = sum/cols, inv = rsqrt(var+eps),
        // inv_s = 1.0/sum) — execute ONCE per row, NEVER inside the HVX vector loop!
        bool isScalarRes =
            op->getNumResults() == 1 && op->getResult(0).getType().isIntOrFloat();
        bool isBcast = isa<tile::BroadcastOp, triton::BroadcastOp, triton::SplatOp,
                           triton::ExpandDimsOp>(op);
        if (seenAnyReduce && isScalarRes && !isBcast) {
          postScalarOps.push_back(op);
          scalarVals.insert(op->getResult(0));
        } else {
          pendingVecOps.push_back(op);
        }
      }
    });
    finalVecOps = std::move(pendingVecOps);

    // Check if any reduction phase's redSrc has expensive math (e.g., exp/tanh in Softmax)
    // AND is reused in finalVecOps -> materialize it into a per-thread 16KB VTCM scratch slot
    // during the reduction pass to eliminate 100% of duplicate math recomputation!
    auto collectBackwardSlice = [](ArrayRef<Value> roots,
                                   const DenseSet<Value> &stopVals) -> DenseSet<Value> {
      DenseSet<Value> live;
      SmallVector<Value, 32> wl(roots.begin(), roots.end());
      while (!wl.empty()) {
        Value v = wl.pop_back_val();
        if (!v || !live.insert(v).second)
          continue;
        if (stopVals.contains(v))
          continue;
        if (Operation *def = v.getDefiningOp()) {
          for (Value opnd : def->getOperands())
            wl.push_back(opnd);
        }
      }
      return live;
    };

    SmallVector<Value> finalRoots;
    for (auto &[val, outIdx] : st.storeTensorToOutIdx)
      finalRoots.push_back(val);
    DenseSet<Value> finalAllLive = collectBackwardSlice(finalRoots, {});

    int cachedRedIdx = -1;
    Value cachedRedVal;
    for (size_t ri = 0; ri < redPhases.size(); ++ri) {
      bool hasExpensive = false;
      for (Operation *op : redPhases[ri].vecOps) {
        if (isa<math::ExpOp, math::TanhOp, math::ErfOp, tile::ElemwiseOp>(op))
          hasExpensive = true;
      }
      if (hasExpensive && finalAllLive.contains(redPhases[ri].redSrc)) {
        cachedRedIdx = static_cast<int>(ri);
        cachedRedVal = redPhases[ri].redSrc;
        break;
      }
    }

    // Emit stage row compute function (with optional p_scratch for VTCM materialization!)
    os << "static inline void stage_" << si << "_row(uint32_t cols";
    for (size_t i = 0; i < st.inputs.size(); ++i)
      os << ", const float *__restrict p_in" << i;
    for (size_t o = 0; o < st.outputs.size(); ++o)
      os << ", float *__restrict p_out" << o;
    os << ", float *__restrict p_scratch, const FlagTreeLaunchArgs *args) {\n";
    os << "    (void)args; (void)p_scratch;\n";
    for (size_t i = 0; i < st.inputs.size(); ++i)
      os << "    const HVX_Vector *__restrict v_in" << i
         << " = reinterpret_cast<const HVX_Vector *>(p_in" << i << ");\n";
    for (size_t o = 0; o < st.outputs.size(); ++o)
      os << "    HVX_Vector *__restrict v_out" << o
         << " = reinterpret_cast<HVX_Vector *>(p_out" << o << ");\n";
    if (cachedRedIdx >= 0)
      os << "    HVX_Vector *__restrict v_scratch = reinterpret_cast<HVX_Vector *>(p_scratch);\n";
    os << "    const uint32_t nvec = cols >> 5;\n";

    // Track scalar bindings across phases (e.g. eps, cols, reduction results)
    DenseMap<Value, std::string> stageScalars;
    for (auto &[val, sb] : st.scalarLoads)
      if (!sb.isRelocatedPtr)
        stageScalars[val] = sb.expr;
    for (BlockArgument arg : st.fn.getArguments()) {
      if (arg.getType().isF32())
        stageScalars[arg] = "static_cast<float>(cols)";
      else if (arg.getType().isInteger(32) || arg.getType().isInteger(64))
        stageScalars[arg] = "static_cast<float>(cols)";
    }
    st.fn.walk([&](arith::SIToFPOp sitofp) {
      stageScalars[sitofp.getResult()] = "static_cast<float>(cols)";
    });

    // Helper: bind ONLY live inputs (eliminates dead weight loads in reduction passes!)
    auto bindLiveEnv = [&](HvxSsaEmitter &em, int U, bool scalar,
                           const DenseSet<Value> &liveVals, bool bindCachedScratch) {
      for (auto &[v, expr] : stageScalars)
        em.bindScalarInput(v, expr);
      if (bindCachedScratch && cachedRedVal) {
        if (scalar) {
          em.bindScalarInput(cachedRedVal, "p_scratch[i]");
        } else {
          em.body += "        HVX_Vector _scr[" + std::to_string(U) + "];\n";
          for (int u = 0; u < U; ++u)
            em.body += "        _scr[" + std::to_string(u) + "] = v_scratch[vi + " +
                       std::to_string(u) + "];\n";
          em.bindVectorInput(cachedRedVal, "_scr", RegFmt::SF);
        }
      }
      for (auto &[v, idx] : st.toTensorToInputIdx) {
        if (!liveVals.contains(v))
          continue;
        if (scalar) {
          em.bindScalarInput(v, "p_in" + std::to_string(idx) + "[i]");
        } else {
          em.bindLazyVectorLoad(v, "v_in" + std::to_string(idx));
        }
      }
    };

    SmallVector<Operation *> accumPreOps;
    for (size_t ri = 0; ri < redPhases.size(); ++ri) {
      const auto &rp = redPhases[ri];
      const bool materializeThis = (static_cast<int>(ri) == cachedRedIdx);
      DenseSet<Value> rpLive = collectBackwardSlice({rp.redSrc}, {});
      std::string rVar = "_red_" + std::to_string(ri);
      os << "    float " << rVar << " = " << (rp.isMax ? "-3.40282347e+38f" : "0.0f") << ";\n";
      os << "    {\n";
      if (rp.isMax) {
        os << "        HVX_Vector acc[4] = { ft_hx::v_splat_f32(-3.40282347e+38f), "
              "ft_hx::v_splat_f32(-3.40282347e+38f), ft_hx::v_splat_f32(-3.40282347e+38f), "
              "ft_hx::v_splat_f32(-3.40282347e+38f) };\n";
      } else {
        os << "        HVX_Vector acc[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };\n";
      }
      os << "        uint32_t vi = 0;\n";

      auto emitRedLoop = [&](int U) {
        HvxSsaEmitter em(spec, U, false);
        bindLiveEnv(em, U, false, rpLive, false);
        for (Operation *op : rp.vecOps) {
          if (op->getNumResults() > 0 && !rpLive.contains(op->getResult(0)))
            continue;
          em.emitOp(op);
        }
        if (materializeThis) {
          VecVal srcSF = em.ensureSF(rp.redSrc);
          for (int u = 0; u < U; ++u)
            em.body += "        v_scratch[vi + " + std::to_string(u) + "] = " +
                       em.lane(srcSF, u) + ";\n";
        }
        if (rp.isMax) {
          VecVal src = em.ensureSF(rp.redSrc);
          for (int u = 0; u < U; ++u)
            em.body += "        acc[" + std::to_string(u) +
                       "] = Q6_Vsf_vmax_VsfVsf(acc[" + std::to_string(u) + "], " +
                       em.lane(src, u) + ");\n";
        } else {
          VecVal src = em.getOrSplat(rp.redSrc);
          for (int u = 0; u < U; ++u) {
            if (spec.has_hvx_ieee_fp) {
              em.body += "        acc[" + std::to_string(u) +
                         "] = Q6_Vsf_vadd_VsfVsf(acc[" + std::to_string(u) + "], " +
                         em.lane(src, u) + ");\n";
            } else if (src.fmt == RegFmt::SF) {
              em.body += "        acc[" + std::to_string(u) +
                         "] = Q6_Vqf32_vadd_Vqf32Vsf(acc[" + std::to_string(u) + "], " +
                         em.lane(src, u) + ");\n";
            } else {
              em.body += "        acc[" + std::to_string(u) +
                         "] = Q6_Vqf32_vadd_Vqf32Vqf32(acc[" + std::to_string(u) + "], " +
                         em.lane(src, u) + ");\n";
            }
          }
        }
        os << "        {\n" << em.preloop;
        if (U == 4)
          os << "            for (; vi + 4 <= nvec; vi += 4) {\n" << em.body << "            }\n";
        else
          os << "            for (; vi < nvec; ++vi) {\n" << em.body << "            }\n";
        os << "        }\n";
      };

      emitRedLoop(4);
      emitRedLoop(1);
      if (rp.isMax) {
        os << "        HVX_Vector m01 = Q6_Vsf_vmax_VsfVsf(acc[0], acc[1]);\n";
        os << "        HVX_Vector m23 = Q6_Vsf_vmax_VsfVsf(acc[2], acc[3]);\n";
        os << "        " << rVar << " = ft_hx::v_hmax_sf(Q6_Vsf_vmax_VsfVsf(m01, m23));\n";
      } else {
        if (spec.has_hvx_ieee_fp) {
          os << "        HVX_Vector s01 = Q6_Vsf_vadd_VsfVsf(acc[0], acc[1]);\n";
          os << "        HVX_Vector s23 = Q6_Vsf_vadd_VsfVsf(acc[2], acc[3]);\n";
          os << "        " << rVar << " = ft_hx::v_hsum_qf32(Q6_Vsf_vadd_VsfVsf(s01, s23));\n";
        } else {
          os << "        HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(acc[0], acc[1]);\n";
          os << "        HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(acc[2], acc[3]);\n";
          os << "        " << rVar << " = ft_hx::v_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(s01, s23));\n";
        }
      }

      // Cold-guarded scalar reduction tail!
      {
        HvxSsaEmitter emS(spec, 1, true);
        emS.scalarPfx = "_rt";
        bindLiveEnv(emS, 1, true, rpLive, false);
        for (Operation *op : rp.vecOps) {
          if (op->getNumResults() > 0 && !rpLive.contains(op->getResult(0)))
            continue;
          emS.emitOp(op);
        }
        std::string sVal = emS.getScalarExpr(rp.redSrc);
        os << "        if (__builtin_expect((cols & 31u) != 0u, 0)) {\n";
        os << "            for (uint32_t i = (nvec << 5); i < cols; ++i) {\n";
        os << emS.body;
        if (materializeThis)
          os << "                p_scratch[i] = " << sVal << ";\n";
        if (rp.isMax)
          os << "                if (" << sVal << " > " << rVar << ") " << rVar << " = " << sVal << ";\n";
        else
          os << "                " << rVar << " += " << sVal << ";\n";
        os << "            }\n        }\n";
      }
      os << "    }\n";

      stageScalars[rp.redRes] = rVar;
      HvxSsaEmitter emPost(spec, 1, true);
      emPost.scalarPfx = "_ps";
      emPost.tmpId = static_cast<unsigned>(ri * 100u);
      for (auto &[v, expr] : stageScalars)
        emPost.bindScalarInput(v, expr);
      for (Operation *sop : postScalarOps) {
        if (stageScalars.count(sop->getResult(0))) continue;
        bool ready = true;
        for (Value opnd : sop->getOperands()) {
          if (isa_and_nonnull<arith::ConstantOp>(opnd.getDefiningOp())) continue;
          if (!stageScalars.count(opnd)) ready = false;
        }
        if (ready && emPost.emitScalarOp(sop)) {
          os << emPost.body;
          emPost.body.clear();
          stageScalars[sop->getResult(0)] = emPost.getScalarExpr(sop->getResult(0));
        }
      }
      for (Operation *op : rp.vecOps)
        accumPreOps.push_back(op);
    }

    // Final elementwise pass: live backward slice stopping at cachedRedVal (0 duplicate exp!)
    DenseSet<Value> stopAtScratch;
    if (cachedRedVal)
      stopAtScratch.insert(cachedRedVal);
    DenseSet<Value> finalLive = collectBackwardSlice(finalRoots, stopAtScratch);

    auto emitFinalLoop = [&](int U, bool scalar) {
      HvxSsaEmitter em(spec, U, scalar);
      if (scalar) em.scalarPfx = "_ft";
      bindLiveEnv(em, U, scalar, finalLive, cachedRedIdx >= 0);
      SmallVector<Operation *> needed = accumPreOps;
      needed.append(finalVecOps.begin(), finalVecOps.end());
      for (Operation *op : needed) {
        if (op->getNumResults() > 0) {
          Value r0 = op->getResult(0);
          if (r0 == cachedRedVal || !finalLive.contains(r0))
            continue;
        }
        em.emitOp(op);
      }
      for (auto &[val, outIdx] : st.storeTensorToOutIdx) {
        if (scalar) {
          em.body += "            p_out" + std::to_string(outIdx) + "[i] = " +
                     em.getScalarExpr(val) + ";\n";
        } else {
          VecVal res = em.ensureSF(val);
          for (int u = 0; u < U; ++u)
            em.body += "            v_out" + std::to_string(outIdx) + "[vi + " +
                       std::to_string(u) + "] = " + em.lane(res, u) + ";\n";
        }
      }
      if (scalar) {
        os << "    if (__builtin_expect((cols & 31u) != 0u, 0)) {\n";
        os << "        for (uint32_t i = (nvec << 5); i < cols; ++i) {\n"
           << em.body << "        }\n    }\n";
      } else {
        os << "    {\n" << em.preloop;
        if (U == 4)
          os << "        for (; vi + 4 <= nvec; vi += 4) {\n" << em.body << "        }\n";
        else
          os << "        for (; vi < nvec; ++vi) {\n" << em.body << "        }\n";
        os << "    }\n";
      }
    };

    os << "    uint32_t vi = 0;\n";
    emitFinalLoop(4, false);
    emitFinalLoop(1, false);
    emitFinalLoop(1, true);
    os << "}\n\n";
  }

  // Compute per-thread VTCM layout (+ 1 scratch slot for Softmax VTCM materialization!)
  uint32_t numRowIn = 0, numBcastIn = 0;
  for (const auto &eb : extInputs) {
    if (eb.isRowBroadcast) ++numBcastIn;
    else ++numRowIn;
  }
  uint32_t numOut = static_cast<uint32_t>(extOutputs.size());
  uint32_t numHandoff = static_cast<uint32_t>(handoffNames.size());
  uint32_t perThreadVtcm =
      (2u * numRowIn + numBcastIn + numHandoff + 1u + 2u * numOut) * kRowSlotBytes;

  os << "struct RowBundleCtx {\n";
  os << "    const FlagTreeHexagonRt *rt;\n";
  os << "    const FlagTreeLaunchArgs *args;\n";
  os << "    uint8_t *vtcm;\n";
  os << "    uint32_t rows;\n";
  os << "    uint32_t cols;\n";
  for (size_t i = 0; i < extInputs.size(); ++i)
    os << "    const float *in" << i << ";\n";
  for (size_t o = 0; o < extOutputs.size(); ++o)
    os << "    float *out" << o << ";\n";
  os << "};\n\n";

  os << "static void row_bundle_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    const auto *c = static_cast<const RowBundleCtx *>(vctx);\n";
  os << "    constexpr uint32_t kSlotBytes = " << kRowSlotBytes << "u;\n";
  os << "    constexpr uint32_t kThreadVtcm = " << perThreadVtcm << "u;\n";
  os << "    const uint32_t r_per = (c->rows + nthreads - 1u) / nthreads;\n";
  os << "    const uint32_t r_start = tid * r_per;\n";
  os << "    if (r_start >= c->rows) return;\n";
  os << "    const uint32_t r_end = (r_start + r_per < c->rows) ? (r_start + r_per) : c->rows;\n";
  os << "    const uint32_t row_bytes = c->cols * 4u;\n";
  os << "    uint8_t *tbase = c->vtcm + tid * kThreadVtcm;\n";

  uint32_t off = 0;
  for (size_t i = 0; i < extInputs.size(); ++i) {
    if (extInputs[i].isRowBroadcast) {
      os << "    float *b_in" << i << " = reinterpret_cast<float *>(tbase + " << off << "u);\n";
      off += kRowSlotBytes;
    } else {
      os << "    float *s_in" << i << "[2] = { reinterpret_cast<float *>(tbase + " << off
         << "u), reinterpret_cast<float *>(tbase + " << (off + kRowSlotBytes) << "u) };\n";
      off += 2u * kRowSlotBytes;
    }
  }
  for (size_t h = 0; h < handoffNames.size(); ++h) {
    os << "    float *vtcm_handoff_" << h << " = reinterpret_cast<float *>(tbase + "
       << off << "u); // VTCM-resident cross-op handoff (0 DDR round-trip!)\n";
    off += kRowSlotBytes;
  }
  os << "    float *vtcm_scratch = reinterpret_cast<float *>(tbase + " << off
     << "u); // VTCM intermediate materialization (0 duplicate exp!)\n";
  off += kRowSlotBytes;
  for (size_t o = 0; o < extOutputs.size(); ++o) {
    os << "    float *s_out" << o << "[2] = { reinterpret_cast<float *>(tbase + " << off
       << "u), reinterpret_cast<float *>(tbase + " << (off + kRowSlotBytes) << "u) };\n";
    off += 2u * kRowSlotBytes;
  }

  // Load any broadcast weights once into VTCM
  for (size_t i = 0; i < extInputs.size(); ++i) {
    if (extInputs[i].isRowBroadcast) {
      os << "    ft_hx::udma_wait_desc(ft_hx::udma_copy_1d(c->rt, tid, c->in" << i
         << ", b_in" << i << ", row_bytes, true));\n";
    }
  }

  os << "    FlagTreeUdmaDesc *in_done[2] = {nullptr, nullptr};\n";
  os << "    FlagTreeUdmaDesc *out_done[2] = {nullptr, nullptr};\n";
  os << "    auto issue_row_in = [&](uint32_t r, uint32_t s) {\n";
  os << "        FlagTreeUdmaDesc *last = nullptr;\n";
  for (size_t i = 0; i < extInputs.size(); ++i) {
    if (!extInputs[i].isRowBroadcast) {
      os << "        last = ft_hx::udma_copy_1d(c->rt, tid, c->in" << i
         << " + r * c->cols, s_in" << i << "[s], row_bytes, true);\n";
    }
  }
  os << "        in_done[s] = last;\n";
  os << "    };\n";

  os << "    issue_row_in(r_start, 0u);\n";
  os << "    for (uint32_t r = r_start; r < r_end; ++r) {\n";
  os << "        const uint32_t cur = (r - r_start) & 1u, nxt = cur ^ 1u;\n";
  os << "        if (r + 1u < r_end) {\n";
  os << "            ft_hx::udma_wait_desc(out_done[nxt]);\n";
  os << "            out_done[nxt] = nullptr;\n";
  os << "            issue_row_in(r + 1u, nxt);\n";
  os << "        }\n";
  os << "        ft_hx::udma_wait_desc(in_done[cur]);\n";
  os << "        in_done[cur] = nullptr;\n";
  // Execute ALL bundled stages sequentially completely inside VTCM!
  for (size_t si = 0; si < stages.size(); ++si) {
    os << "        stage_" << si << "_row(c->cols";
    for (auto [isH, idx] : stageInBind[si]) {
      if (isH)
        os << ", vtcm_handoff_" << idx;
      else if (extInputs[idx].isRowBroadcast)
        os << ", b_in" << idx;
      else
        os << ", s_in" << idx << "[cur]";
    }
    for (auto [isH, idx] : stageOutBind[si]) {
      if (isH)
        os << ", vtcm_handoff_" << idx;
      else
        os << ", s_out" << idx << "[cur]";
    }
    os << ", vtcm_scratch, c->args);\n";
  }
  os << "        FlagTreeUdmaDesc *olast = nullptr;\n";
  for (size_t o = 0; o < extOutputs.size(); ++o)
    os << "        olast = ft_hx::udma_copy_1d(c->rt, tid, s_out" << o
       << "[cur], c->out" << o << " + r * c->cols, row_bytes, true);\n";
  os << "        out_done[cur] = olast;\n";
  os << "    }\n";
  os << "    ft_hx::udma_wait_desc(out_done[0]);\n";
  os << "    ft_hx::udma_wait_desc(out_done[1]);\n";
  os << "}\n\n";

  // Layer-2 entry point (ZERO QuRT, ZERO HAP!)
  os << "extern \"C\" int flagtree_kernel_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                        const FlagTreeLaunchArgs *args) {\n";
  os << "    if (!rt || !args) return -1;\n";
  if (!descStructName.empty() && descBufIdx >= 0) {
    os << "    auto *desc = reinterpret_cast<" << descStructName
       << " *>(args->bufs[" << descBufIdx << "]);\n";
    if (hasXViewShape) {
      os << "    const uint32_t rows = static_cast<uint32_t>(desc->x_view.shape[0]);\n";
      os << "    const uint32_t cols = static_cast<uint32_t>(desc->x_view.shape[1]);\n";
    } else {
      os << "    const uint32_t rows = static_cast<uint32_t>(desc->rows);\n";
      os << "    const uint32_t cols = static_cast<uint32_t>(desc->cols);\n";
    }
    os << "    const int32_t mode = desc->mode;\n";
    os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  } else {
    os << "    struct DefaultRowDesc { int32_t rows; int32_t cols; int32_t mode; int32_t iters; int32_t elapsed_us; };\n";
    os << "    auto *desc = reinterpret_cast<DefaultRowDesc *>(args->bufs[args->num_bufs - 1u]);\n";
    os << "    const uint32_t rows = static_cast<uint32_t>(desc->rows);\n";
    os << "    const uint32_t cols = static_cast<uint32_t>(desc->cols);\n";
    os << "    const int32_t mode = desc->mode;\n";
    os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  }
  os << "    if (cols > " << kMaxRowCols << "u) return -3;\n";
  os << "    RowBundleCtx ctx{};\n";
  os << "    ctx.rt = rt;\n";
  os << "    ctx.args = args;\n";
  os << "    ctx.rows = rows;\n";
  os << "    ctx.cols = cols;\n";
  for (size_t i = 0; i < extInputs.size(); ++i)
    os << "    ctx.in" << i << " = " << extInputs[i].gmExpr << ";\n";
  for (size_t o = 0; o < extOutputs.size(); ++o)
    os << "    ctx.out" << o << " = " << extOutputs[o].gmExpr << ";\n";
  os << "    void *lease = nullptr;\n";
  os << "    uint32_t got_vtcm = 0;\n";
  os << "    const uint32_t req_vtcm = " << perThreadVtcm << "u * rt->num_hvx_threads;\n";
  os << "    ctx.vtcm = rt->vtcm_acquire(rt->impl, req_vtcm, 0, &got_vtcm, &lease);\n";
  os << "    if (!ctx.vtcm) return -2;\n";
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        if (mode == 2) row_bundle_worker(&ctx, 0u, 1u);\n";
  os << "        else rt->parallel_for(rt->impl, row_bundle_worker, &ctx);\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    rt->vtcm_release(rt->impl, lease);\n";
  if (hasRowsDone)
    os << "    desc->rows_done = static_cast<int32_t>(rows);\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    return 0;\n}\n";
}


} // namespace mlir::triton::hexagon::emitter
