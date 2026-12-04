//===- EmitQuantAndAttn.cpp - Topologies E, F & G: Quantized W4A16/Q8_0, GQA Decode & QK-Norm+RoPE+KV ===//
#include "HexagonEmitterCommon.h"

namespace mlir::triton::hexagon::emitter {

// ============================================================================
// 6C. Emit Topology E: CommonIR Quantized Matrix Primitives (Q8_0 & W4A16)
//     - Pure-ISA HVX vrmpy (128 INT8 MACs/insn!) + 4-insn W4A16 nibble unpack
//     - 4-Thread Double-Buffered L2-Bypass UDMA Weight Streaming (100% sequential!)
//     - Dynamic Block-32 FP32->INT8 Activation Quantization in VTCM (< 5 us)
//     - Batched M=1..16 Register Reuse (4 rows x 32 channels/iter)
//     - 100% Compiler-Generated Fused SSA Epilogue (HvxSsaEmitter, ZERO microkernel!)
// ============================================================================
void emitQuantMatmulKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                                  const hx::HexagonTargetSpec &spec) {
  const bool isW4 = (st.quantMode == "w4a16" || st.quantMode == "q4_0" || st.quantMode == "int4");
  const std::string modeLabel = isW4 ? "W4A16 (INT4 nibble + vrmpy_VubRb)" : "Q8_0 (INT8 + vrmpy_VbVb)";

  bool anyResidual = false;
  for (auto &[val, idx] : st.toTensorToInputIdx) {
    Value buf = st.inputs[idx].bufVal;
    if (auto alloc = buf.getDefiningOp<tile::AllocOp>()) {
      if (auto c = alloc.getComment(); c && c->contains("residual"))
        anyResidual = true;
    }
  }

  auto emitQuantEpilogue = [&](int U, const std::string &fnName) {
    HvxSsaEmitter em(spec, U, false);
    bool hasBias = false;
    bool hasResidual = false;
    if (st.cubeAccTensor) {
      em.bindVectorInput(st.cubeAccTensor, "acc_vec", RegFmt::SF);
    }
    for (auto &[val, idx] : st.toTensorToInputIdx) {
      Value buf = st.inputs[idx].bufVal;
      if (st.cubeOp && (buf == st.cubeOp.getA() || buf == st.cubeOp.getB()))
        continue;
      if (auto alloc = buf.getDefiningOp<tile::AllocOp>()) {
        if (auto c = alloc.getComment(); c && c->contains("scale"))
          continue;
        if (auto c = alloc.getComment(); c && c->contains("residual")) {
          hasResidual = true;
          em.bindVectorInput(val, "res_vec", RegFmt::SF);
          continue;
        }
      }
      hasBias = true;
      em.vecMap[val] = VecVal{"vbias", RegFmt::SF, true, "vbias"};
    }
    for (Operation *op : st.computeOps)
      em.emitOp(op);

    Value epOut = st.cubeAccTensor;
    if (!st.storeTensorToOutIdx.empty())
      epOut = st.storeTensorToOutIdx.begin()->first;
    VecVal finalV = epOut ? em.ensureSF(epOut)
                          : VecVal{"acc_vec", RegFmt::SF, false, "acc_vec"};

    os << "static inline void " << fnName << "(HVX_Vector (&acc_vec)[" << U
       << "], const float *__restrict bias_col, const float *__restrict res_base, float *__restrict out_base, uint32_t out_stride) {\n";
    if (hasBias)
      os << "    const HVX_Vector vbias = *reinterpret_cast<const HVX_UVector *>(bias_col);\n";
    else
      os << "    (void)bias_col;\n";
    if (hasResidual) {
      os << "    HVX_Vector res_vec[" << U << "];\n";
      for (int u = 0; u < U; ++u)
        os << "    res_vec[" << u << "] = *reinterpret_cast<const HVX_UVector *>(res_base + " << u << "u * out_stride);\n";
    } else {
      os << "    (void)res_base;\n";
    }
    os << em.preloop;
    os << em.body;
    for (int u = 0; u < U; ++u)
      os << "    ft_hx::v_store_nt(out_base + " << u << "u * out_stride, "
         << em.lane(finalV, u) << ");\n";
    os << "}\n\n";
  };

  os << "// === Phase 3-#2 / 5A: CommonIR Quantized Matrix Primitive: " << modeLabel
     << (anyResidual ? " + Fused 2D Residual Epilogue" : "") << " ===\n";
  os << "// Pure-ISA HVX vrmpy + 4T Double-Buffered L2-Bypass UDMA + Compiler-Gen SSA Epilogue!\n\n";
  emitQuantEpilogue(1, "quant_fused_epilogue_u1");
  emitQuantEpilogue(4, "quant_fused_epilogue_u4");

  os << "struct QuantGemmDesc {\n";
  os << "    int32_t m, n, k, mode, iters, elapsed_us, status;\n";
  os << "};\n\n";

  os << "struct QuantGemmCtx {\n";
  os << "    const FlagTreeHexagonRt *rt;\n";
  os << "    const float *X;\n";
  os << "    const uint8_t *W_q;\n";
  os << "    const _Float16 *W_s;\n";
  os << "    const float *bias;\n";
  os << "    const float *res;\n";
  os << "    float *Y;\n";
  os << "    uint32_t M, N, K, nb, ng;\n";
  os << "    int32_t mode;\n";
  os << "    uint32_t wblk_bytes;\n";
  os << "    uint32_t sblk_bytes;\n";
  os << "    uint8_t *vtcm;\n";
  os << "    int8_t *x_q;\n";
  os << "    float *x_s;\n";
  os << "    int32_t *x_zsum;\n";
  os << "    uint8_t *w_pool;\n";
  os << "    uint32_t per_thread_wbytes;\n";
  os << "};\n\n";

  os << "static void quant_act_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    auto *c = static_cast<QuantGemmCtx *>(vctx);\n";
  os << "    const uint32_t total = c->M * c->ng;\n";
  os << "    for (uint32_t idx = tid; idx < total; idx += nthreads) {\n";
  os << "        const uint32_t m = idx / c->ng;\n";
  os << "        const uint32_t g = idx % c->ng;\n";
  os << "        HVX_Vector vx = *reinterpret_cast<const HVX_UVector *>(c->X + m * c->K + g * 32u);\n";
  os << "        float sc = 0.0f; int32_t qsum = 0;\n";
  os << "        ft_hx::hvx_quant_block32_f32_to_i8(vx, c->x_q + m * c->K + g * 32u, sc, qsum);\n";
  os << "        c->x_s[idx] = sc;\n";
  os << "        c->x_zsum[idx] = qsum << 3;\n";
  os << "    }\n}\n\n";

  os << "__attribute__((noinline))\n";
  os << "static void compute_nblock_32ch_m1(\n";
  os << "    const QuantGemmCtx *c, uint32_t cblk,\n";
  os << "    const HVX_Vector *__restrict wq_v, const HVX_Vector *__restrict ws_v) {\n";
  os << "    const uint32_t N = c->N, ng = c->ng, npairs = ng >> 1, col0 = cblk * 32u;\n";
  os << "    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);\n";
  if (isW4)
    os << "    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);\n";
  os << "    const int32_t *__restrict xq32 = reinterpret_cast<const int32_t *>(c->x_q);\n";
  os << "    const float *__restrict xs = c->x_s;\n";
  if (isW4)
    os << "    const int32_t *__restrict xz = c->x_zsum;\n";
  os << "    HVX_Vector out0 = Q6_V_vzero();\n";
  os << "    for (uint32_t gp = 0; gp < npairs; ++gp) {\n";
  os << "        const uint32_t g0 = 2u * gp, g1 = g0 + 1u;\n";
  os << "        HVX_VectorPair wsp = Q6_Wqf32_vmpy_VhfVhf(ws_v[gp], v_one_hf);\n";
  os << "        HVX_Vector ws0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wsp));\n";
  os << "        HVX_Vector ws1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wsp));\n";
  if (isW4) {
    os << "        const HVX_Vector *__restrict w0 = wq_v + g0 * 4u;\n";
    os << "        const int32_t *__restrict a0 = xq32 + g0 * 8u;\n";
    os << "        HVX_Vector aw0 = Q6_V_vzero();\n";
    os << "#pragma unroll\n";
    os << "        for (uint32_t j = 0; j < 4u; ++j) {\n";
    os << "            HVX_Vector wp = w0[j];\n";
    os << "            HVX_Vector wl = Q6_V_vand_VV(wp, mask0f);\n";
    os << "            HVX_Vector wh = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(wp, 4), mask0f);\n";
    os << "            aw0 = Q6_Vw_vrmpyacc_VwVubRb(aw0, wl, a0[2u * j]);\n";
    os << "            aw0 = Q6_Vw_vrmpyacc_VwVubRb(aw0, wh, a0[2u * j + 1u]);\n";
    os << "        }\n";
    os << "        aw0 = Q6_Vw_vsub_VwVw(aw0, Q6_V_vsplat_R(xz[g0]));\n";
    os << "        const HVX_Vector *__restrict w1 = wq_v + g1 * 4u;\n";
    os << "        const int32_t *__restrict a1 = xq32 + g1 * 8u;\n";
    os << "        HVX_Vector aw1 = Q6_V_vzero();\n";
    os << "#pragma unroll\n";
    os << "        for (uint32_t j = 0; j < 4u; ++j) {\n";
    os << "            HVX_Vector wp = w1[j];\n";
    os << "            HVX_Vector wl = Q6_V_vand_VV(wp, mask0f);\n";
    os << "            HVX_Vector wh = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(wp, 4), mask0f);\n";
    os << "            aw1 = Q6_Vw_vrmpyacc_VwVubRb(aw1, wl, a1[2u * j]);\n";
    os << "            aw1 = Q6_Vw_vrmpyacc_VwVubRb(aw1, wh, a1[2u * j + 1u]);\n";
    os << "        }\n";
    os << "        aw1 = Q6_Vw_vsub_VwVw(aw1, Q6_V_vsplat_R(xz[g1]));\n";
  } else {
    os << "        const HVX_Vector *__restrict w0 = wq_v + g0 * 8u;\n";
    os << "        const int32_t *__restrict a0 = xq32 + g0 * 8u;\n";
    os << "        HVX_Vector aw0 = Q6_Vw_vrmpy_VbVb(w0[0], Q6_V_vsplat_R(a0[0]));\n";
    os << "#pragma unroll\n";
    os << "        for (uint32_t j = 1u; j < 8u; ++j)\n";
    os << "            aw0 = Q6_Vw_vrmpyacc_VwVbVb(aw0, w0[j], Q6_V_vsplat_R(a0[j]));\n";
    os << "        const HVX_Vector *__restrict w1 = wq_v + g1 * 8u;\n";
    os << "        const int32_t *__restrict a1 = xq32 + g1 * 8u;\n";
    os << "        HVX_Vector aw1 = Q6_Vw_vrmpy_VbVb(w1[0], Q6_V_vsplat_R(a1[0]));\n";
    os << "#pragma unroll\n";
    os << "        for (uint32_t j = 1u; j < 8u; ++j)\n";
    os << "            aw1 = Q6_Vw_vrmpyacc_VwVbVb(aw1, w1[j], Q6_V_vsplat_R(a1[j]));\n";
  }
  os << "        HVX_Vector sc0 = ft_hx::v_mul_sf(ws0, ft_hx::v_splat_f32(xs[g0]));\n";
  os << "        HVX_Vector sc1 = ft_hx::v_mul_sf(ws1, ft_hx::v_splat_f32(xs[g1]));\n";
  if (spec.has_hvx_ieee_fp) {
    os << "        out0 = Q6_Vsf_vadd_VsfVsf(out0, Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw0), sc0));\n";
    os << "        out0 = Q6_Vsf_vadd_VsfVsf(out0, Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw1), sc1));\n";
  } else {
    os << "        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw0), sc0);\n";
    os << "        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw1), sc1);\n";
    os << "        out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1), out0));\n";
  }
  os << "    }\n";
  os << "    HVX_Vector acc_vec[1] = { out0 };\n";
  os << "    quant_fused_epilogue_u1(acc_vec, c->bias + col0, c->res ? (c->res + col0) : nullptr, c->Y + col0, N);\n";
  os << "}\n\n";

  os << "__attribute__((noinline))\n";
  os << "static void compute_nblock_32ch_batched(\n";
  os << "    const QuantGemmCtx *c, uint32_t cblk,\n";
  os << "    const HVX_Vector *__restrict wq_v, const HVX_Vector *__restrict ws_v) {\n";
  os << "    const uint32_t M = c->M, N = c->N, K = c->K, ng = c->ng, npairs = ng >> 1, col0 = cblk * 32u;\n";
  os << "    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);\n";
  if (isW4)
    os << "    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);\n";
  os << "    uint32_t m0 = 0;\n";
  os << "    for (; m0 + 4u <= M; m0 += 4u) {\n";
  os << "        const int32_t *__restrict xq0 = reinterpret_cast<const int32_t *>(c->x_q + (m0 + 0u) * K);\n";
  os << "        const int32_t *__restrict xq1 = reinterpret_cast<const int32_t *>(c->x_q + (m0 + 1u) * K);\n";
  os << "        const int32_t *__restrict xq2 = reinterpret_cast<const int32_t *>(c->x_q + (m0 + 2u) * K);\n";
  os << "        const int32_t *__restrict xq3 = reinterpret_cast<const int32_t *>(c->x_q + (m0 + 3u) * K);\n";
  os << "        HVX_Vector out[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };\n";
  os << "        for (uint32_t gp = 0; gp < npairs; ++gp) {\n";
  os << "            const uint32_t g0 = 2u * gp;\n";
  os << "            HVX_VectorPair wsp = Q6_Wqf32_vmpy_VhfVhf(ws_v[gp], v_one_hf);\n";
  os << "            HVX_Vector ws_pair[2] = { Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wsp)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wsp)) };\n";
  os << "#pragma unroll\n";
  os << "            for (uint32_t sub = 0; sub < 2u; ++sub) {\n";
  os << "                const uint32_t g = g0 + sub;\n";
  os << "                const HVX_Vector ws = ws_pair[sub];\n";
  os << "                HVX_Vector aw0 = Q6_V_vzero(), aw1 = Q6_V_vzero(), aw2 = Q6_V_vzero(), aw3 = Q6_V_vzero();\n";
  if (isW4) {
    os << "                const HVX_Vector *__restrict wg = wq_v + g * 4u;\n";
    os << "#pragma unroll\n";
    os << "                for (uint32_t j = 0; j < 4u; ++j) {\n";
    os << "                    HVX_Vector wp = wg[j];\n";
    os << "                    HVX_Vector wl = Q6_V_vand_VV(wp, mask0f);\n";
    os << "                    HVX_Vector wh = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(wp, 4), mask0f);\n";
    os << "                    const uint32_t k0 = g * 8u + 2u * j, k1 = k0 + 1u;\n";
    os << "                    aw0 = Q6_Vw_vrmpyacc_VwVubRb(aw0, wl, xq0[k0]); aw0 = Q6_Vw_vrmpyacc_VwVubRb(aw0, wh, xq0[k1]);\n";
    os << "                    aw1 = Q6_Vw_vrmpyacc_VwVubRb(aw1, wl, xq1[k0]); aw1 = Q6_Vw_vrmpyacc_VwVubRb(aw1, wh, xq1[k1]);\n";
    os << "                    aw2 = Q6_Vw_vrmpyacc_VwVubRb(aw2, wl, xq2[k0]); aw2 = Q6_Vw_vrmpyacc_VwVubRb(aw2, wh, xq2[k1]);\n";
    os << "                    aw3 = Q6_Vw_vrmpyacc_VwVubRb(aw3, wl, xq3[k0]); aw3 = Q6_Vw_vrmpyacc_VwVubRb(aw3, wh, xq3[k1]);\n";
    os << "                }\n";
    os << "                aw0 = Q6_Vw_vsub_VwVw(aw0, Q6_V_vsplat_R(c->x_zsum[(m0 + 0u) * ng + g]));\n";
    os << "                aw1 = Q6_Vw_vsub_VwVw(aw1, Q6_V_vsplat_R(c->x_zsum[(m0 + 1u) * ng + g]));\n";
    os << "                aw2 = Q6_Vw_vsub_VwVw(aw2, Q6_V_vsplat_R(c->x_zsum[(m0 + 2u) * ng + g]));\n";
    os << "                aw3 = Q6_Vw_vsub_VwVw(aw3, Q6_V_vsplat_R(c->x_zsum[(m0 + 3u) * ng + g]));\n";
  } else {
    os << "                const HVX_Vector *__restrict wg = wq_v + g * 8u;\n";
    os << "#pragma unroll\n";
    os << "                for (uint32_t j = 0; j < 8u; ++j) {\n";
    os << "                    HVX_Vector wv = wg[j];\n";
    os << "                    const uint32_t kj = g * 8u + j;\n";
    os << "                    aw0 = Q6_Vw_vrmpyacc_VwVbVb(aw0, wv, Q6_V_vsplat_R(xq0[kj]));\n";
    os << "                    aw1 = Q6_Vw_vrmpyacc_VwVbVb(aw1, wv, Q6_V_vsplat_R(xq1[kj]));\n";
    os << "                    aw2 = Q6_Vw_vrmpyacc_VwVbVb(aw2, wv, Q6_V_vsplat_R(xq2[kj]));\n";
    os << "                    aw3 = Q6_Vw_vrmpyacc_VwVbVb(aw3, wv, Q6_V_vsplat_R(xq3[kj]));\n";
    os << "                }\n";
  }
  os << "                HVX_Vector sc0 = ft_hx::v_mul_sf(ws, ft_hx::v_splat_f32(c->x_s[(m0 + 0u) * ng + g]));\n";
  os << "                HVX_Vector sc1 = ft_hx::v_mul_sf(ws, ft_hx::v_splat_f32(c->x_s[(m0 + 1u) * ng + g]));\n";
  os << "                HVX_Vector sc2 = ft_hx::v_mul_sf(ws, ft_hx::v_splat_f32(c->x_s[(m0 + 2u) * ng + g]));\n";
  os << "                HVX_Vector sc3 = ft_hx::v_mul_sf(ws, ft_hx::v_splat_f32(c->x_s[(m0 + 3u) * ng + g]));\n";
  if (spec.has_hvx_ieee_fp) {
    os << "                out[0] = Q6_Vsf_vadd_VsfVsf(out[0], Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw0), sc0));\n";
    os << "                out[1] = Q6_Vsf_vadd_VsfVsf(out[1], Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw1), sc1));\n";
    os << "                out[2] = Q6_Vsf_vadd_VsfVsf(out[2], Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw2), sc2));\n";
    os << "                out[3] = Q6_Vsf_vadd_VsfVsf(out[3], Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw3), sc3));\n";
  } else {
    os << "                out[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw0), sc0), out[0]));\n";
    os << "                out[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw1), sc1), out[1]));\n";
    os << "                out[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw2), sc2), out[2]));\n";
    os << "                out[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw3), sc3), out[3]));\n";
  }
  os << "            }\n";
  os << "        }\n";
  os << "        quant_fused_epilogue_u4(out, c->bias + col0, c->res ? (c->res + m0 * N + col0) : nullptr, c->Y + m0 * N + col0, N);\n";
  os << "    }\n";
  os << "    for (; m0 < M; ++m0) {\n";
  os << "        const int32_t *__restrict xq0 = reinterpret_cast<const int32_t *>(c->x_q + m0 * K);\n";
  os << "        HVX_Vector out0 = Q6_V_vzero();\n";
  os << "        for (uint32_t gp = 0; gp < npairs; ++gp) {\n";
  os << "            const uint32_t g0 = 2u * gp;\n";
  os << "            HVX_VectorPair wsp = Q6_Wqf32_vmpy_VhfVhf(ws_v[gp], v_one_hf);\n";
  os << "            HVX_Vector ws_pair[2] = { Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wsp)), Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wsp)) };\n";
  os << "            for (uint32_t sub = 0; sub < 2u; ++sub) {\n";
  os << "                const uint32_t g = g0 + sub;\n";
  os << "                HVX_Vector aw = Q6_V_vzero();\n";
  if (isW4) {
    os << "                const HVX_Vector *__restrict wg = wq_v + g * 4u;\n";
    os << "                for (uint32_t j = 0; j < 4u; ++j) {\n";
    os << "                    HVX_Vector wp = wg[j];\n";
    os << "                    aw = Q6_Vw_vrmpyacc_VwVubRb(aw, Q6_V_vand_VV(wp, mask0f), xq0[g * 8u + 2u * j]);\n";
    os << "                    aw = Q6_Vw_vrmpyacc_VwVubRb(aw, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(wp, 4), mask0f), xq0[g * 8u + 2u * j + 1u]);\n";
    os << "                }\n";
    os << "                aw = Q6_Vw_vsub_VwVw(aw, Q6_V_vsplat_R(c->x_zsum[m0 * ng + g]));\n";
  } else {
    os << "                const HVX_Vector *__restrict wg = wq_v + g * 8u;\n";
    os << "                for (uint32_t j = 0; j < 8u; ++j)\n";
    os << "                    aw = Q6_Vw_vrmpyacc_VwVbVb(aw, wg[j], Q6_V_vsplat_R(xq0[g * 8u + j]));\n";
  }
  os << "                HVX_Vector sc = ft_hx::v_mul_sf(ws_pair[sub], ft_hx::v_splat_f32(c->x_s[m0 * ng + g]));\n";
  if (spec.has_hvx_ieee_fp)
    os << "                out0 = Q6_Vsf_vadd_VsfVsf(out0, Q6_Vsf_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw), sc));\n";
  else
    os << "                out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ft_hx::v_f32_from_i32(aw), sc), out0));\n";
  os << "            }\n";
  os << "        }\n";
  os << "        HVX_Vector acc_vec[1] = { out0 };\n";
  os << "        quant_fused_epilogue_u1(acc_vec, c->bias + col0, c->res ? (c->res + m0 * N + col0) : nullptr, c->Y + m0 * N + col0, N);\n";
  os << "    }\n}\n\n";

  os << "static void quant_udma_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    const auto *c = static_cast<const QuantGemmCtx *>(vctx);\n";
  os << "    const uint32_t nb_per = (c->nb + nthreads - 1u) / nthreads;\n";
  os << "    const uint32_t b_start = tid * nb_per;\n";
  os << "    if (b_start >= c->nb) return;\n";
  os << "    const uint32_t b_end = (b_start + nb_per < c->nb) ? (b_start + nb_per) : c->nb;\n";
  os << "    if (c->mode == 2) {\n";
  os << "        // Mode 2: l2fetch streaming prefetch + direct HVX load (0 VTCM copy!)\n";
  os << "        auto pref = [&](uint32_t b) {\n";
  os << "            const uint8_t *wp = c->W_q + b * c->wblk_bytes;\n";
  os << "            const uint32_t rows = (c->wblk_bytes + 4095u) >> 12;\n";
  os << "            uint64_t r = (uint64_t(4096u) << 32) | (uint64_t(4096u) << 16) | uint64_t(rows);\n";
  os << "            __asm__ __volatile__(\"l2fetch(%0, %1)\" :: \"r\"(wp), \"r\"(r) : \"memory\");\n";
  os << "        };\n";
  os << "        pref(b_start);\n";
  os << "        for (uint32_t b = b_start; b < b_end; ++b) {\n";
  os << "            if (b + 1u < b_end) pref(b + 1u);\n";
  os << "            const auto *wq_v = reinterpret_cast<const HVX_Vector *>(c->W_q + b * c->wblk_bytes);\n";
  os << "            const auto *ws_v = reinterpret_cast<const HVX_Vector *>(reinterpret_cast<const uint8_t *>(c->W_s) + b * c->sblk_bytes);\n";
  os << "            if (c->M == 1u) compute_nblock_32ch_m1(c, b, wq_v, ws_v);\n";
  os << "            else compute_nblock_32ch_batched(c, b, wq_v, ws_v);\n";
  os << "        }\n";
  os << "        return;\n";
  os << "    }\n";
  os << "    const bool bypass_l2 = (c->mode == 0);\n";
  os << "    uint8_t *tbase = c->w_pool + tid * c->per_thread_wbytes;\n";
  os << "    const uint32_t slot_stride = ((c->wblk_bytes + c->sblk_bytes + 127u) & ~127u);\n";
  os << "    uint8_t *w_slot[2] = { tbase, tbase + slot_stride };\n";
  os << "    uint8_t *s_slot[2] = { w_slot[0] + c->wblk_bytes, w_slot[1] + c->wblk_bytes };\n";
  os << "    FlagTreeUdmaDesc *w_done[2] = { nullptr, nullptr };\n";
  os << "    FlagTreeUdmaDesc *s_done[2] = { nullptr, nullptr };\n";
  os << "    auto issue_blk = [&](uint32_t b, uint32_t s) {\n";
  os << "        if (c->mode == 3) {\n";
  os << "            // Mode 3: 16KB chunked UDMA (matches peak 42+ GB/s burst size!)\n";
  os << "            const uint8_t *src = c->W_q + b * c->wblk_bytes;\n";
  os << "            uint8_t *dst = w_slot[s];\n";
  os << "            uint32_t rem = c->wblk_bytes;\n";
  os << "            FlagTreeUdmaDesc *last = nullptr;\n";
  os << "            while (rem > 0u) {\n";
  os << "                uint32_t ch = (rem > 16384u) ? 16384u : rem;\n";
  os << "                last = ft_hx::udma_copy_1d(c->rt, tid, src, dst, ch, true);\n";
  os << "                src += ch; dst += ch; rem -= ch;\n";
  os << "            }\n";
  os << "            w_done[s] = last;\n";
  os << "            s_done[s] = ft_hx::udma_copy_1d(c->rt, tid, reinterpret_cast<const uint8_t *>(c->W_s) + b * c->sblk_bytes, s_slot[s], c->sblk_bytes, true);\n";
  os << "        } else {\n";
  os << "            w_done[s] = ft_hx::udma_copy_1d(c->rt, tid, c->W_q + b * c->wblk_bytes, w_slot[s], c->wblk_bytes, bypass_l2);\n";
  os << "            s_done[s] = ft_hx::udma_copy_1d(c->rt, tid, reinterpret_cast<const uint8_t *>(c->W_s) + b * c->sblk_bytes, s_slot[s], c->sblk_bytes, bypass_l2);\n";
  os << "        }\n";
  os << "    };\n";
  os << "    issue_blk(b_start, 0u);\n";
  os << "    for (uint32_t b = b_start; b < b_end; ++b) {\n";
  os << "        const uint32_t cur = (b - b_start) & 1u, nxt = cur ^ 1u;\n";
  os << "        if (b + 1u < b_end) issue_blk(b + 1u, nxt);\n";
  os << "        ft_hx::udma_wait_desc(w_done[cur]);\n";
  os << "        ft_hx::udma_wait_desc(s_done[cur]);\n";
  os << "        w_done[cur] = nullptr; s_done[cur] = nullptr;\n";
  os << "        const auto *wq_v = reinterpret_cast<const HVX_Vector *>(w_slot[cur]);\n";
  os << "        const auto *ws_v = reinterpret_cast<const HVX_Vector *>(s_slot[cur]);\n";
  os << "        if (c->M == 1u) compute_nblock_32ch_m1(c, b, wq_v, ws_v);\n";
  os << "        else compute_nblock_32ch_batched(c, b, wq_v, ws_v);\n";
  os << "    }\n}\n\n";

  // === Phase 4-#3: Unified Hybrid HMX Prefill Path (M >= 32, SAME W4A16/Q8_0 weights!) ===
  os << "struct QuantHmxPrefillCtx {\n";
  os << "    const FlagTreeHexagonRt *rt;\n";
  os << "    void *lease;\n";
  os << "    const float *X;\n";
  os << "    const uint8_t *W_q;\n";
  os << "    const _Float16 *W_s;\n";
  os << "    const float *bias;\n";
  os << "    const float *res;\n";
  os << "    float *Y;\n";
  os << "    uint32_t M, N, K, mtiles, ntiles, ktiles, nb_tiles, num_nblocks;\n";
  os << "    uint32_t wblk_bytes, sblk_bytes;\n";
  os << "    uint32_t k_offset, wchunk_bytes, schunk_bytes, k_is_first, k_is_last;\n";
  os << "    uint8_t *scales_vtcm;\n";
  os << "    uint8_t *a_vtcm;\n";
  os << "    uint8_t *b_vtcm[2];\n";
  os << "    uint8_t *c_ring[2];\n";
  os << "    uint8_t *w_stage_q;\n";
  os << "    uint8_t *w_stage_s;\n";
  os << "    alignas(64) volatile uint32_t b_ready[128];\n";
  os << "    alignas(64) volatile uint32_t b_consumed[128];\n";
  os << "    alignas(64) volatile uint32_t b_bar_cnt[128];\n";
  os << "    alignas(64) volatile uint32_t c_ready[2048];\n";
  os << "    alignas(64) volatile uint32_t c_consumed[2048];\n";
  os << "    alignas(64) volatile uint32_t hvx_ep_cnt[2048];\n";
  os << "    int hmx_rc;\n";
  os << "};\n\n";

  os << "static void quant_hmx_pack_a_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    auto *c = static_cast<QuantHmxPrefillCtx *>(vctx);\n";
  os << "    const uint32_t total = c->mtiles * c->ktiles;\n";
  os << "    const uint32_t stride_b = c->K * 4u;\n";
  os << "    for (uint32_t idx = tid; idx < total; idx += nthreads) {\n";
  os << "        if (idx + nthreads < total) {\n";
  os << "            const uint32_t nidx = idx + nthreads;\n";
  os << "            const uint32_t nmt = nidx / c->ktiles, nkt = nidx % c->ktiles;\n";
  os << "            ft_hx::l2fetch_2d(c->X + (nmt * 32u) * c->K + (c->k_offset + nkt) * 32u, 128u, 32u, stride_b);\n";
  os << "        }\n";
  os << "        const uint32_t mt = idx / c->ktiles;\n";
  os << "        const uint32_t kt = idx % c->ktiles;\n";
  os << "        ft_hx::hvx_pack_f32_to_hmx_tile_32x32(\n";
  os << "            c->X + (mt * 32u) * c->K + (c->k_offset + kt) * 32u, static_cast<int>(c->K),\n";
  os << "            c->a_vtcm + idx * ft_hx::kHmxTileBytes);\n";
  os << "    }\n}\n\n";

  os << "static inline uint32_t quant_hmx_issue_w_udma(\n";
  os << "    const QuantHmxPrefillCtx *c, uint32_t tid, uint32_t nb_start,\n";
  os << "    uint32_t nt_begin, uint32_t nt_end, FlagTreeUdmaDesc **descs) {\n";
  os << "    const uint32_t my_nts = nt_end - nt_begin;\n";
  os << "    if (my_nts == 0u) return 0u;\n";
  os << "    if (c->k_is_first && c->k_is_last) {\n";
  os << "        descs[0] = ft_hx::udma_copy_1d(c->rt, tid, c->W_q + (nb_start + nt_begin) * c->wblk_bytes,\n";
  os << "                                       c->w_stage_q + nt_begin * c->wchunk_bytes, my_nts * c->wchunk_bytes, true);\n";
  os << "        descs[1] = ft_hx::udma_copy_1d(c->rt, tid, reinterpret_cast<const uint8_t *>(c->W_s) + (nb_start + nt_begin) * c->sblk_bytes,\n";
  os << "                                       c->w_stage_s + nt_begin * c->schunk_bytes, my_nts * c->schunk_bytes, true);\n";
  os << "        return 2u;\n";
  os << "    }\n";
  os << "    uint32_t nd = 0;\n";
  os << "    const uint32_t wq_off = c->k_offset * " << (isW4 ? "512u" : "1024u") << ";\n";
  os << "    const uint32_t ws_off = (c->k_offset >> 1) * 128u;\n";
  os << "    for (uint32_t nt = nt_begin; nt < nt_end; ++nt) {\n";
  os << "        descs[nd++] = ft_hx::udma_copy_1d(c->rt, tid, c->W_q + (nb_start + nt) * c->wblk_bytes + wq_off,\n";
  os << "                                          c->w_stage_q + nt * c->wchunk_bytes, c->wchunk_bytes, true);\n";
  os << "        descs[nd++] = ft_hx::udma_copy_1d(c->rt, tid, reinterpret_cast<const uint8_t *>(c->W_s) + (nb_start + nt) * c->sblk_bytes + ws_off,\n";
  os << "                                          c->w_stage_s + nt * c->schunk_bytes, c->schunk_bytes, true);\n";
  os << "    }\n";
  os << "    return nd;\n}\n\n";

  os << "static inline void quant_hmx_dequant_from_stage(QuantHmxPrefillCtx *c, uint32_t slot,\n";
  os << "                                                uint32_t nt_begin, uint32_t nt_end,\n";
  os << "                                                uint32_t slice_idx, uint32_t num_slices) {\n";
  os << "    const uint32_t my_nts = nt_end - nt_begin;\n";
  os << "    if (my_nts == 0u) return;\n";
  os << "    const uint32_t kpairs = c->ktiles >> 1;\n";
  os << "    const uint32_t total = my_nts * kpairs;\n";
  os << "    const uint32_t s_begin = (total * slice_idx) / num_slices;\n";
  os << "    const uint32_t s_end   = (total * (slice_idx + 1u)) / num_slices;\n";
  os << "    uint8_t *bdst = c->b_vtcm[slot];\n";
  os << "    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);\n";
  os << "    for (uint32_t loc = s_begin; loc < s_end; ++loc) {\n";
  os << "        const uint32_t nt = nt_begin + (loc / kpairs);\n";
  os << "        const uint32_t gp = loc % kpairs;\n";
  os << "        const HVX_Vector *wq_blk = reinterpret_cast<const HVX_Vector *>(c->w_stage_q + nt * c->wchunk_bytes);\n";
  os << "        const HVX_Vector *ws_blk = reinterpret_cast<const HVX_Vector *>(c->w_stage_s + nt * c->schunk_bytes);\n";
  os << "        HVX_VectorPair wsp = Q6_Wqf32_vmpy_VhfVhf(ws_blk[gp], v_one_hf);\n";
  os << "        HVX_Vector ws0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wsp));\n";
  os << "        HVX_Vector ws1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wsp));\n";
  os << "        const uint32_t g0 = 2u * gp, g1 = g0 + 1u;\n";
  os << "        uint8_t *t0 = bdst + (nt * c->ktiles + g0) * ft_hx::kHmxTileBytes;\n";
  os << "        uint8_t *t1 = bdst + (nt * c->ktiles + g1) * ft_hx::kHmxTileBytes;\n";
  if (isW4) {
    os << "        ft_hx::hvx_dequant_w4a16_to_hmx_tile_32x32(wq_blk + g0 * 4u, ws0, t0);\n";
    os << "        ft_hx::hvx_dequant_w4a16_to_hmx_tile_32x32(wq_blk + g1 * 4u, ws1, t1);\n";
  } else {
    os << "        ft_hx::hvx_dequant_q8_0_to_hmx_tile_32x32(wq_blk + g0 * 8u, ws0, t0);\n";
    os << "        ft_hx::hvx_dequant_q8_0_to_hmx_tile_32x32(wq_blk + g1 * 8u, ws1, t1);\n";
  }
  os << "    }\n}\n\n";

  os << "static void quant_hmx_b0_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    auto *c = static_cast<QuantHmxPrefillCtx *>(vctx);\n";
  os << "    const uint32_t nb_count = (c->nb_tiles <= c->ntiles) ? c->nb_tiles : c->ntiles;\n";
  os << "    const uint32_t nt_begin = (nb_count * tid) / nthreads;\n";
  os << "    const uint32_t nt_end   = (nb_count * (tid + 1u)) / nthreads;\n";
  os << "    FlagTreeUdmaDesc *descs[32];\n";
  os << "    const uint32_t nd = quant_hmx_issue_w_udma(c, tid, 0u, nt_begin, nt_end, descs);\n";
  os << "    for (uint32_t i = 0; i < nd; ++i) ft_hx::udma_wait_desc(descs[i]);\n";
  os << "    quant_hmx_dequant_from_stage(c, 0u, nt_begin, nt_end, 0u, 1u);\n";
  os << "}\n\n";

  os << "static void quant_hmx_async_fn(void *vctx) {\n";
  os << "    auto *c = static_cast<QuantHmxPrefillCtx *>(vctx);\n";
  os << "    if (c->rt->hmx_lock(c->rt->impl, c->lease) != 0) { c->hmx_rc = -10; return; }\n";
  os << "    ft_hx::hmx_set_scales_f16(c->scales_vtcm);\n";
  os << "    const uint32_t ktiles = c->ktiles;\n";
  os << "    uint32_t step = 0;\n";
  os << "    for (uint32_t nb = 0; nb < c->num_nblocks; ++nb) {\n";
  os << "        while (!__atomic_load_n(&c->b_ready[nb], __ATOMIC_ACQUIRE)) {\n";
  os << "            __asm__ __volatile__(\"pause(#8)\" ::: \"memory\");\n";
  os << "        }\n";
  os << "        const uint32_t nb_start = nb * c->nb_tiles;\n";
  os << "        const uint32_t nb_count = (nb_start + c->nb_tiles <= c->ntiles) ? c->nb_tiles : (c->ntiles - nb_start);\n";
  os << "        const uint8_t *b_base = c->b_vtcm[nb & 1u];\n";
  os << "        for (uint32_t mt = 0; mt < c->mtiles; ++mt, ++step) {\n";
  os << "            if (step >= 2u) {\n";
  os << "                while (!__atomic_load_n(&c->c_consumed[step - 2u], __ATOMIC_ACQUIRE)) {\n";
  os << "                    __asm__ __volatile__(\"pause(#8)\" ::: \"memory\");\n";
  os << "                }\n";
  os << "            }\n";
  os << "            const uint8_t *a_row = c->a_vtcm + mt * ktiles * ft_hx::kHmxTileBytes;\n";
  os << "            uint8_t *c_strip = c->c_ring[step & 1u];\n";
  os << "            for (uint32_t nt = 0; nt < nb_count; ++nt) {\n";
  os << "                const uint8_t *b_col = b_base + nt * ktiles * ft_hx::kHmxTileBytes;\n";
  os << "                ft_hx::hmx_clracc_f16();\n";
  os << "                for (uint32_t ks = 0; ks < ktiles; ks += 32u) {\n";
  os << "                    const uint32_t kc = (ks + 32u <= ktiles) ? 32u : (ktiles - ks);\n";
  os << "                    ft_hx::hmx_deep_mm_f16(a_row + ks * ft_hx::kHmxTileBytes,\n";
  os << "                                           b_col + ks * ft_hx::kHmxTileBytes, kc);\n";
  os << "                }\n";
  os << "                ft_hx::hmx_store_after_f16(c_strip + nt * ft_hx::kHmxTileBytes);\n";
  os << "            }\n";
  os << "            ft_hx::hmx_scalar_probe(c_strip + (nb_count - 1u) * ft_hx::kHmxTileBytes);\n";
  os << "            __atomic_store_n(&c->c_ready[step], 1u, __ATOMIC_RELEASE);\n";
  os << "        }\n";
  os << "        __atomic_store_n(&c->b_consumed[nb], 1u, __ATOMIC_RELEASE);\n";
  os << "    }\n";
  os << "    c->rt->hmx_unlock(c->rt->impl, c->lease);\n";
  os << "    c->hmx_rc = 0;\n";
  os << "}\n\n";

  os << "static void quant_hmx_hvx_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    auto *c = static_cast<QuantHmxPrefillCtx *>(vctx);\n";
  os << "    uint32_t step = 0;\n";
  os << "    for (uint32_t nb = 0; nb < c->num_nblocks; ++nb) {\n";
  os << "        const uint32_t nb_start = nb * c->nb_tiles;\n";
  os << "        const uint32_t nb_count = (nb_start + c->nb_tiles <= c->ntiles) ? c->nb_tiles : (c->ntiles - nb_start);\n";
  os << "        const bool pref_b = (nb + 1u < c->num_nblocks);\n";
  os << "        uint32_t nxt_start = 0u, nxt_count = 0u, nt_begin = 0u, nt_end = 0u, nd = 0u;\n";
  os << "        FlagTreeUdmaDesc *descs[32];\n";
  os << "        if (pref_b) {\n";
  os << "            while (!__atomic_load_n(&c->b_ready[nb], __ATOMIC_ACQUIRE)) {\n";
  os << "                __asm__ __volatile__(\"pause(#8)\" ::: \"memory\");\n";
  os << "            }\n";
  os << "            if (nb >= 1u) {\n";
  os << "                while (!__atomic_load_n(&c->b_consumed[nb - 1u], __ATOMIC_ACQUIRE)) {\n";
  os << "                    __asm__ __volatile__(\"pause(#8)\" ::: \"memory\");\n";
  os << "                }\n";
  os << "            }\n";
  os << "            nxt_start = (nb + 1u) * c->nb_tiles;\n";
  os << "            nxt_count = (nxt_start + c->nb_tiles <= c->ntiles) ? c->nb_tiles : (c->ntiles - nxt_start);\n";
  os << "            nt_begin = (nxt_count * tid) / nthreads;\n";
  os << "            nt_end   = (nxt_count * (tid + 1u)) / nthreads;\n";
  os << "            nd = quant_hmx_issue_w_udma(c, tid, nxt_start, nt_begin, nt_end, descs);\n";
  os << "        }\n";
  os << "        for (uint32_t mt = 0; mt < c->mtiles; ++mt, ++step) {\n";
  os << "            if (pref_b && c->mtiles > 1u && mt >= 1u) {\n";
  os << "                if (mt == 1u) {\n";
  os << "                    for (uint32_t i = 0; i < nd; ++i) ft_hx::udma_wait_desc(descs[i]);\n";
  os << "                    nd = 0u;\n";
  os << "                }\n";
  os << "                quant_hmx_dequant_from_stage(c, (nb + 1u) & 1u, nt_begin, nt_end, mt - 1u, c->mtiles - 1u);\n";
  os << "                if (mt + 1u == c->mtiles) {\n";
  os << "                    if (__atomic_add_fetch(&c->b_bar_cnt[nb + 1u], 1u, __ATOMIC_ACQ_REL) == nthreads) {\n";
  os << "                        __atomic_store_n(&c->b_ready[nb + 1u], 1u, __ATOMIC_RELEASE);\n";
  os << "                    }\n";
  os << "                }\n";
  os << "            }\n";
  os << "            while (!__atomic_load_n(&c->c_ready[step], __ATOMIC_ACQUIRE)) {\n";
  os << "                __asm__ __volatile__(\"pause(#8)\" ::: \"memory\");\n";
  os << "            }\n";
  os << "            const uint8_t *c_strip = c->c_ring[step & 1u];\n";
  os << "            const bool k_first = (c->k_is_first != 0u);\n";
  os << "            const bool k_last  = (c->k_is_last  != 0u);\n";
  os << "            for (uint32_t nt = tid; nt < nb_count; nt += nthreads) {\n";
  os << "                const uint32_t col0 = (nb_start + nt) * 32u;\n";
  os << "                const HVX_Vector *accv = reinterpret_cast<const HVX_Vector *>(c_strip + nt * ft_hx::kHmxTileBytes);\n";
  os << "                float *out_base = c->Y + (mt * 32u) * c->N + col0;\n";
  os << "                const float *res_base = c->res ? (c->res + (mt * 32u) * c->N + col0) : nullptr;\n";
  os << "                for (uint32_t p = 0; p < 16u; p += 2u) {\n";
  os << "                    HVX_Vector q0, q1, q2, q3;\n";
  os << "                    ft_hx::hvx_unpack_acc_rowpair_qf32(accv[p],      q0, q1);\n";
  os << "                    ft_hx::hvx_unpack_acc_rowpair_qf32(accv[p + 1u], q2, q3);\n";
  os << "                    HVX_Vector av[4] = { Q6_Vsf_equals_Vqf32(q0), Q6_Vsf_equals_Vqf32(q1),\n";
  os << "                                         Q6_Vsf_equals_Vqf32(q2), Q6_Vsf_equals_Vqf32(q3) };\n";
  os << "                    float *ob = out_base + (2u * p) * c->N;\n";
  os << "                    const float *rb = res_base ? (res_base + (2u * p) * c->N) : nullptr;\n";
  os << "                    if (k_first && k_last) {\n";
  os << "                        quant_fused_epilogue_u4(av, c->bias + col0, rb, ob, c->N);\n";
  os << "                    } else if (k_first) {\n";
  os << "                        for (uint32_t u = 0; u < 4u; ++u)\n";
  os << "                            ft_hx::v_store_nt(ob + u * c->N, av[u]);\n";
  os << "                    } else {\n";
  os << "                        for (uint32_t u = 0; u < 4u; ++u) {\n";
  os << "                            HVX_Vector pv = *reinterpret_cast<const HVX_UVector *>(ob + u * c->N);\n";
  os << "                            av[u] = ft_hx::v_add_sf(pv, av[u]);\n";
  os << "                        }\n";
  os << "                        if (k_last) {\n";
  os << "                            quant_fused_epilogue_u4(av, c->bias + col0, rb, ob, c->N);\n";
  os << "                        } else {\n";
  os << "                            for (uint32_t u = 0; u < 4u; ++u)\n";
  os << "                                ft_hx::v_store_nt(ob + u * c->N, av[u]);\n";
  os << "                        }\n";
  os << "                    }\n";
  os << "                }\n";
  os << "            }\n";
  os << "            if (__atomic_add_fetch(&c->hvx_ep_cnt[step], 1u, __ATOMIC_ACQ_REL) == nthreads) {\n";
  os << "                __atomic_store_n(&c->c_consumed[step], 1u, __ATOMIC_RELEASE);\n";
  os << "            }\n";
  os << "            if (pref_b && c->mtiles == 1u) {\n";
  os << "                for (uint32_t i = 0; i < nd; ++i) ft_hx::udma_wait_desc(descs[i]);\n";
  os << "                nd = 0u;\n";
  os << "                quant_hmx_dequant_from_stage(c, (nb + 1u) & 1u, nt_begin, nt_end, 0u, 1u);\n";
  os << "                if (__atomic_add_fetch(&c->b_bar_cnt[nb + 1u], 1u, __ATOMIC_ACQ_REL) == nthreads) {\n";
  os << "                    __atomic_store_n(&c->b_ready[nb + 1u], 1u, __ATOMIC_RELEASE);\n";
  os << "                }\n";
  os << "            }\n";
  os << "        }\n";
  os << "    }\n}\n\n";

  os << "static int quant_hmx_prefill_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                    const FlagTreeLaunchArgs *args,\n";
  os << "                                    QuantGemmDesc *desc, uint32_t M, uint32_t N, uint32_t K,\n";
  os << "                                    uint32_t wblk_bytes, uint32_t sblk_bytes, int32_t iters) {\n";
  os << "    const uint32_t total_mt = M >> 5, ntiles = N >> 5, total_kt = K >> 5;\n";
  os << "    const uint32_t max_vtcm = 7424u * 1024u;\n";
  os << "    // Balanced K-tiling for large K (> 4096, e.g. down_proj K=9728 -> 3 chunks of 102,102,100)!\n";
  os << "    const uint32_t n_kchunks = (total_kt <= 128u) ? 1u : ((total_kt + 111u) / 112u);\n";
  os << "    const uint32_t kchunk_max = (n_kchunks == 1u) ? total_kt : ((((total_kt + n_kchunks - 1u) / n_kchunks) + 1u) & ~1u);\n";
  os << "    uint32_t max_a_mt = (3584u * 1024u) / (kchunk_max * 2048u);\n";
  os << "    if (max_a_mt < 1u) max_a_mt = 1u;\n";
  os << "    if (max_a_mt > 16u) max_a_mt = 16u;\n";
  os << "    const uint32_t chunk_mt_max = (total_mt <= max_a_mt) ? total_mt : max_a_mt;\n";
  os << "    const uint32_t a_bytes_max = chunk_mt_max * kchunk_max * 2048u;\n";
  os << "    const uint32_t wchunk_max = kchunk_max * " << (isW4 ? "512u" : "1024u") << ";\n";
  os << "    const uint32_t schunk_max = (kchunk_max >> 1) * 128u;\n";
  os << "    const uint32_t per_nt_bytes = 2u * (kchunk_max + 1u) * 2048u + wchunk_max + schunk_max;\n";
  os << "    uint32_t nb_tiles = ((max_vtcm - 2048u - a_bytes_max) / per_nt_bytes) & ~3u;\n";
  os << "    if (nb_tiles < 4u) nb_tiles = ((max_vtcm - 2048u - a_bytes_max) / per_nt_bytes) & ~1u;\n";
  os << "    if (nb_tiles > 48u) nb_tiles = 48u;\n";
  os << "    if (nb_tiles > ntiles) nb_tiles = ntiles;\n";
  os << "    if (nb_tiles < 2u) nb_tiles = 2u;\n";
  os << "    const uint32_t num_nblocks = (ntiles + nb_tiles - 1u) / nb_tiles;\n";
  os << "    if (num_nblocks > 128u || num_nblocks * chunk_mt_max > 2048u) { desc->status = -6; return -6; }\n";
  os << "    const uint32_t a_bytes = chunk_mt_max * kchunk_max * 2048u;\n";
  os << "    const uint32_t b_bytes = nb_tiles * kchunk_max * 2048u;\n";
  os << "    const uint32_t c_bytes = nb_tiles * 2048u;\n";
  os << "    const uint32_t wq_stage_bytes = (nb_tiles * wchunk_max + 127u) & ~127u;\n";
  os << "    const uint32_t ws_stage_bytes = (nb_tiles * schunk_max + 127u) & ~127u;\n";
  os << "    const uint32_t req_vtcm = 2048u + a_bytes + 2u * b_bytes + 2u * c_bytes + wq_stage_bytes + ws_stage_bytes;\n";
  os << "    void *lease = nullptr; uint32_t got_vtcm = 0;\n";
  os << "    uint8_t *vtcm = rt->vtcm_acquire(rt->impl, req_vtcm, 1, &got_vtcm, &lease);\n";
  os << "    if (!vtcm) { desc->status = -4; return -4; }\n";
  os << "    static QuantHmxPrefillCtx ctx;\n";
  os << "    ctx.rt = rt; ctx.lease = lease;\n";
  os << "    ctx.W_q = reinterpret_cast<const uint8_t *>(args->bufs[1]);\n";
  os << "    ctx.W_s = reinterpret_cast<const _Float16 *>(args->bufs[2]);\n";
  os << "    ctx.bias = reinterpret_cast<const float *>(args->bufs[3]);\n";
  os << "    ctx.N = N; ctx.K = K; ctx.ntiles = ntiles;\n";
  os << "    ctx.nb_tiles = nb_tiles; ctx.num_nblocks = num_nblocks;\n";
  os << "    ctx.wblk_bytes = wblk_bytes; ctx.sblk_bytes = sblk_bytes;\n";
  os << "    ctx.scales_vtcm = vtcm;\n";
  os << "    ctx.a_vtcm = vtcm + 2048u;\n";
  os << "    ctx.b_vtcm[0] = ctx.a_vtcm + a_bytes;\n";
  os << "    ctx.b_vtcm[1] = ctx.b_vtcm[0] + b_bytes;\n";
  os << "    ctx.c_ring[0] = ctx.b_vtcm[1] + b_bytes;\n";
  os << "    ctx.c_ring[1] = ctx.c_ring[0] + c_bytes;\n";
  os << "    ctx.w_stage_q = ctx.c_ring[1] + c_bytes;\n";
  os << "    ctx.w_stage_s = ctx.w_stage_q + wq_stage_bytes;\n";
  os << "    ft_hx::hmx_init_scales_f16(ctx.scales_vtcm);\n";
  os << "    const float *X_all = reinterpret_cast<const float *>(args->bufs[0]);\n";
  if (anyResidual) {
    os << "    const float *Res_all = reinterpret_cast<const float *>(args->bufs[4]);\n";
    os << "    float *Y_all = reinterpret_cast<float *>(args->bufs[5]);\n";
  } else {
    os << "    const float *Res_all = nullptr;\n";
    os << "    float *Y_all = reinterpret_cast<float *>(args->bufs[4]);\n";
  }
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        for (uint32_t mt0 = 0; mt0 < total_mt; mt0 += chunk_mt_max) {\n";
  os << "            const uint32_t cmt = (mt0 + chunk_mt_max <= total_mt) ? chunk_mt_max : (total_mt - mt0);\n";
  os << "            ctx.M = cmt * 32u; ctx.mtiles = cmt;\n";
  os << "            ctx.X = X_all + (mt0 * 32u) * K;\n";
  os << "            ctx.res = Res_all ? (Res_all + (mt0 * 32u) * N) : nullptr;\n";
  os << "            ctx.Y = Y_all + (mt0 * 32u) * N;\n";
  os << "            for (uint32_t kt0 = 0; kt0 < total_kt; kt0 += kchunk_max) {\n";
  os << "                const uint32_t kc = (kt0 + kchunk_max <= total_kt) ? kchunk_max : (total_kt - kt0);\n";
  os << "                ctx.k_offset = kt0; ctx.ktiles = kc;\n";
  os << "                ctx.wchunk_bytes = kc * " << (isW4 ? "512u" : "1024u") << ";\n";
  os << "                ctx.schunk_bytes = (kc >> 1) * 128u;\n";
  os << "                ctx.k_is_first = (kt0 == 0u) ? 1u : 0u;\n";
  os << "                ctx.k_is_last  = (kt0 + kc >= total_kt) ? 1u : 0u;\n";
  os << "                ctx.hmx_rc = 0;\n";
  os << "                rt->parallel_for(rt->impl, quant_hmx_pack_a_worker, &ctx);\n";
  os << "                rt->parallel_for(rt->impl, quant_hmx_b0_worker, &ctx);\n";
  os << "                for (uint32_t nb = 0; nb < num_nblocks; ++nb) {\n";
  os << "                    ctx.b_ready[nb] = (nb == 0u) ? 1u : 0u;\n";
  os << "                    ctx.b_consumed[nb] = 0u; ctx.b_bar_cnt[nb] = 0u;\n";
  os << "                }\n";
  os << "                const uint32_t tot_s = num_nblocks * cmt;\n";
  os << "                for (uint32_t s = 0; s < tot_s; ++s) {\n";
  os << "                    ctx.c_ready[s] = 0u; ctx.c_consumed[s] = 0u; ctx.hvx_ep_cnt[s] = 0u;\n";
  os << "                }\n";
  os << "                rt->hmx_submit(rt->impl, quant_hmx_async_fn, &ctx);\n";
  os << "                rt->parallel_for(rt->impl, quant_hmx_hvx_worker, &ctx);\n";
  os << "                rt->hmx_wait(rt->impl);\n";
  os << "            }\n";
  os << "        }\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    rt->vtcm_release(rt->impl, lease);\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    desc->status = ctx.hmx_rc;\n";
  os << "    return ctx.hmx_rc;\n}\n\n";

  os << "extern \"C\" int flagtree_kernel_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                        const FlagTreeLaunchArgs *args) {\n";
  os << "    if (!rt || !args || args->num_bufs < " << (anyResidual ? "7u" : "6u") << ") return -1;\n";
  os << "    auto *desc = reinterpret_cast<QuantGemmDesc *>(args->bufs[args->num_bufs - 1u]);\n";
  os << "    const uint32_t M = static_cast<uint32_t>(desc->m);\n";
  os << "    const uint32_t N = static_cast<uint32_t>(desc->n);\n";
  os << "    const uint32_t K = static_cast<uint32_t>(desc->k);\n";
  os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  os << "    if (M == 0u || (N & 31u) || (K & 63u)) { desc->status = -2; return -2; }\n";
  os << "    const uint32_t nb = N >> 5, ng = K >> 5;\n";
  os << "    const uint32_t wblk_bytes = ng * " << (isW4 ? "512u" : "1024u") << ";\n";
  os << "    const uint32_t sblk_bytes = (ng >> 1) * 128u;\n";
  os << "    // Auto-dispatch M >= 32 (Prefill) to 5th-Thread Async HMX Hybrid Dequant Path!\n";
  os << "    if (M >= 32u && (M & 31u) == 0u && (N & 63u) == 0u && desc->mode == 0) {\n";
  os << "        return quant_hmx_prefill_launch(rt, args, desc, M, N, K, wblk_bytes, sblk_bytes, iters);\n";
  os << "    }\n";
  os << "    const uint32_t slot_stride = (wblk_bytes + sblk_bytes + 127u) & ~127u;\n";
  os << "    const uint32_t per_thread_wbytes = 2u * slot_stride;\n";
  os << "    const uint32_t xq_bytes = (M * K + 127u) & ~127u;\n";
  os << "    const uint32_t xs_bytes = (M * ng * 4u + 127u) & ~127u;\n";
  os << "    const uint32_t xz_bytes = (M * ng * 4u + 127u) & ~127u;\n";
  os << "    // CRITICAL QCS8550 MICROARCH FIX: keep scalar-read x_q/x_s/x_zsum in L1D/L2-cached BSS\n";
  os << "    // (1-cycle broadcast L1 hit across all 4 HVX threads vs 45-cycle uncached VTCM scalar bank stall!)\n";
  os << "    alignas(128) static int8_t  g_xq_cache[131072];\n";
  os << "    alignas(128) static float   g_xs_cache[8192];\n";
  os << "    alignas(128) static int32_t g_xz_cache[8192];\n";
  os << "    const bool use_l1_act = (M * K <= sizeof(g_xq_cache) && M * ng <= 8192u);\n";
  os << "    const uint32_t act_vtcm = use_l1_act ? 0u : (xq_bytes + xs_bytes + xz_bytes);\n";
  os << "    const uint32_t req_vtcm = act_vtcm + rt->num_hvx_threads * per_thread_wbytes + 256u;\n";
  os << "    void *lease = nullptr;\n";
  os << "    uint32_t got_vtcm = 0;\n";
  os << "    uint8_t *vtcm = rt->vtcm_acquire(rt->impl, req_vtcm, 0, &got_vtcm, &lease);\n";
  os << "    if (!vtcm) { desc->status = -4; return -4; }\n";
  os << "    QuantGemmCtx ctx{};\n";
  os << "    ctx.rt = rt;\n";
  os << "    ctx.X = reinterpret_cast<const float *>(args->bufs[0]);\n";
  os << "    ctx.W_q = reinterpret_cast<const uint8_t *>(args->bufs[1]);\n";
  os << "    ctx.W_s = reinterpret_cast<const _Float16 *>(args->bufs[2]);\n";
  os << "    ctx.bias = reinterpret_cast<const float *>(args->bufs[3]);\n";
  if (anyResidual) {
    os << "    ctx.res = reinterpret_cast<const float *>(args->bufs[4]);\n";
    os << "    ctx.Y = reinterpret_cast<float *>(args->bufs[5]);\n";
  } else {
    os << "    ctx.res = nullptr;\n";
    os << "    ctx.Y = reinterpret_cast<float *>(args->bufs[4]);\n";
  }
  os << "    ctx.M = M; ctx.N = N; ctx.K = K; ctx.nb = nb; ctx.ng = ng;\n";
  os << "    ctx.mode = desc->mode;\n";
  os << "    ctx.wblk_bytes = wblk_bytes; ctx.sblk_bytes = sblk_bytes;\n";
  os << "    ctx.vtcm = vtcm;\n";
  os << "    if (use_l1_act) {\n";
  os << "        ctx.x_q = g_xq_cache;\n";
  os << "        ctx.x_s = g_xs_cache;\n";
  os << "        ctx.x_zsum = g_xz_cache;\n";
  os << "        ctx.w_pool = vtcm;\n";
  os << "    } else {\n";
  os << "        ctx.x_q = reinterpret_cast<int8_t *>(vtcm);\n";
  os << "        ctx.x_s = reinterpret_cast<float *>(vtcm + xq_bytes);\n";
  os << "        ctx.x_zsum = reinterpret_cast<int32_t *>(vtcm + xq_bytes + xs_bytes);\n";
  os << "        ctx.w_pool = vtcm + xq_bytes + xs_bytes + xz_bytes;\n";
  os << "    }\n";
  os << "    ctx.per_thread_wbytes = per_thread_wbytes;\n";
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        if (M == 1u) quant_act_worker(&ctx, 0u, 1u);\n";
  os << "        else rt->parallel_for(rt->impl, quant_act_worker, &ctx);\n";
  os << "        rt->parallel_for(rt->impl, quant_udma_worker, &ctx);\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    rt->vtcm_release(rt->impl, lease);\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    desc->status = 0;\n";
  os << "    return 0;\n}\n";
}

// ============================================================================
// 6D. Emit Topology F: CommonIR GQA FlashAttention Decode (M=1, KV-Cache Streaming!)
//     - 4T Double-Buffered L2-Bypass UDMA Streaming of FP16 K_cache / V_cache
//     - 4x GQA Query Reuse in HVX Registers (5-insn 128-dim FP16 Q.K dot!)
//     - Single-call 4-way v_exp2_neg_sf_n<4> per 32-token KV block
//     - 1-insn Q6_W_vshuff_VVR(-4) final de-interleave -> v_store_nt
// ============================================================================
void emitGqaDecodeAttnKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                                    const hx::HexagonTargetSpec &spec) {
  (void)st;
  os << "// === Phase 4-#1: CommonIR GQA FlashAttention Decode (M=1, KV-Cache Streaming) ===\n";
  os << "// 4T Double-Buffered L2-Bypass UDMA + 5-insn FP16 Q.K + 4x GQA Register Reuse!\n";
  os << "// ZERO QuRT, ZERO HAP, ZERO vcvt, ZERO forbidden IEEE HVX!\n\n";

  os << "struct GqaDecodeDesc {\n";
  os << "    int32_t H_q, H_kv, kv_len, max_seq, D, iters, elapsed_us, status;\n";
  os << "    float scale;\n";
  os << "};\n\n";

  os << "struct GqaDecodeCtx {\n";
  os << "    const FlagTreeHexagonRt *rt;\n";
  os << "    const float *Q;        // [H_q, D] FP32\n";
  os << "    const _Float16 *K_c;   // [H_kv, max_seq, D] FP16\n";
  os << "    const _Float16 *V_c;   // [H_kv, max_seq, D] FP16\n";
  os << "    float *O;              // [H_q, D] FP32\n";
  os << "    uint8_t *vtcm;\n";
  os << "    uint32_t H_q, H_kv, G, kv_len, max_seq, D;\n";
  os << "    float scale_log2e;\n";
  os << "};\n\n";

  // Specialized ZERO-SPILL G=4, D=128 fast path:
  // - kBlk=64 (16KB K + 16KB V UDMA bursts, 2x fewer alpha rescales)
  // - 4-way parallel v_hsum4_qf32 for Q@K^T
  // - Direct FP16xFP16 Q6_Wqf32_vmpy_VhfVhf(V, prob_f16) split into 2 passes (0 V unpack, 0 spills!)
  os << "__attribute__((noinline))\n";
  os << "static void gqa_decode_head_g4_d128(\n";
  os << "    const GqaDecodeCtx *c, uint32_t tid, uint32_t kh,\n";
  os << "    uint8_t *k_slot0, uint8_t *k_slot1, uint8_t *v_slot0, uint8_t *v_slot1) {\n";
  os << "    constexpr uint32_t kBlk = 64u;\n";
  os << "    const uint32_t L = c->kv_len;\n";
  os << "    const _Float16 *Kh = c->K_c + kh * (c->max_seq * 128u);\n";
  os << "    const _Float16 *Vh = c->V_c + kh * (c->max_seq * 128u);\n";
  os << "    const float sc2 = c->scale_log2e;\n";
  os << "    const uint32_t nblks = (L + kBlk - 1u) / kBlk;\n";
  os << "    uint8_t *k_slot[2] = { k_slot0, k_slot1 };\n";
  os << "    uint8_t *v_slot[2] = { v_slot0, v_slot1 };\n";
  os << "    alignas(128) HVX_Vector q0_mem[4], q1_mem[4];\n";
  os << "    alignas(128) HVX_Vector o_mem[16]; // [0..3]=oe0, [4..7]=oo0, [8..11]=oe1, [12..15]=oo1\n";
  os << "    float m_old[4] = { -1.0e9f, -1.0e9f, -1.0e9f, -1.0e9f };\n";
  os << "    float l_old[4] = { 0.0f, 0.0f, 0.0f, 0.0f };\n";
  os << "#pragma unroll\n";
  os << "    for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "        const float *qg = c->Q + (kh * 4u + g) * 128u;\n";
  os << "        q0_mem[g] = ft_hx::v_signed_f32x2_to_f16(*reinterpret_cast<const HVX_UVector *>(qg),\n";
  os << "                                                 *reinterpret_cast<const HVX_UVector *>(qg + 32u));\n";
  os << "        q1_mem[g] = ft_hx::v_signed_f32x2_to_f16(*reinterpret_cast<const HVX_UVector *>(qg + 64u),\n";
  os << "                                                 *reinterpret_cast<const HVX_UVector *>(qg + 96u));\n";
  os << "        o_mem[g] = Q6_V_vzero(); o_mem[4u + g] = Q6_V_vzero();\n";
  os << "        o_mem[8u + g] = Q6_V_vzero(); o_mem[12u + g] = Q6_V_vzero();\n";
  os << "    }\n";
  os << "    FlagTreeUdmaDesc *k_done[2] = {nullptr, nullptr};\n";
  os << "    FlagTreeUdmaDesc *v_done[2] = {nullptr, nullptr};\n";
  os << "    auto issue_kv = [&](uint32_t bi, uint32_t s) {\n";
  os << "        const uint32_t t0 = bi * kBlk;\n";
  os << "        const uint32_t cnt = (t0 + kBlk <= L) ? kBlk : (L - t0);\n";
  os << "        const uint32_t bytes = cnt * 256u;\n";
  os << "        k_done[s] = ft_hx::udma_copy_1d(c->rt, tid, Kh + t0 * 128u, k_slot[s], bytes, true);\n";
  os << "        v_done[s] = ft_hx::udma_copy_1d(c->rt, tid, Vh + t0 * 128u, v_slot[s], bytes, true);\n";
  os << "    };\n";
  os << "    if (nblks > 0u) issue_kv(0u, 0u);\n";
  os << "    for (uint32_t bi = 0; bi < nblks; ++bi) {\n";
  os << "        const uint32_t cur = bi & 1u, nxt = cur ^ 1u;\n";
  os << "        if (bi + 1u < nblks) issue_kv(bi + 1u, nxt);\n";
  os << "        ft_hx::udma_wait_desc(k_done[cur]);\n";
  os << "        ft_hx::udma_wait_desc(v_done[cur]);\n";
  os << "        k_done[cur] = nullptr; v_done[cur] = nullptr;\n";
  os << "        const uint32_t t0 = bi * kBlk;\n";
  os << "        const uint32_t cnt = (t0 + kBlk <= L) ? kBlk : (L - t0);\n";
  os << "        const HVX_Vector *kb = reinterpret_cast<const HVX_Vector *>(k_slot[cur]);\n";
  os << "        const HVX_Vector *vb = reinterpret_cast<const HVX_Vector *>(v_slot[cur]);\n";
  os << "        alignas(128) float scores[4][64];\n";
  os << "        alignas(128) uint32_t phf[4][64];\n";
  os << "        {\n";
  os << "            const HVX_Vector q0_0 = q0_mem[0], q0_1 = q0_mem[1], q0_2 = q0_mem[2], q0_3 = q0_mem[3];\n";
  os << "            const HVX_Vector q1_0 = q1_mem[0], q1_1 = q1_mem[1], q1_2 = q1_mem[2], q1_3 = q1_mem[3];\n";
  os << "            const HVX_Vector v_sc2 = ft_hx::v_splat_f32(sc2);\n";
  os << "            auto dot4_pack8 = [&](uint32_t tk) -> HVX_Vector {\n";
  os << "                const HVX_Vector k0 = kb[2u * tk], k1 = kb[2u * tk + 1u];\n";
  os << "                HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(q0_0, k0), p10 = Q6_Wqf32_vmpy_VhfVhf(q1_0, k1);\n";
  os << "                HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(q0_1, k0), p11 = Q6_Wqf32_vmpy_VhfVhf(q1_1, k1);\n";
  os << "                HVX_VectorPair p02 = Q6_Wqf32_vmpy_VhfVhf(q0_2, k0), p12 = Q6_Wqf32_vmpy_VhfVhf(q1_2, k1);\n";
  os << "                HVX_VectorPair p03 = Q6_Wqf32_vmpy_VhfVhf(q0_3, k0), p13 = Q6_Wqf32_vmpy_VhfVhf(q1_3, k1);\n";
  os << "                HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p00), Q6_V_hi_W(p00)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p10), Q6_V_hi_W(p10)));\n";
  os << "                HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p11), Q6_V_hi_W(p11)));\n";
  os << "                HVX_Vector a2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p02), Q6_V_hi_W(p02)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p12), Q6_V_hi_W(p12)));\n";
  os << "                HVX_Vector a3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p03), Q6_V_hi_W(p03)), Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p13), Q6_V_hi_W(p13)));\n";
  os << "                return ft_hx::v_hsum4_pack8_qf32(a0, a1, a2, a3);\n";
  os << "            };\n";
  os << "            alignas(128) float s16[32];\n";
  os << "            uint32_t t = 0;\n";
  os << "            for (; t + 4u <= cnt; t += 4u) {\n";
  os << "                HVX_Vector tk0 = dot4_pack8(t + 0u);\n";
  os << "                HVX_Vector tk1 = dot4_pack8(t + 1u);\n";
  os << "                HVX_Vector tk2 = dot4_pack8(t + 2u);\n";
  os << "                HVX_Vector tk3 = dot4_pack8(t + 3u);\n";
  os << "                *reinterpret_cast<HVX_Vector *>(s16) = ft_hx::v_hsum16_finish_sf(tk0, tk1, tk2, tk3, v_sc2);\n";
  os << "                scores[0][t+0u] = s16[0];  scores[1][t+0u] = s16[2];  scores[2][t+0u] = s16[4];  scores[3][t+0u] = s16[6];\n";
  os << "                scores[0][t+1u] = s16[8];  scores[1][t+1u] = s16[10]; scores[2][t+1u] = s16[12]; scores[3][t+1u] = s16[14];\n";
  os << "                scores[0][t+2u] = s16[16]; scores[1][t+2u] = s16[18]; scores[2][t+2u] = s16[20]; scores[3][t+2u] = s16[22];\n";
  os << "                scores[0][t+3u] = s16[24]; scores[1][t+3u] = s16[26]; scores[2][t+3u] = s16[28]; scores[3][t+3u] = s16[30];\n";
  os << "            }\n";
  os << "            for (; t < cnt; ++t) {\n";
  os << "                HVX_Vector tk0 = dot4_pack8(t);\n";
  os << "                *reinterpret_cast<HVX_Vector *>(s16) = ft_hx::v_hsum16_finish_sf(tk0, tk0, tk0, tk0, v_sc2);\n";
  os << "                scores[0][t] = s16[0]; scores[1][t] = s16[2]; scores[2][t] = s16[4]; scores[3][t] = s16[6];\n";
  os << "            }\n";
  os << "        }\n";
  os << "        for (uint32_t t = cnt; t < kBlk; ++t) {\n";
  os << "            scores[0][t] = -1.0e9f; scores[1][t] = -1.0e9f;\n";
  os << "            scores[2][t] = -1.0e9f; scores[3][t] = -1.0e9f;\n";
  os << "        }\n";
  os << "        float alpha[4];\n";
  os << "        HVX_Vector sv0[4], sv1[4];\n";
  os << "#pragma unroll\n";
  os << "        for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "            HVX_Vector s0 = *reinterpret_cast<const HVX_Vector *>(scores[g]);\n";
  os << "            HVX_Vector s1 = *reinterpret_cast<const HVX_Vector *>(scores[g] + 32u);\n";
  os << "            const float mb = ft_hx::v_hmax_sf(Q6_Vsf_vmax_VsfVsf(s0, s1));\n";
  os << "            const float mn = (mb > m_old[g]) ? mb : m_old[g];\n";
  os << "            alpha[g] = (bi == 0u) ? 0.0f : ft_hx::s_exp_f32((m_old[g] - mn) * 0.6931471805599453f);\n";
  os << "            m_old[g] = mn;\n";
  os << "            const HVX_Vector vmn = ft_hx::v_splat_f32(mn);\n";
  os << "            sv0[g] = ft_hx::v_sub_sf(s0, vmn);\n";
  os << "            sv1[g] = ft_hx::v_sub_sf(s1, vmn);\n";
  os << "        }\n";
  os << "        ft_hx::v_exp2_neg_sf_n<4>(sv0);\n";
  os << "        ft_hx::v_exp2_neg_sf_n<4>(sv1);\n";
  os << "        float lb0, lb1, lb2, lb3;\n";
  if (spec.has_hvx_ieee_fp) {
    os << "        ft_hx::v_hsum4_qf32(Q6_Vsf_vadd_VsfVsf(sv0[0], sv1[0]), Q6_Vsf_vadd_VsfVsf(sv0[1], sv1[1]),\n";
    os << "                            Q6_Vsf_vadd_VsfVsf(sv0[2], sv1[2]), Q6_Vsf_vadd_VsfVsf(sv0[3], sv1[3]),\n";
    os << "                            lb0, lb1, lb2, lb3);\n";
  } else {
    os << "        ft_hx::v_hsum4_qf32(Q6_Vqf32_vadd_VsfVsf(sv0[0], sv1[0]), Q6_Vqf32_vadd_VsfVsf(sv0[1], sv1[1]),\n";
    os << "                            Q6_Vqf32_vadd_VsfVsf(sv0[2], sv1[2]), Q6_Vqf32_vadd_VsfVsf(sv0[3], sv1[3]),\n";
    os << "                            lb0, lb1, lb2, lb3);\n";
  }
  os << "        const float lbs[4] = {lb0, lb1, lb2, lb3};\n";
  os << "#pragma unroll\n";
  os << "        for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "            *reinterpret_cast<HVX_Vector *>(phf[g])        = ft_hx::v_prob_f32_to_u16_lanes(sv0[g]);\n";
  os << "            *reinterpret_cast<HVX_Vector *>(phf[g] + 32u)  = ft_hx::v_prob_f32_to_u16_lanes(sv1[g]);\n";
  os << "            l_old[g] = (bi == 0u) ? lbs[g] : (alpha[g] * l_old[g] + lbs[g]);\n";
  os << "            if (bi > 0u) {\n";
  os << "                const HVX_Vector val = ft_hx::v_splat_f32(alpha[g]);\n";
  os << "                o_mem[g]       = ft_hx::v_mul_sf(o_mem[g],       val);\n";
  os << "                o_mem[4u + g]  = ft_hx::v_mul_sf(o_mem[4u + g],  val);\n";
  os << "                o_mem[8u + g]  = ft_hx::v_mul_sf(o_mem[8u + g],  val);\n";
  os << "                o_mem[12u + g] = ft_hx::v_mul_sf(o_mem[12u + g], val);\n";
  os << "            }\n";
  os << "        }\n";
  os << "        // Split P@V into 2 passes (d=0..63 & d=64..127): ONLY 8 acc regs live + direct Vhf*Vhf (0 spills!)\n";
  os << "        for (uint32_t half_d = 0; half_d < 2u; ++half_d) {\n";
  os << "            HVX_Vector oe[4] = { o_mem[half_d * 8u + 0u], o_mem[half_d * 8u + 1u],\n";
  os << "                                 o_mem[half_d * 8u + 2u], o_mem[half_d * 8u + 3u] };\n";
  os << "            HVX_Vector oo[4] = { o_mem[half_d * 8u + 4u], o_mem[half_d * 8u + 5u],\n";
  os << "                                 o_mem[half_d * 8u + 6u], o_mem[half_d * 8u + 7u] };\n";
  os << "            uint32_t t = 0;\n";
  os << "            for (; t + 4u <= cnt; t += 4u) {\n";
  os << "                const HVX_Vector v0 = vb[2u * (t + 0u) + half_d];\n";
  os << "                const HVX_Vector v1 = vb[2u * (t + 1u) + half_d];\n";
  os << "                const HVX_Vector v2 = vb[2u * (t + 2u) + half_d];\n";
  os << "                const HVX_Vector v3 = vb[2u * (t + 3u) + half_d];\n";
  os << "#pragma unroll\n";
  os << "                for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "                    HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(v0, Q6_Vh_vsplat_R(phf[g][t + 0u]));\n";
  os << "                    HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(v1, Q6_Vh_vsplat_R(phf[g][t + 1u]));\n";
  os << "                    HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(v2, Q6_Vh_vsplat_R(phf[g][t + 2u]));\n";
  os << "                    HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(v3, Q6_Vh_vsplat_R(phf[g][t + 3u]));\n";
  os << "                    HVX_Vector de = Q6_Vqf32_vadd_Vqf32Vqf32(\n";
  os << "                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_lo_W(p1)),\n";
  os << "                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_lo_W(p3)));\n";
  os << "                    HVX_Vector do_ = Q6_Vqf32_vadd_Vqf32Vqf32(\n";
  os << "                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p0), Q6_V_hi_W(p1)),\n";
  os << "                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(p2), Q6_V_hi_W(p3)));\n";
  os << "                    oe[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(de, oe[g]));\n";
  os << "                    oo[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(do_, oo[g]));\n";
  os << "                }\n";
  os << "            }\n";
  os << "            for (; t < cnt; ++t) {\n";
  os << "                const HVX_Vector vt = vb[2u * t + half_d];\n";
  os << "#pragma unroll\n";
  os << "                for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "                    HVX_VectorPair pt = Q6_Wqf32_vmpy_VhfVhf(vt, Q6_Vh_vsplat_R(phf[g][t]));\n";
  os << "                    oe[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(pt), oe[g]));\n";
  os << "                    oo[g] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(pt), oo[g]));\n";
  os << "                }\n";
  os << "            }\n";
  os << "#pragma unroll\n";
  os << "            for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "                o_mem[half_d * 8u + g]      = oe[g];\n";
  os << "                o_mem[half_d * 8u + 4u + g] = oo[g];\n";
  os << "            }\n";
  os << "        }\n";
  os << "    }\n";
  os << "#pragma unroll\n";
  os << "    for (uint32_t g = 0; g < 4u; ++g) {\n";
  os << "        const HVX_Vector invl = ft_hx::v_splat_f32(1.0f / l_old[g]);\n";
  os << "        float *og = c->O + (kh * 4u + g) * 128u;\n";
  os << "        HVX_VectorPair w0 = Q6_W_vshuff_VVR(ft_hx::v_mul_sf(o_mem[4u + g], invl), ft_hx::v_mul_sf(o_mem[g], invl), -4);\n";
  os << "        HVX_VectorPair w1 = Q6_W_vshuff_VVR(ft_hx::v_mul_sf(o_mem[12u + g], invl), ft_hx::v_mul_sf(o_mem[8u + g], invl), -4);\n";
  os << "        ft_hx::v_store_nt(og,        Q6_V_lo_W(w0));\n";
  os << "        ft_hx::v_store_nt(og + 32u,  Q6_V_hi_W(w0));\n";
  os << "        ft_hx::v_store_nt(og + 64u,  Q6_V_lo_W(w1));\n";
  os << "        ft_hx::v_store_nt(og + 96u,  Q6_V_hi_W(w1));\n";
  os << "    }\n}\n\n";

  os << "static void gqa_decode_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    const auto *c = static_cast<const GqaDecodeCtx *>(vctx);\n";
  os << "    const uint32_t D = c->D, G = c->G, L = c->kv_len;\n";
  os << "    if (G == 4u && D == 128u) {\n";
  os << "        constexpr uint32_t blk_bytes = 64u * 128u * 2u; // 16KB per K/V slot\n";
  os << "        uint8_t *tbase = c->vtcm + tid * (4u * blk_bytes);\n";
  os << "        for (uint32_t kh = tid; kh < c->H_kv; kh += nthreads) {\n";
  os << "            gqa_decode_head_g4_d128(c, tid, kh, tbase, tbase + blk_bytes,\n";
  os << "                                    tbase + 2u * blk_bytes, tbase + 3u * blk_bytes);\n";
  os << "        }\n";
  os << "        return;\n";
  os << "    }\n";
  os << "    constexpr uint32_t kBlk = 32u;\n";
  os << "    const uint32_t d_hf_vecs = D >> 6; // 1 for D=64, 2 for D=128\n";
  os << "    const uint32_t blk_bytes = kBlk * D * 2u; // 8KB for D=128\n";
  os << "    const uint32_t per_thread_vtcm = 4u * blk_bytes; // 2x K + 2x V = 32KB\n";
  os << "    uint8_t *tbase = c->vtcm + tid * per_thread_vtcm;\n";
  os << "    uint8_t *k_slot[2] = { tbase, tbase + blk_bytes };\n";
  os << "    uint8_t *v_slot[2] = { tbase + 2u * blk_bytes, tbase + 3u * blk_bytes };\n";
  os << "    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);\n";
  os << "    const float sc2 = c->scale_log2e;\n";
  os << "    const uint32_t nblks = (L + kBlk - 1u) / kBlk;\n";

  os << "    for (uint32_t kh = tid; kh < c->H_kv; kh += nthreads) {\n";
  os << "        const _Float16 *Kh = c->K_c + kh * (c->max_seq * D);\n";
  os << "        const _Float16 *Vh = c->V_c + kh * (c->max_seq * D);\n";
  os << "        // Pre-convert G query heads [G, D] FP32 -> FP16 HVX vectors (ZERO vcvt!)\n";
  os << "        HVX_Vector q_hf[8][2];\n";
  os << "        HVX_Vector o_e[8][2], o_o[8][2];\n";
  os << "        float m_old[8], l_old[8];\n";
  os << "        for (uint32_t g = 0; g < G; ++g) {\n";
  os << "            const float *qg = c->Q + (kh * G + g) * D;\n";
  os << "            for (uint32_t d = 0; d < d_hf_vecs; ++d) {\n";
  os << "                HVX_Vector qlo = *reinterpret_cast<const HVX_UVector *>(qg + d * 64u);\n";
  os << "                HVX_Vector qhi = *reinterpret_cast<const HVX_UVector *>(qg + d * 64u + 32u);\n";
  os << "                q_hf[g][d] = ft_hx::v_signed_f32x2_to_f16(qlo, qhi);\n";
  os << "                o_e[g][d] = Q6_V_vzero(); o_o[g][d] = Q6_V_vzero();\n";
  os << "            }\n";
  os << "            m_old[g] = -1.0e9f; l_old[g] = 0.0f;\n";
  os << "        }\n";
  os << "        FlagTreeUdmaDesc *k_done[2] = {nullptr, nullptr};\n";
  os << "        FlagTreeUdmaDesc *v_done[2] = {nullptr, nullptr};\n";
  os << "        auto issue_kv = [&](uint32_t bi, uint32_t s) {\n";
  os << "            const uint32_t t0 = bi * kBlk;\n";
  os << "            const uint32_t cnt = (t0 + kBlk <= L) ? kBlk : (L - t0);\n";
  os << "            const uint32_t bytes = cnt * D * 2u;\n";
  os << "            k_done[s] = ft_hx::udma_copy_1d(c->rt, tid, Kh + t0 * D, k_slot[s], bytes, true);\n";
  os << "            v_done[s] = ft_hx::udma_copy_1d(c->rt, tid, Vh + t0 * D, v_slot[s], bytes, true);\n";
  os << "        };\n";
  os << "        if (nblks > 0u) issue_kv(0u, 0u);\n";
  os << "        for (uint32_t bi = 0; bi < nblks; ++bi) {\n";
  os << "            const uint32_t cur = bi & 1u, nxt = cur ^ 1u;\n";
  os << "            if (bi + 1u < nblks) issue_kv(bi + 1u, nxt);\n";
  os << "            ft_hx::udma_wait_desc(k_done[cur]);\n";
  os << "            ft_hx::udma_wait_desc(v_done[cur]);\n";
  os << "            k_done[cur] = nullptr; v_done[cur] = nullptr;\n";
  os << "            const uint32_t t0 = bi * kBlk;\n";
  os << "            const uint32_t cnt = (t0 + kBlk <= L) ? kBlk : (L - t0);\n";
  os << "            const HVX_Vector *kb = reinterpret_cast<const HVX_Vector *>(k_slot[cur]);\n";
  os << "            const HVX_Vector *vb = reinterpret_cast<const HVX_Vector *>(v_slot[cur]);\n";
  os << "            // Keep scores/probs on L1D-cached stack (1-cycle scalar access!)\n";
  os << "            alignas(128) float scores[8][32];\n";
  os << "            alignas(128) float probs[8][32];\n";
  os << "            for (uint32_t t = 0; t < cnt; ++t) {\n";
  os << "                const HVX_Vector k0 = kb[t * d_hf_vecs];\n";
  os << "                const HVX_Vector k1 = (d_hf_vecs == 2u) ? kb[t * 2u + 1u] : Q6_V_vzero();\n";
  os << "                for (uint32_t g = 0; g < G; ++g) {\n";
  os << "                    HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(q_hf[g][0], k0);\n";
  os << "                    HVX_Vector acc = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0));\n";
  os << "                    if (d_hf_vecs == 2u) {\n";
  os << "                        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(q_hf[g][1], k1);\n";
  os << "                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));\n";
  os << "                    }\n";
  os << "                    scores[g][t] = ft_hx::v_hsum_qf32(acc) * sc2;\n";
  os << "                }\n";
  os << "            }\n";
  os << "            for (uint32_t t = cnt; t < kBlk; ++t)\n";
  os << "                for (uint32_t g = 0; g < G; ++g) scores[g][t] = -1.0e9f;\n";
  os << "            // Online softmax across G heads (batched 4-way v_exp2_neg_sf_n<4>!)\n";
  os << "            float alpha[8];\n";
  os << "            HVX_Vector sv[8];\n";
  os << "            for (uint32_t g = 0; g < G; ++g) {\n";
  os << "                HVX_Vector svec = *reinterpret_cast<const HVX_Vector *>(scores[g]);\n";
  os << "                const float mb = ft_hx::v_hmax_sf(svec);\n";
  os << "                const float mn = (mb > m_old[g]) ? mb : m_old[g];\n";
  os << "                alpha[g] = (bi == 0u) ? 0.0f : ft_hx::s_exp_f32((m_old[g] - mn) * 0.6931471805599453f);\n";
  os << "                m_old[g] = mn;\n";
  os << "                sv[g] = ft_hx::v_sub_sf(svec, ft_hx::v_splat_f32(mn));\n";
  os << "            }\n";
  os << "            uint32_t gi = 0;\n";
  os << "            for (; gi + 4u <= G; gi += 4u) {\n";
  os << "                HVX_Vector e4[4] = { sv[gi], sv[gi+1u], sv[gi+2u], sv[gi+3u] };\n";
  os << "                ft_hx::v_exp2_neg_sf_n<4>(e4);\n";
  os << "                for (uint32_t u = 0; u < 4u; ++u) sv[gi + u] = e4[u];\n";
  os << "            }\n";
  os << "            for (; gi < G; ++gi) {\n";
  os << "                HVX_Vector e1[1] = { sv[gi] };\n";
  os << "                ft_hx::v_exp2_neg_sf_n<1>(e1);\n";
  os << "                sv[gi] = e1[0];\n";
  os << "            }\n";
  os << "            for (uint32_t g = 0; g < G; ++g) {\n";
  os << "                *reinterpret_cast<HVX_Vector *>(probs[g]) = sv[g];\n";
  os << "                const float lb = ft_hx::v_hsum_qf32(ft_hx::v_qf32_from_sf(sv[g]));\n";
  os << "                l_old[g] = (bi == 0u) ? lb : (alpha[g] * l_old[g] + lb);\n";
  os << "                if (bi > 0u) {\n";
  os << "                    const HVX_Vector val = ft_hx::v_splat_f32(alpha[g]);\n";
  os << "                    for (uint32_t d = 0; d < d_hf_vecs; ++d) {\n";
  os << "                        o_e[g][d] = ft_hx::v_mul_sf(o_e[g][d], val);\n";
  os << "                        o_o[g][d] = ft_hx::v_mul_sf(o_o[g][d], val);\n";
  os << "                    }\n";
  os << "                }\n";
  os << "            }\n";
  os << "            // Accumulate P @ V sharing unpacked V[t] across ALL G query heads!\n";
  os << "            for (uint32_t t = 0; t < cnt; ++t) {\n";
  os << "                HVX_VectorPair vp0 = Q6_Wqf32_vmpy_VhfVhf(vb[t * d_hf_vecs], v_one_hf);\n";
  os << "                HVX_Vector ve0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp0));\n";
  os << "                HVX_Vector vo0 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp0));\n";
  os << "                HVX_Vector ve1 = Q6_V_vzero(), vo1 = Q6_V_vzero();\n";
  os << "                if (d_hf_vecs == 2u) {\n";
  os << "                    HVX_VectorPair vp1 = Q6_Wqf32_vmpy_VhfVhf(vb[t * 2u + 1u], v_one_hf);\n";
  os << "                    ve1 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp1));\n";
  os << "                    vo1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp1));\n";
  os << "                }\n";
  os << "                for (uint32_t g = 0; g < G; ++g) {\n";
  os << "                    const HVX_Vector wp = ft_hx::v_splat_f32(probs[g][t]);\n";
  if (spec.has_hvx_ieee_fp) {
    os << "                    o_e[g][0] = Q6_Vsf_vadd_VsfVsf(o_e[g][0], Q6_Vsf_vmpy_VsfVsf(ve0, wp));\n";
    os << "                    o_o[g][0] = Q6_Vsf_vadd_VsfVsf(o_o[g][0], Q6_Vsf_vmpy_VsfVsf(vo0, wp));\n";
    os << "                    if (d_hf_vecs == 2u) {\n";
    os << "                        o_e[g][1] = Q6_Vsf_vadd_VsfVsf(o_e[g][1], Q6_Vsf_vmpy_VsfVsf(ve1, wp));\n";
    os << "                        o_o[g][1] = Q6_Vsf_vadd_VsfVsf(o_o[g][1], Q6_Vsf_vmpy_VsfVsf(vo1, wp));\n";
    os << "                    }\n";
  } else {
    os << "                    o_e[g][0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ve0, wp), o_e[g][0]));\n";
    os << "                    o_o[g][0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vo0, wp), o_o[g][0]));\n";
    os << "                    if (d_hf_vecs == 2u) {\n";
    os << "                        o_e[g][1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ve1, wp), o_e[g][1]));\n";
    os << "                        o_o[g][1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vo1, wp), o_o[g][1]));\n";
    os << "                    }\n";
  }
  os << "                }\n";
  os << "            }\n";
  os << "        }\n";
  os << "        // Normalize + 1-insn Q6_W_vshuff_VVR(-4) de-interleave -> v_store_nt\n";
  os << "        for (uint32_t g = 0; g < G; ++g) {\n";
  os << "            const HVX_Vector invl = ft_hx::v_splat_f32(1.0f / l_old[g]);\n";
  os << "            float *og = c->O + (kh * G + g) * D;\n";
  os << "            for (uint32_t d = 0; d < d_hf_vecs; ++d) {\n";
  os << "                HVX_Vector oe = ft_hx::v_mul_sf(o_e[g][d], invl);\n";
  os << "                HVX_Vector oo = ft_hx::v_mul_sf(o_o[g][d], invl);\n";
  os << "                HVX_VectorPair w = Q6_W_vshuff_VVR(oo, oe, -4);\n";
  os << "                ft_hx::v_store_nt(og + d * 64u,       Q6_V_lo_W(w));\n";
  os << "                ft_hx::v_store_nt(og + d * 64u + 32u, Q6_V_hi_W(w));\n";
  os << "            }\n";
  os << "        }\n";
  os << "    }\n}\n\n";

  os << "extern \"C\" int flagtree_kernel_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                        const FlagTreeLaunchArgs *args) {\n";
  os << "    if (!rt || !args || args->num_bufs < 5u) return -1;\n";
  os << "    auto *desc = reinterpret_cast<GqaDecodeDesc *>(args->bufs[args->num_bufs - 1u]);\n";
  os << "    const uint32_t H_q = static_cast<uint32_t>(desc->H_q);\n";
  os << "    const uint32_t H_kv = static_cast<uint32_t>(desc->H_kv);\n";
  os << "    const uint32_t L = static_cast<uint32_t>(desc->kv_len);\n";
  os << "    const uint32_t max_seq = static_cast<uint32_t>(desc->max_seq);\n";
  os << "    const uint32_t D = static_cast<uint32_t>(desc->D);\n";
  os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  os << "    if (H_kv == 0u || (H_q % H_kv) != 0u || (H_q / H_kv) > 8u || (D != 64u && D != 128u) || L == 0u) {\n";
  os << "        desc->status = -2; return -2;\n";
  os << "    }\n";
  os << "    const uint32_t kblk_max = ((H_q / H_kv) == 4u && D == 128u) ? 64u : 32u;\n";
  os << "    const uint32_t req_vtcm = rt->num_hvx_threads * 4u * kblk_max * D * 2u;\n";
  os << "    void *lease = nullptr; uint32_t got_vtcm = 0;\n";
  os << "    uint8_t *vtcm = rt->vtcm_acquire(rt->impl, req_vtcm, 0, &got_vtcm, &lease);\n";
  os << "    if (!vtcm) { desc->status = -4; return -4; }\n";
  os << "    GqaDecodeCtx ctx{};\n";
  os << "    ctx.rt = rt; ctx.vtcm = vtcm;\n";
  os << "    ctx.Q = reinterpret_cast<const float *>(args->bufs[0]);\n";
  os << "    ctx.K_c = reinterpret_cast<const _Float16 *>(args->bufs[1]);\n";
  os << "    ctx.V_c = reinterpret_cast<const _Float16 *>(args->bufs[2]);\n";
  os << "    ctx.O = reinterpret_cast<float *>(args->bufs[3]);\n";
  os << "    ctx.H_q = H_q; ctx.H_kv = H_kv; ctx.G = H_q / H_kv;\n";
  os << "    ctx.kv_len = L; ctx.max_seq = max_seq; ctx.D = D;\n";
  os << "    const float sc = (desc->scale > 0.0f) ? desc->scale : ft_hx::s_rsqrt_f32(static_cast<float>(D));\n";
  os << "    ctx.scale_log2e = sc * 1.4426950408889634f;\n";
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        rt->parallel_for(rt->impl, gqa_decode_worker, &ctx);\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    rt->vtcm_release(rt->impl, lease);\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    desc->status = 0;\n";
  os << "    return 0;\n}\n";
}

// ============================================================================
// 6E. Emit Topology G: CommonIR Fused QK-Norm + NeoX RoPE + KV-Cache Append
//     - Single fused 4T HVX kernel for Qwen3-4B (supports BOTH Prefill S>=1 & Decode S=1!)
//     - Per-head RMSNorm on Q & K + NeoX half-split RoPE + ZERO-vcvt FP32->FP16 KV append!
// ============================================================================
void emitQkNormRopeKvKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                                   const hx::HexagonTargetSpec &spec) {
  (void)st;
  (void)spec;
  os << "// === Phase 4-#2: CommonIR Fused QK-Norm + NeoX RoPE + KV-Cache Append ===\n";
  os << "// Replaces 4 separate kernels with 1 pure-ISA 4T HVX pass (ZERO vcvt, ZERO QuRT/HAP!)\n\n";

  os << "struct QkRopeDesc {\n";
  os << "    int32_t S, H_q, H_kv, D, pos, max_seq, write_q_f16, iters, elapsed_us, status;\n";
  os << "    float eps;\n";
  os << "};\n\n";

  os << "struct QkRopeCtx {\n";
  os << "    const float *Q_in;       // [S, H_q, D]\n";
  os << "    const float *K_in;       // [S, H_kv, D]\n";
  os << "    const float *V_in;       // [S, H_kv, D]\n";
  os << "    const float *q_w;        // [D]\n";
  os << "    const float *k_w;        // [D]\n";
  os << "    const float *cos_tab;    // [max_seq, D/2]\n";
  os << "    const float *sin_tab;    // [max_seq, D/2]\n";
  os << "    float *Q_out_f32;        // [H_q, S, D]\n";
  os << "    _Float16 *Q_out_f16;     // [H_q, S, D] (when write_q_f16 != 0)\n";
  os << "    _Float16 *K_cache;       // [H_kv, max_seq, D]\n";
  os << "    _Float16 *V_cache;       // [H_kv, max_seq, D]\n";
  os << "    uint32_t S, H_q, H_kv, D, pos, max_seq, write_q_f16;\n";
  os << "    float eps;\n";
  os << "};\n\n";

  os << "static inline void rmsnorm_rope_head_w(\n";
  os << "    const float *__restrict src, const HVX_Vector (&wv)[4],\n";
  os << "    const float *__restrict ctab, const float *__restrict stab,\n";
  os << "    uint32_t D, float eps, HVX_Vector (&out_v)[4]) {\n";
  os << "    const uint32_t dvecs = D >> 5;   // 2 for D=64, 4 for D=128\n";
  os << "    const uint32_t hvecs = dvecs >> 1; // 1 for D=64, 2 for D=128\n";
  os << "    HVX_Vector x[4];\n";
  os << "    HVX_Vector sq_acc = Q6_V_vzero();\n";
  os << "    for (uint32_t i = 0; i < dvecs; ++i) {\n";
  os << "        x[i] = *reinterpret_cast<const HVX_UVector *>(src + i * 32u);\n";
  os << "        HVX_Vector sq = ft_hx::v_mul_sf(x[i], x[i]);\n";
  os << "        sq_acc = ft_hx::v_add_sf(sq_acc, sq);\n";
  os << "    }\n";
  os << "    const float ms = ft_hx::v_hsum_qf32(ft_hx::v_qf32_from_sf(sq_acc)) / static_cast<float>(D);\n";
  os << "    const HVX_Vector inv = ft_hx::v_splat_f32(ft_hx::s_rsqrt_f32(ms + eps));\n";
  os << "    for (uint32_t i = 0; i < dvecs; ++i) {\n";
  os << "        x[i] = ft_hx::v_mul_sf(ft_hx::v_mul_sf(x[i], inv), wv[i]);\n";
  os << "    }\n";
  os << "    // NeoX half-split RoPE: y0 = x0*cos - x1*sin, y1 = x1*cos + x0*sin\n";
  os << "    for (uint32_t i = 0; i < hvecs; ++i) {\n";
  os << "        HVX_Vector vc = *reinterpret_cast<const HVX_UVector *>(ctab + i * 32u);\n";
  os << "        HVX_Vector vs = *reinterpret_cast<const HVX_UVector *>(stab + i * 32u);\n";
  os << "        HVX_Vector x0 = x[i], x1 = x[i + hvecs];\n";
  os << "        out_v[i]         = ft_hx::v_sub_sf(ft_hx::v_mul_sf(x0, vc), ft_hx::v_mul_sf(x1, vs));\n";
  os << "        out_v[i + hvecs] = ft_hx::v_add_sf(ft_hx::v_mul_sf(x1, vc), ft_hx::v_mul_sf(x0, vs));\n";
  os << "    }\n}\n\n";

  os << "static void qknorm_rope_worker(void *vctx, uint32_t tid, uint32_t nthreads) {\n";
  os << "    const auto *c = static_cast<const QkRopeCtx *>(vctx);\n";
  os << "    const uint32_t S = c->S, H_q = c->H_q, H_kv = c->H_kv, D = c->D;\n";
  os << "    const uint32_t half = D >> 1, dvecs = D >> 5, hvecs = dvecs >> 1;\n";
  os << "    HVX_Vector qw[4], kw[4];\n";
  os << "    for (uint32_t i = 0; i < dvecs; ++i) {\n";
  os << "        qw[i] = *reinterpret_cast<const HVX_UVector *>(c->q_w + i * 32u);\n";
  os << "        kw[i] = *reinterpret_cast<const HVX_UVector *>(c->k_w + i * 32u);\n";
  os << "    }\n";
  os << "    if (S >= 8u) {\n";
  os << "        // Prefill head-outer loop: 100% CONTIGUOUS linear writes to Q_out_f32/f16, K_cache, V_cache!\n";
  os << "        const uint32_t q_row_stride = H_q * D;\n";
  os << "        for (uint32_t h = tid; h < H_q; h += nthreads) {\n";
  os << "            ft_hx::l2fetch_2d(c->Q_in + h * D, D * 4u, (S < 32u) ? S : 32u, q_row_stride * 4u);\n";
  os << "            float *qo32_h = c->Q_out_f32 + h * S * D;\n";
  os << "            _Float16 *qo16_h = c->Q_out_f16 + h * S * D;\n";
  os << "            for (uint32_t s = 0; s < S; ++s) {\n";
  os << "                if ((s & 31u) == 0u && s + 32u < S) {\n";
  os << "                    const uint32_t rem = (S - (s + 32u) < 32u) ? (S - (s + 32u)) : 32u;\n";
  os << "                    ft_hx::l2fetch_2d(c->Q_in + (s + 32u) * q_row_stride + h * D, D * 4u, rem, q_row_stride * 4u);\n";
  os << "                }\n";
  os << "                const float *ct = c->cos_tab + (c->pos + s) * half;\n";
  os << "                const float *st = c->sin_tab + (c->pos + s) * half;\n";
  os << "                HVX_Vector ov[4];\n";
  os << "                rmsnorm_rope_head_w(c->Q_in + s * q_row_stride + h * D, qw, ct, st, D, c->eps, ov);\n";
  os << "                for (uint32_t i = 0; i < dvecs; ++i)\n";
  os << "                    ft_hx::v_store_nt(qo32_h + s * D + i * 32u, ov[i]);\n";
  os << "                if (c->write_q_f16) {\n";
  os << "                    for (uint32_t i = 0; i < hvecs; ++i)\n";
  os << "                        ft_hx::v_store_nt(qo16_h + s * D + i * 64u,\n";
  os << "                                          ft_hx::v_signed_f32x2_to_f16(ov[2u * i], ov[2u * i + 1u]));\n";
  os << "                }\n";
  os << "            }\n";
  os << "        }\n";
  os << "        const uint32_t kv_row_stride = H_kv * D;\n";
  os << "        for (uint32_t kh = tid; kh < H_kv; kh += nthreads) {\n";
  os << "            ft_hx::l2fetch_2d(c->K_in + kh * D, D * 4u, (S < 32u) ? S : 32u, kv_row_stride * 4u);\n";
  os << "            ft_hx::l2fetch_2d(c->V_in + kh * D, D * 4u, (S < 32u) ? S : 32u, kv_row_stride * 4u);\n";
  os << "            _Float16 *kdst_h = c->K_cache + (kh * c->max_seq + c->pos) * D;\n";
  os << "            _Float16 *vdst_h = c->V_cache + (kh * c->max_seq + c->pos) * D;\n";
  os << "            for (uint32_t s = 0; s < S; ++s) {\n";
  os << "                if ((s & 31u) == 0u && s + 32u < S) {\n";
  os << "                    const uint32_t rem = (S - (s + 32u) < 32u) ? (S - (s + 32u)) : 32u;\n";
  os << "                    ft_hx::l2fetch_2d(c->K_in + (s + 32u) * kv_row_stride + kh * D, D * 4u, rem, kv_row_stride * 4u);\n";
  os << "                    ft_hx::l2fetch_2d(c->V_in + (s + 32u) * kv_row_stride + kh * D, D * 4u, rem, kv_row_stride * 4u);\n";
  os << "                }\n";
  os << "                const float *ct = c->cos_tab + (c->pos + s) * half;\n";
  os << "                const float *st = c->sin_tab + (c->pos + s) * half;\n";
  os << "                HVX_Vector kv[4];\n";
  os << "                rmsnorm_rope_head_w(c->K_in + s * kv_row_stride + kh * D, kw, ct, st, D, c->eps, kv);\n";
  os << "                const float *vsrc = c->V_in + s * kv_row_stride + kh * D;\n";
  os << "                for (uint32_t i = 0; i < hvecs; ++i) {\n";
  os << "                    ft_hx::v_store_nt(kdst_h + s * D + i * 64u,\n";
  os << "                                      ft_hx::v_signed_f32x2_to_f16(kv[2u * i], kv[2u * i + 1u]));\n";
  os << "                    HVX_Vector v0 = *reinterpret_cast<const HVX_UVector *>(vsrc + (2u * i) * 32u);\n";
  os << "                    HVX_Vector v1 = *reinterpret_cast<const HVX_UVector *>(vsrc + (2u * i + 1u) * 32u);\n";
  os << "                    ft_hx::v_store_nt(vdst_h + s * D + i * 64u,\n";
  os << "                                      ft_hx::v_signed_f32x2_to_f16(v0, v1));\n";
  os << "                }\n";
  os << "            }\n";
  os << "        }\n";
  os << "        return;\n";
  os << "    }\n";
  os << "    const uint32_t total_q = S * H_q;\n";
  os << "    for (uint32_t idx = tid; idx < total_q; idx += nthreads) {\n";
  os << "        const uint32_t s = idx / H_q, h = idx % H_q;\n";
  os << "        const float *ct = c->cos_tab + (c->pos + s) * half;\n";
  os << "        const float *st = c->sin_tab + (c->pos + s) * half;\n";
  os << "        HVX_Vector ov[4];\n";
  os << "        rmsnorm_rope_head_w(c->Q_in + idx * D, qw, ct, st, D, c->eps, ov);\n";
  os << "        float *qo32 = c->Q_out_f32 + (h * S + s) * D;\n";
  os << "        for (uint32_t i = 0; i < dvecs; ++i)\n";
  os << "            ft_hx::v_store_nt(qo32 + i * 32u, ov[i]);\n";
  os << "        if (c->write_q_f16) {\n";
  os << "            _Float16 *qo16 = c->Q_out_f16 + (h * S + s) * D;\n";
  os << "            for (uint32_t i = 0; i < hvecs; ++i)\n";
  os << "                ft_hx::v_store_nt(qo16 + i * 64u,\n";
  os << "                                  ft_hx::v_signed_f32x2_to_f16(ov[2u * i], ov[2u * i + 1u]));\n";
  os << "        }\n";
  os << "    }\n";
  os << "    const uint32_t total_kv = S * H_kv;\n";
  os << "    for (uint32_t idx = tid; idx < total_kv; idx += nthreads) {\n";
  os << "        const uint32_t s = idx / H_kv, kh = idx % H_kv;\n";
  os << "        const float *ct = c->cos_tab + (c->pos + s) * half;\n";
  os << "        const float *st = c->sin_tab + (c->pos + s) * half;\n";
  os << "        HVX_Vector kv[4];\n";
  os << "        rmsnorm_rope_head_w(c->K_in + idx * D, kw, ct, st, D, c->eps, kv);\n";
  os << "        _Float16 *kdst = c->K_cache + (kh * c->max_seq + c->pos + s) * D;\n";
  os << "        _Float16 *vdst = c->V_cache + (kh * c->max_seq + c->pos + s) * D;\n";
  os << "        const float *vsrc = c->V_in + idx * D;\n";
  os << "        for (uint32_t i = 0; i < hvecs; ++i) {\n";
  os << "            ft_hx::v_store_nt(kdst + i * 64u,\n";
  os << "                              ft_hx::v_signed_f32x2_to_f16(kv[2u * i], kv[2u * i + 1u]));\n";
  os << "            HVX_Vector v0 = *reinterpret_cast<const HVX_UVector *>(vsrc + (2u * i) * 32u);\n";
  os << "            HVX_Vector v1 = *reinterpret_cast<const HVX_UVector *>(vsrc + (2u * i + 1u) * 32u);\n";
  os << "            ft_hx::v_store_nt(vdst + i * 64u,\n";
  os << "                              ft_hx::v_signed_f32x2_to_f16(v0, v1));\n";
  os << "        }\n";
  os << "    }\n}\n\n";

  os << "extern \"C\" int flagtree_kernel_launch(const FlagTreeHexagonRt *rt,\n";
  os << "                                        const FlagTreeLaunchArgs *args) {\n";
  os << "    if (!rt || !args || args->num_bufs < 12u) return -1;\n";
  os << "    auto *desc = reinterpret_cast<QkRopeDesc *>(args->bufs[args->num_bufs - 1u]);\n";
  os << "    const uint32_t D = static_cast<uint32_t>(desc->D);\n";
  os << "    if (D != 64u && D != 128u) { desc->status = -2; return -2; }\n";
  os << "    const int32_t iters = (desc->iters > 0) ? desc->iters : 1;\n";
  os << "    QkRopeCtx ctx{};\n";
  os << "    ctx.Q_in      = reinterpret_cast<const float *>(args->bufs[0]);\n";
  os << "    ctx.K_in      = reinterpret_cast<const float *>(args->bufs[1]);\n";
  os << "    ctx.V_in      = reinterpret_cast<const float *>(args->bufs[2]);\n";
  os << "    ctx.q_w       = reinterpret_cast<const float *>(args->bufs[3]);\n";
  os << "    ctx.k_w       = reinterpret_cast<const float *>(args->bufs[4]);\n";
  os << "    ctx.cos_tab   = reinterpret_cast<const float *>(args->bufs[5]);\n";
  os << "    ctx.sin_tab   = reinterpret_cast<const float *>(args->bufs[6]);\n";
  os << "    ctx.Q_out_f32 = reinterpret_cast<float *>(args->bufs[7]);\n";
  os << "    ctx.Q_out_f16 = reinterpret_cast< _Float16 *>(args->bufs[8]);\n";
  os << "    ctx.K_cache   = reinterpret_cast< _Float16 *>(args->bufs[9]);\n";
  os << "    ctx.V_cache   = reinterpret_cast< _Float16 *>(args->bufs[10]);\n";
  os << "    ctx.S = static_cast<uint32_t>(desc->S);\n";
  os << "    ctx.H_q = static_cast<uint32_t>(desc->H_q);\n";
  os << "    ctx.H_kv = static_cast<uint32_t>(desc->H_kv);\n";
  os << "    ctx.D = D;\n";
  os << "    ctx.pos = static_cast<uint32_t>(desc->pos);\n";
  os << "    ctx.max_seq = static_cast<uint32_t>(desc->max_seq);\n";
  os << "    ctx.write_q_f16 = static_cast<uint32_t>(desc->write_q_f16);\n";
  os << "    ctx.eps = (desc->eps > 0.0f) ? desc->eps : 1.0e-6f;\n";
  os << "    uint64_t t0 = rt->time_us();\n";
  os << "    for (int32_t it = 0; it < iters; ++it) {\n";
  os << "        rt->parallel_for(rt->impl, qknorm_rope_worker, &ctx);\n";
  os << "    }\n";
  os << "    uint64_t t1 = rt->time_us();\n";
  os << "    desc->elapsed_us = static_cast<int32_t>(t1 - t0);\n";
  os << "    desc->status = 0;\n";
  os << "    return 0;\n}\n";
}


} // namespace mlir::triton::hexagon::emitter
