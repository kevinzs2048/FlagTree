//===- HexagonEmitterCommon.h - Shared IR Analysis & HVX SSA Emitter ------===//
//
// Shared data structures, PR #1421 struct preservation, HVX SF/QF32 SSA
// emitter, and CommonIR stage analyzer used by all Hexagon topology emitters.
//
//===----------------------------------------------------------------------===//
#pragma once

#include "hexagon/TargetSpec.h"

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace mlir::triton::hexagon::emitter {

namespace tile = mlir::triton::tile;
namespace hx = mlir::triton::hexagon;

inline std::string fmtFloat(float v) {
  std::ostringstream oss;
  oss << std::setprecision(9) << v;
  std::string s = oss.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos)
    s += ".0";
  s += "f";
  return s;
}

inline std::string cScalarType(Type ty) {
  if (ty.isF32()) return "float";
  if (ty.isF16()) return "_Float16";
  if (ty.isF64()) return "double";
  if (auto it = dyn_cast<IntegerType>(ty)) {
    switch (it.getWidth()) {
    case 8: return "int8_t";
    case 16: return "int16_t";
    case 32: return "int32_t";
    case 64: return "int64_t";
    default: return "int32_t";
    }
  }
  return "float";
}

// ============================================================================
// 1. PR #1421 Native C++ Struct Emitter
// ============================================================================
struct StructRegistry {
  DenseMap<Type, std::string> names;
  SmallVector<tile::StructType> ordered;
  // (StructType, fieldName) -> pointee Type if field is !tt.ptr<T>
  DenseMap<std::pair<Type, StringRef>, Type> ptrFields;

  std::string registerType(Type ty) {
    if (auto ptr = dyn_cast<triton::PointerType>(ty))
      return registerType(ptr.getPointeeType());
    if (auto arr = dyn_cast<tile::ArrayType>(ty)) {
      registerType(arr.getElementType());
      return "";
    }
    auto st = dyn_cast<tile::StructType>(ty);
    if (!st)
      return "";
    auto it = names.find(st);
    if (it != names.end())
      return it->second;

    // Register nested field types first (topological order!)
    for (unsigned i = 0; i < st.getFieldCount(); ++i) {
      Type ft = st.getFieldTypes()[i];
      if (auto fp = dyn_cast<triton::PointerType>(ft)) {
        ptrFields[{st, st.getFieldNames()[i].getValue()}] = fp.getPointeeType();
      } else {
        registerType(ft);
      }
    }
    std::string nm = "FtStruct_" + std::to_string(ordered.size());
    names[st] = nm;
    ordered.push_back(st);
    return nm;
  }

  void collectFromModule(ModuleOp mod) {
    mod.walk([&](FunctionOpInterface fn) {
      for (Type t : fn.getArgumentTypes())
        registerType(t);
    });
    mod.walk([&](Operation *op) {
      for (Type t : op->getOperandTypes())
        registerType(t);
      for (Type t : op->getResultTypes())
        registerType(t);
    });
  }

  void emitDefinitions(llvm::raw_ostream &os) const {
    if (ordered.empty())
      return;
    os << "// === PR #1421 Native C++ Struct Definitions (ABI-checked) ===\n";
    for (tile::StructType st : ordered) {
      std::string nm = names.lookup(st);
      os << "struct alignas(" << st.getAlign() << ") " << nm << " {\n";
      int64_t curOff = 0;
      unsigned padIdx = 0;
      for (unsigned i = 0; i < st.getFieldCount(); ++i) {
        StringRef fname = st.getFieldNames()[i].getValue();
        Type fty = st.getFieldTypes()[i];
        int64_t foff = st.getFieldOffsets()[i];
        if (foff > curOff) {
          os << "    uint8_t _pad_" << padIdx++ << "[" << (foff - curOff) << "];\n";
          curOff = foff;
        }
        auto szAlign = tile::getTypeSizeAlign(fty);
        int64_t fsz = szAlign ? szAlign->first : 8;
        if (isa<triton::PointerType>(fty)) {
          // Exact 8-byte ABI match with ARM64 sizeof(void*) == 8
          os << "    uint64_t " << fname << "; // relocated ARM64->DSP ptr handle\n";
        } else if (auto arr = dyn_cast<tile::ArrayType>(fty)) {
          os << "    " << cScalarType(arr.getElementType()) << " " << fname
             << "[" << arr.getCount() << "];\n";
        } else if (auto nested = dyn_cast<tile::StructType>(fty)) {
          os << "    " << names.lookup(nested) << " " << fname << ";\n";
        } else {
          os << "    " << cScalarType(fty) << " " << fname << ";\n";
        }
        curOff += fsz;
      }
      if (st.getSize() > curOff) {
        os << "    uint8_t _tail_pad[" << (st.getSize() - curOff) << "];\n";
      }
      os << "};\n";
      os << "static_assert(sizeof(" << nm << ") == " << st.getSize()
         << ", \"PR#1421 struct size mismatch\");\n";
      for (unsigned i = 0; i < st.getFieldCount(); ++i) {
        StringRef fname = st.getFieldNames()[i].getValue();
        int64_t foff = st.getFieldOffsets()[i];
        os << "static_assert(offsetof(" << nm << ", " << fname << ") == " << foff
           << ", \"PR#1421 field offset mismatch\");\n";
      }
      os << "\n";
    }
  }
};

// ============================================================================
// 2. Pure-Generative HVX SSA Vector + Cold Scalar Emitter
// ============================================================================
enum class RegFmt { SF, QF32_CLEAN, QF32_DIRTY, PRED };

struct VecVal {
  std::string var;     // base name: var[0..U-1] (or scalar var if isSplat)
  RegFmt fmt = RegFmt::SF;
  bool isSplat = false;
  std::string sfCache; // cached normalized SF var if fmt != SF
};

struct HvxSsaEmitter {
  const hx::HexagonTargetSpec &spec;
  int U = 4;
  bool scalarMode = false;
  unsigned tmpId = 0;
  std::string scalarPfx = "_s";

  std::string preloop;
  std::string body;

  DenseMap<Value, VecVal> vecMap;
  DenseMap<Value, std::string> lazyVecLoad; // Value -> "v_inK" (emitted lazily at first use!)
  DenseMap<Value, std::string> scalarExprMap;

  HvxSsaEmitter(const hx::HexagonTargetSpec &s, int unroll, bool scalar)
      : spec(s), U(unroll), scalarMode(scalar) {}

  std::string fresh(StringRef pfx) {
    if (scalarMode && pfx == "_s")
      return scalarPfx + "_" + std::to_string(tmpId++);
    return (pfx + "_" + std::to_string(tmpId++)).str();
  }

  void bindVectorInput(Value v, StringRef varName, RegFmt fmt = RegFmt::SF) {
    vecMap[v] = VecVal{varName.str(), fmt, false, fmt == RegFmt::SF ? varName.str() : ""};
  }

  void bindLazyVectorLoad(Value v, StringRef ptrVarName) {
    lazyVecLoad[v] = ptrVarName.str();
  }

  void bindScalarInput(Value v, StringRef expr) {
    scalarExprMap[v] = expr.str();
  }

  // Materialize a scalar Value into a hoisted HVX splat vector (or emit lazy input load on first use!)
  VecVal getOrSplat(Value v) {
    auto it = vecMap.find(v);
    if (it != vecMap.end())
      return it->second;

    if (auto lit = lazyVecLoad.find(v); lit != lazyVecLoad.end()) {
      std::string nm = fresh("_ld");
      body += "        HVX_Vector " + nm + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u)
        body += "        " + nm + "[" + std::to_string(u) + "] = " + lit->second +
                "[vi + " + std::to_string(u) + "];\n";
      VecVal vv{nm, RegFmt::SF, false, nm};
      vecMap[v] = vv;
      return vv;
    }

    // Check constant
    if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
      if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) {
        std::string sp = fresh("_csp");
        preloop += "    const HVX_Vector " + sp + " = ft_hx::v_splat_f32(" +
                   fmtFloat(static_cast<float>(fa.getValueAsDouble())) + ");\n";
        VecVal vv{sp, RegFmt::SF, true, sp};
        vecMap[v] = vv;
        return vv;
      }
      if (auto da = dyn_cast<DenseElementsAttr>(cst.getValue())) {
        if (da.isSplat() && isa<FloatType>(da.getElementType())) {
          float fv = da.getSplatValue<APFloat>().convertToFloat();
          std::string sp = fresh("_csp");
          preloop += "    const HVX_Vector " + sp + " = ft_hx::v_splat_f32(" +
                     fmtFloat(fv) + ");\n";
          VecVal vv{sp, RegFmt::SF, true, sp};
          vecMap[v] = vv;
          return vv;
        }
      }
    }

    // Check scalar expr map (runtime scalar args / reductions / struct fields)
    auto sit = scalarExprMap.find(v);
    if (sit != scalarExprMap.end()) {
      std::string sp = fresh("_ssp");
      preloop += "    const HVX_Vector " + sp + " = ft_hx::v_splat_f32(" + sit->second + ");\n";
      VecVal vv{sp, RegFmt::SF, true, sp};
      vecMap[v] = vv;
      return vv;
    }

    // Fallback zero
    std::string sp = fresh("_zsp");
    preloop += "    const HVX_Vector " + sp + " = Q6_V_vzero();\n";
    VecVal vv{sp, RegFmt::SF, true, sp};
    vecMap[v] = vv;
    return vv;
  }

  std::string lane(const VecVal &vv, int u) const {
    return vv.isSplat ? vv.var : (vv.var + "[" + std::to_string(u) + "]");
  }

  std::string sfLane(const VecVal &vv, int u) const {
    if (vv.isSplat) return vv.var;
    return vv.sfCache + "[" + std::to_string(u) + "]";
  }

  VecVal ensureSF(Value v) {
    VecVal vv = getOrSplat(v);
    if (vv.fmt == RegFmt::SF || spec.has_hvx_ieee_fp)
      return vv;
    if (!vv.sfCache.empty()) {
      VecVal out = vv;
      out.var = vv.sfCache;
      out.fmt = RegFmt::SF;
      return out;
    }
    std::string sfv = fresh("_sf");
    body += "        HVX_Vector " + sfv + "[" + std::to_string(U) + "];\n";
    for (int u = 0; u < U; ++u) {
      body += "        " + sfv + "[" + std::to_string(u) +
              "] = Q6_Vsf_equals_Vqf32(" + lane(vv, u) + ");\n";
    }
    vecMap[v].sfCache = sfv;
    return VecVal{sfv, RegFmt::SF, false, sfv};
  }

  // Scalar expression evaluator (for cold scalar tail & scalar pre-compute)
  std::string getScalarExpr(Value v) {
    auto it = scalarExprMap.find(v);
    if (it != scalarExprMap.end())
      return it->second;
    if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
      if (auto fa = dyn_cast<FloatAttr>(cst.getValue()))
        return fmtFloat(static_cast<float>(fa.getValueAsDouble()));
      if (auto ia = dyn_cast<IntegerAttr>(cst.getValue()))
        return std::to_string(ia.getInt());
      if (auto da = dyn_cast<DenseElementsAttr>(cst.getValue())) {
        if (da.isSplat() && isa<FloatType>(da.getElementType()))
          return fmtFloat(da.getSplatValue<APFloat>().convertToFloat());
      }
    }
    return "0.0f";
  }

  // Emit a single SSA operation in either HVX vector mode or cold scalar mode!
  bool emitOp(Operation *op) {
    if (scalarMode)
      return emitScalarOp(op);
    return emitVectorOp(op);
  }

  bool emitScalarOp(Operation *op) {
    if (isa<arith::ConstantOp>(op))
      return true;
    if (auto sp = dyn_cast<triton::SplatOp>(op)) {
      scalarExprMap[sp.getResult()] = getScalarExpr(sp.getSrc());
      return true;
    }
    if (auto bc = dyn_cast<triton::BroadcastOp>(op)) {
      scalarExprMap[bc.getResult()] = getScalarExpr(bc.getSrc());
      return true;
    }
    if (auto ex = dyn_cast<triton::ExpandDimsOp>(op)) {
      scalarExprMap[ex.getResult()] = getScalarExpr(ex.getSrc());
      return true;
    }
    if (auto tbc = dyn_cast<tile::BroadcastOp>(op)) {
      scalarExprMap[tbc.getResult()] = getScalarExpr(tbc.getSrc());
      return true;
    }
    if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = static_cast<float>(" + getScalarExpr(ext.getIn()) + ");\n";
      scalarExprMap[ext.getResult()] = r;
      return true;
    }
    if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = static_cast<float>(static_cast<_Float16>(" +
              getScalarExpr(tr.getIn()) + "));\n";
      scalarExprMap[tr.getResult()] = r;
      return true;
    }
    if (auto add = dyn_cast<arith::AddFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = " + getScalarExpr(add.getLhs()) + " + " +
              getScalarExpr(add.getRhs()) + ";\n";
      scalarExprMap[add.getResult()] = r;
      return true;
    }
    if (auto sub = dyn_cast<arith::SubFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = " + getScalarExpr(sub.getLhs()) + " - " +
              getScalarExpr(sub.getRhs()) + ";\n";
      scalarExprMap[sub.getResult()] = r;
      return true;
    }
    if (auto mul = dyn_cast<arith::MulFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = " + getScalarExpr(mul.getLhs()) + " * " +
              getScalarExpr(mul.getRhs()) + ";\n";
      scalarExprMap[mul.getResult()] = r;
      return true;
    }
    if (auto div = dyn_cast<arith::DivFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = " + getScalarExpr(div.getLhs()) + " / " +
              getScalarExpr(div.getRhs()) + ";\n";
      scalarExprMap[div.getResult()] = r;
      return true;
    }
    if (auto neg = dyn_cast<arith::NegFOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = -(" + getScalarExpr(neg.getOperand()) + ");\n";
      scalarExprMap[neg.getResult()] = r;
      return true;
    }
    if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op)) {
      std::string a = getScalarExpr(op->getOperand(0));
      std::string b = getScalarExpr(op->getOperand(1));
      std::string r = fresh("_s");
      body += "        float " + r + " = (" + a + " > " + b + ") ? " + a + " : " + b + ";\n";
      scalarExprMap[op->getResult(0)] = r;
      return true;
    }
    if (isa<arith::MinimumFOp, arith::MinNumFOp>(op)) {
      std::string a = getScalarExpr(op->getOperand(0));
      std::string b = getScalarExpr(op->getOperand(1));
      std::string r = fresh("_s");
      body += "        float " + r + " = (" + a + " < " + b + ") ? " + a + " : " + b + ";\n";
      scalarExprMap[op->getResult(0)] = r;
      return true;
    }
    if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
      std::string a = getScalarExpr(cmp.getLhs());
      std::string b = getScalarExpr(cmp.getRhs());
      std::string opStr = "==";
      switch (cmp.getPredicate()) {
      case arith::CmpFPredicate::OGT: case arith::CmpFPredicate::UGT: opStr = ">"; break;
      case arith::CmpFPredicate::OGE: case arith::CmpFPredicate::UGE: opStr = ">="; break;
      case arith::CmpFPredicate::OLT: case arith::CmpFPredicate::ULT: opStr = "<"; break;
      case arith::CmpFPredicate::OLE: case arith::CmpFPredicate::ULE: opStr = "<="; break;
      case arith::CmpFPredicate::ONE: case arith::CmpFPredicate::UNE: opStr = "!="; break;
      default: opStr = "=="; break;
      }
      std::string r = fresh("_c");
      body += "        bool " + r + " = (" + a + " " + opStr + " " + b + ");\n";
      scalarExprMap[cmp.getResult()] = r;
      return true;
    }
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = (" + getScalarExpr(sel.getCondition()) + ") ? " +
              getScalarExpr(sel.getTrueValue()) + " : " + getScalarExpr(sel.getFalseValue()) + ";\n";
      scalarExprMap[sel.getResult()] = r;
      return true;
    }
    if (auto exp = dyn_cast<math::ExpOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = ft_hx::s_exp_f32(" + getScalarExpr(exp.getOperand()) + ");\n";
      scalarExprMap[exp.getResult()] = r;
      return true;
    }
    if (auto rsq = dyn_cast<math::RsqrtOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = ft_hx::s_rsqrt_f32(" + getScalarExpr(rsq.getOperand()) + ");\n";
      scalarExprMap[rsq.getResult()] = r;
      return true;
    }
    if (auto sq = dyn_cast<math::SqrtOp>(op)) {
      std::string x = getScalarExpr(sq.getOperand());
      std::string r = fresh("_s");
      body += "        float " + r + " = (" + x + " > 0.0f) ? (" + x + " * ft_hx::s_rsqrt_f32(" + x + ")) : 0.0f;\n";
      scalarExprMap[sq.getResult()] = r;
      return true;
    }
    if (auto th = dyn_cast<math::TanhOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = ft_hx::s_tanh_f32(" + getScalarExpr(th.getOperand()) + ");\n";
      scalarExprMap[th.getResult()] = r;
      return true;
    }
    if (auto ab = dyn_cast<math::AbsFOp>(op)) {
      std::string x = getScalarExpr(ab.getOperand());
      std::string r = fresh("_s");
      body += "        float " + r + " = (" + x + " < 0.0f) ? -(" + x + ") : (" + x + ");\n";
      scalarExprMap[ab.getResult()] = r;
      return true;
    }
    if (auto fma = dyn_cast<math::FmaOp>(op)) {
      std::string r = fresh("_s");
      body += "        float " + r + " = " + getScalarExpr(fma.getA()) + " * " +
              getScalarExpr(fma.getB()) + " + " + getScalarExpr(fma.getC()) + ";\n";
      scalarExprMap[fma.getResult()] = r;
      return true;
    }
    if (auto erf = dyn_cast<math::ErfOp>(op)) {
      std::string x = getScalarExpr(erf.getOperand());
      std::string r = fresh("_s");
      // High-precision tanh-based erf approximation for GELU
      body += "        float " + r + " = ft_hx::s_tanh_f32(1.12837917f * (" + x + " + 0.08943f * " + x + " * " + x + " * " + x + "));\n";
      scalarExprMap[erf.getResult()] = r;
      return true;
    }
    if (auto ew = dyn_cast<tile::ElemwiseOp>(op)) {
      StringRef fn = ew.getFunc();
      std::string x = getScalarExpr(ew.getInputs()[0]);
      std::string r = fresh("_s");
      if (fn == "math.exp" || fn == "exp")
        body += "        float " + r + " = ft_hx::s_exp_f32(" + x + ");\n";
      else if (fn == "math.rsqrt" || fn == "rsqrt")
        body += "        float " + r + " = ft_hx::s_rsqrt_f32(" + x + ");\n";
      else if (fn == "math.sqrt" || fn == "sqrt")
        body += "        float " + r + " = (" + x + " > 0.0f) ? (" + x + " * ft_hx::s_rsqrt_f32(" + x + ")) : 0.0f;\n";
      else if (fn == "math.tanh" || fn == "tanh")
        body += "        float " + r + " = ft_hx::s_tanh_f32(" + x + ");\n";
      else if (fn == "math.absf" || fn == "abs")
        body += "        float " + r + " = (" + x + " < 0.0f) ? -(" + x + ") : (" + x + ");\n";
      else if (fn == "math.erf" || fn == "erf")
        body += "        float " + r + " = ft_hx::s_tanh_f32(1.12837917f * (" + x + " + 0.08943f * " + x + " * " + x + " * " + x + "));\n";
      else
        body += "        float " + r + " = " + x + ";\n";
      scalarExprMap[ew.getResult()] = r;
      return true;
    }
    return false;
  }

  bool emitVectorOp(Operation *op) {
    if (isa<arith::ConstantOp>(op))
      return true;
    if (auto sp = dyn_cast<triton::SplatOp>(op)) {
      vecMap[sp.getResult()] = getOrSplat(sp.getSrc());
      return true;
    }
    if (auto bc = dyn_cast<triton::BroadcastOp>(op)) {
      vecMap[bc.getResult()] = getOrSplat(bc.getSrc());
      return true;
    }
    if (auto ex = dyn_cast<triton::ExpandDimsOp>(op)) {
      vecMap[ex.getResult()] = getOrSplat(ex.getSrc());
      return true;
    }
    if (auto tbc = dyn_cast<tile::BroadcastOp>(op)) {
      vecMap[tbc.getResult()] = getOrSplat(tbc.getSrc());
      return true;
    }
    if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
      vecMap[ext.getResult()] = getOrSplat(ext.getIn());
      return true;
    }
    if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
      vecMap[tr.getResult()] = ensureSF(tr.getIn());
      return true;
    }

    // Binary AddF / SubF
    if (isa<arith::AddFOp, arith::SubFOp>(op)) {
      bool isAdd = isa<arith::AddFOp>(op);
      VecVal a = getOrSplat(op->getOperand(0));
      VecVal b = getOrSplat(op->getOperand(1));
      std::string res = fresh(isAdd ? "_add" : "_sub");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";

      if (spec.has_hvx_ieee_fp) {
        StringRef intr = isAdd ? "Q6_Vsf_vadd_VsfVsf" : "Q6_Vsf_vsub_VsfVsf";
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) + "] = " + intr.str() +
                  "(" + lane(a, u) + ", " + lane(b, u) + ");\n";
        vecMap[op->getResult(0)] = VecVal{res, RegFmt::SF, false, res};
        return true;
      }

      // v73-noieee optimal QFloat chaining!
      bool aSF = (a.fmt == RegFmt::SF);
      bool bSF = (b.fmt == RegFmt::SF);
      if (aSF && bSF) {
        StringRef intr = isAdd ? "Q6_Vqf32_vadd_VsfVsf" : "Q6_Vqf32_vsub_VsfVsf";
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) + "] = " + intr.str() +
                  "(" + lane(a, u) + ", " + lane(b, u) + ");\n";
      } else if (!aSF && bSF) {
        StringRef intr = isAdd ? "Q6_Vqf32_vadd_Vqf32Vsf" : "Q6_Vqf32_vsub_Vqf32Vsf";
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) + "] = " + intr.str() +
                  "(" + lane(a, u) + ", " + lane(b, u) + ");\n";
      } else if (aSF && !bSF) {
        if (isAdd) {
          for (int u = 0; u < U; ++u)
            body += "        " + res + "[" + std::to_string(u) +
                    "] = Q6_Vqf32_vadd_Vqf32Vsf(" + lane(b, u) + ", " + lane(a, u) + ");\n";
        } else {
          VecVal bNorm = ensureSF(op->getOperand(1));
          for (int u = 0; u < U; ++u)
            body += "        " + res + "[" + std::to_string(u) +
                    "] = Q6_Vqf32_vsub_VsfVsf(" + lane(a, u) + ", " + lane(bNorm, u) + ");\n";
        }
      } else {
        StringRef intr = isAdd ? "Q6_Vqf32_vadd_Vqf32Vqf32" : "Q6_Vqf32_vsub_Vqf32Vqf32";
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) + "] = " + intr.str() +
                  "(" + lane(a, u) + ", " + lane(b, u) + ");\n";
      }
      vecMap[op->getResult(0)] = VecVal{res, RegFmt::QF32_DIRTY, false, ""};
      return true;
    }

    // Binary MulF (normalizes QF32_DIRTY to prevent QFloat cancellation!)
    if (auto mul = dyn_cast<arith::MulFOp>(op)) {
      std::string res = fresh("_mul");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      if (spec.has_hvx_ieee_fp) {
        VecVal a = getOrSplat(mul.getLhs());
        VecVal b = getOrSplat(mul.getRhs());
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vsf_vmpy_VsfVsf(" + lane(a, u) + ", " + lane(b, u) + ");\n";
        vecMap[mul.getResult()] = VecVal{res, RegFmt::SF, false, res};
        return true;
      }
      VecVal a = ensureSF(mul.getLhs());
      VecVal b = ensureSF(mul.getRhs());
      for (int u = 0; u < U; ++u)
        body += "        " + res + "[" + std::to_string(u) +
                "] = Q6_Vqf32_vmpy_VsfVsf(" + lane(a, u) + ", " + lane(b, u) + ");\n";
      vecMap[mul.getResult()] = VecVal{res, RegFmt::QF32_CLEAN, false, ""};
      return true;
    }

    // Binary DivF: a * v_rcp_sf_n<U>(b)
    if (auto div = dyn_cast<arith::DivFOp>(op)) {
      VecVal a = ensureSF(div.getLhs());
      VecVal b = ensureSF(div.getRhs());
      std::string rcp = fresh("_rcp");
      body += "        HVX_Vector " + rcp + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u)
        body += "        " + rcp + "[" + std::to_string(u) + "] = " + lane(b, u) + ";\n";
      body += "        ft_hx::v_rcp_sf_n<" + std::to_string(U) + ">(" + rcp + ");\n";

      std::string res = fresh("_div");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      if (spec.has_hvx_ieee_fp) {
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vsf_vmpy_VsfVsf(" + lane(a, u) + ", " + rcp + "[" +
                  std::to_string(u) + "]);\n";
        vecMap[div.getResult()] = VecVal{res, RegFmt::SF, false, res};
      } else {
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vqf32_vmpy_VsfVsf(" + lane(a, u) + ", " + rcp + "[" +
                  std::to_string(u) + "]);\n";
        vecMap[div.getResult()] = VecVal{res, RegFmt::QF32_CLEAN, false, ""};
      }
      return true;
    }

    if (auto neg = dyn_cast<arith::NegFOp>(op)) {
      VecVal a = ensureSF(neg.getOperand());
      std::string res = fresh("_neg");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u)
        body += "        " + res + "[" + std::to_string(u) +
                "] = ft_hx::v_neg_sf(" + lane(a, u) + ");\n";
      vecMap[neg.getResult()] = VecVal{res, RegFmt::SF, false, res};
      return true;
    }

    if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op)) {
      VecVal a = ensureSF(op->getOperand(0));
      VecVal b = ensureSF(op->getOperand(1));
      std::string res = fresh("_max");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u)
        body += "        " + res + "[" + std::to_string(u) +
                "] = Q6_Vsf_vmax_VsfVsf(" + lane(a, u) + ", " + lane(b, u) + ");\n";
      vecMap[op->getResult(0)] = VecVal{res, RegFmt::SF, false, res};
      return true;
    }

    if (isa<arith::MinimumFOp, arith::MinNumFOp>(op)) {
      VecVal a = ensureSF(op->getOperand(0));
      VecVal b = ensureSF(op->getOperand(1));
      std::string res = fresh("_min");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u)
        body += "        " + res + "[" + std::to_string(u) +
                "] = Q6_Vsf_vmin_VsfVsf(" + lane(a, u) + ", " + lane(b, u) + ");\n";
      vecMap[op->getResult(0)] = VecVal{res, RegFmt::SF, false, res};
      return true;
    }

    if (auto cmp = dyn_cast<arith::CmpFOp>(op)) {
      VecVal a = ensureSF(cmp.getLhs());
      VecVal b = ensureSF(cmp.getRhs());
      std::string res = fresh("_cmp");
      body += "        HVX_VectorPred " + res + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u) {
        std::string lu = lane(a, u), ru = lane(b, u);
        std::string expr;
        switch (cmp.getPredicate()) {
        case arith::CmpFPredicate::OGT: case arith::CmpFPredicate::UGT:
          expr = "Q6_Q_vcmp_gt_VsfVsf(" + lu + ", " + ru + ")"; break;
        case arith::CmpFPredicate::OLT: case arith::CmpFPredicate::ULT:
          expr = "Q6_Q_vcmp_gt_VsfVsf(" + ru + ", " + lu + ")"; break;
        case arith::CmpFPredicate::OGE: case arith::CmpFPredicate::UGE:
          expr = "Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(" + ru + ", " + lu + "))"; break;
        case arith::CmpFPredicate::OLE: case arith::CmpFPredicate::ULE:
          expr = "Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(" + lu + ", " + ru + "))"; break;
        case arith::CmpFPredicate::OEQ: case arith::CmpFPredicate::UEQ:
          expr = "Q6_Q_vcmp_eq_VwVw(" + lu + ", " + ru + ")"; break;
        default:
          expr = "Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(" + lu + ", " + ru + "))"; break;
        }
        body += "        " + res + "[" + std::to_string(u) + "] = " + expr + ";\n";
      }
      vecMap[cmp.getResult()] = VecVal{res, RegFmt::PRED, false, ""};
      return true;
    }

    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      VecVal c = getOrSplat(sel.getCondition());
      VecVal t = ensureSF(sel.getTrueValue());
      VecVal f = ensureSF(sel.getFalseValue());
      std::string res = fresh("_sel");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      for (int u = 0; u < U; ++u)
        body += "        " + res + "[" + std::to_string(u) +
                "] = Q6_V_vmux_QVV(" + lane(c, u) + ", " + lane(t, u) + ", " + lane(f, u) + ");\n";
      vecMap[sel.getResult()] = VecVal{res, RegFmt::SF, false, res};
      return true;
    }

    if (auto exp = dyn_cast<math::ExpOp>(op))
      return emitUnaryMath(exp.getResult(), exp.getOperand(), "exp");
    if (auto rsq = dyn_cast<math::RsqrtOp>(op))
      return emitUnaryMath(rsq.getResult(), rsq.getOperand(), "rsqrt");
    if (auto sq = dyn_cast<math::SqrtOp>(op))
      return emitUnaryMath(sq.getResult(), sq.getOperand(), "sqrt");
    if (auto th = dyn_cast<math::TanhOp>(op))
      return emitUnaryMath(th.getResult(), th.getOperand(), "tanh");
    if (auto ab = dyn_cast<math::AbsFOp>(op))
      return emitUnaryMath(ab.getResult(), ab.getOperand(), "absf");
    if (auto erf = dyn_cast<math::ErfOp>(op))
      return emitUnaryMath(erf.getResult(), erf.getOperand(), "erf");
    if (auto fma = dyn_cast<math::FmaOp>(op)) {
      VecVal a = ensureSF(fma.getA());
      VecVal b = ensureSF(fma.getB());
      VecVal c = ensureSF(fma.getC());
      std::string res = fresh("_fma");
      body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
      if (spec.has_hvx_ieee_fp) {
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(" + lane(a, u) + ", " +
                  lane(b, u) + "), " + lane(c, u) + ");\n";
        vecMap[fma.getResult()] = VecVal{res, RegFmt::SF, false, res};
      } else {
        for (int u = 0; u < U; ++u)
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(" + lane(a, u) + ", " +
                  lane(b, u) + "), " + lane(c, u) + ");\n";
        vecMap[fma.getResult()] = VecVal{res, RegFmt::QF32_DIRTY, false, ""};
      }
      return true;
    }
    if (auto ew = dyn_cast<tile::ElemwiseOp>(op)) {
      StringRef fn = ew.getFunc();
      if (fn == "math.exp" || fn == "exp")
        return emitUnaryMath(ew.getResult(), ew.getInputs()[0], "exp");
      if (fn == "math.rsqrt" || fn == "rsqrt")
        return emitUnaryMath(ew.getResult(), ew.getInputs()[0], "rsqrt");
      if (fn == "math.sqrt" || fn == "sqrt")
        return emitUnaryMath(ew.getResult(), ew.getInputs()[0], "sqrt");
      if (fn == "math.tanh" || fn == "tanh")
        return emitUnaryMath(ew.getResult(), ew.getInputs()[0], "tanh");
      if (fn == "math.absf" || fn == "abs")
        return emitUnaryMath(ew.getResult(), ew.getInputs()[0], "absf");
      if (fn == "math.erf" || fn == "erf")
        return emitUnaryMath(ew.getResult(), ew.getInputs()[0], "erf");
    }
    return false;
  }

  bool emitUnaryMath(Value result, Value operand, StringRef kind) {
    VecVal a = ensureSF(operand);
    std::string res = fresh(("_" + kind).str());
    body += "        HVX_Vector " + res + "[" + std::to_string(U) + "];\n";
    if (kind == "absf") {
      for (int u = 0; u < U; ++u)
        body += "        " + res + "[" + std::to_string(u) +
                "] = ft_hx::v_abs_sf(" + lane(a, u) + ");\n";
      vecMap[result] = VecVal{res, RegFmt::SF, false, res};
      return true;
    }
    for (int u = 0; u < U; ++u)
      body += "        " + res + "[" + std::to_string(u) + "] = " + lane(a, u) + ";\n";
    if (kind == "exp") {
      body += "        ft_hx::v_exp_sf_n<" + std::to_string(U) + ">(" + res + ");\n";
      vecMap[result] = VecVal{res, RegFmt::SF, false, res};
    } else if (kind == "rsqrt") {
      body += "        ft_hx::v_rsqrt_sf_n<" + std::to_string(U) + ">(" + res + ");\n";
      vecMap[result] = VecVal{res, RegFmt::SF, false, res};
    } else if (kind == "sqrt") {
      body += "        ft_hx::v_rsqrt_sf_n<" + std::to_string(U) + ">(" + res + ");\n";
      for (int u = 0; u < U; ++u) {
        if (spec.has_hvx_ieee_fp)
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vsf_vmpy_VsfVsf(" + lane(a, u) + ", " + res + "[" + std::to_string(u) + "]);\n";
        else
          body += "        " + res + "[" + std::to_string(u) +
                  "] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(" + lane(a, u) + ", " +
                  res + "[" + std::to_string(u) + "]));\n";
      }
      vecMap[result] = VecVal{res, RegFmt::SF, false, res};
    } else if (kind == "tanh") {
      body += "        ft_hx::v_tanh_sf_n<" + std::to_string(U) + ">(" + res + ");\n";
      vecMap[result] = VecVal{res, RegFmt::SF, false, res};
    } else if (kind == "erf") {
      // erf(x) ~= tanh(1.12837917 * (x + 0.08943 * x^3))
      std::string c1 = fresh("_ec1"), c2 = fresh("_ec2");
      preloop += "    const HVX_Vector " + c1 + " = ft_hx::v_splat_f32(1.12837917f);\n";
      preloop += "    const HVX_Vector " + c2 + " = ft_hx::v_splat_f32(0.08943f);\n";
      for (int u = 0; u < U; ++u) {
        std::string lu = lane(a, u);
        body += "        {\n";
        body += "            HVX_Vector _x2 = ft_hx::v_mul_sf(" + lu + ", " + lu + ");\n";
        body += "            HVX_Vector _x3 = ft_hx::v_mul_sf(_x2, " + lu + ");\n";
        body += "            HVX_Vector _inner = ft_hx::v_add_sf(" + lu + ", ft_hx::v_mul_sf(" + c2 + ", _x3));\n";
        body += "            " + res + "[" + std::to_string(u) + "] = ft_hx::v_mul_sf(" + c1 + ", _inner);\n";
        body += "        }\n";
      }
      body += "        ft_hx::v_tanh_sf_n<" + std::to_string(U) + ">(" + res + ");\n";
      vecMap[result] = VecVal{res, RegFmt::SF, false, res};
    }
    return true;
  }
};

// ============================================================================
// 3. Function IR Analysis Helpers (PR #1421 GEP paths, I/O buffers, Stages)
// ============================================================================
struct ScalarBinding {
  std::string expr;
  bool isRelocatedPtr = false;
  std::string pointeeCType;
};

struct AnalyzedStage {
  FunctionOpInterface fn;
  std::string name;
  std::string schedule; // "elem_1d", "row_parallel", "cube_gemm", "flash_attn_prefill", "quant_matmul"
  std::string quantMode; // "q8_0" or "w4a16"
  int64_t subTileElems = 4096;

  // Input/Output tensor buffers in order of appearance
  struct BufInfo {
    Value bufVal;      // !tile.buf value
    Value gmPtrVal;    // !tt.ptr<T> value (may come from arg or PR#1421 struct load!)
    int gmArgIdx = -1; // >=0 if directly a function ptr arg
    std::string gmExpr;// C++ expression yielding pointer
    bool isVtcmHandoff = false;
    std::string handoffName;
    bool isOutput = false;
    std::string elemCType = "float";
  };

  SmallVector<BufInfo> inputs;
  SmallVector<BufInfo> outputs;
  DenseMap<Value, int> toTensorToInputIdx;   // tile.to_tensor result -> inputs idx
  DenseMap<Value, int> storeTensorToOutIdx;  // tile.store_tensor src -> outputs idx

  // PR #1421 struct GEP / scalar load bindings
  DenseMap<Value, std::string> gepPath;
  DenseMap<Value, ScalarBinding> scalarLoads;

  // Ordered compute SSA ops
  SmallVector<Operation *> computeOps;
  SmallVector<Operation *> reduceOps; // tile.reduce or tt.reduce
  tile::CubeLaunchOp cubeOp = nullptr;
  Value cubeAccTensor;

  // Generic composable scf.for tile loop (Topology H)
  scf::ForOp loopOp = nullptr;
  SmallVector<Operation *> loopBodyOps;
  SmallVector<Operation *> postLoopOps;
  DenseSet<int> loopInputIdxs;
};

inline bool isComputeSSAOp(Operation *op) {
  if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(op)) {
    Type resTy = op->getResult(0).getType();
    if (auto rtt = dyn_cast<RankedTensorType>(resTy)) {
      if (!isa<FloatType>(rtt.getElementType()))
        return false;
    } else if (!isa<FloatType>(resTy)) {
      return false;
    }
    return true;
  }
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::NegFOp, arith::MaximumFOp, arith::MaxNumFOp,
             arith::MinimumFOp, arith::MinNumFOp, arith::CmpFOp,
             arith::SelectOp, arith::ExtFOp, arith::TruncFOp,
             math::ExpOp, math::RsqrtOp, math::SqrtOp, math::TanhOp,
             math::AbsFOp, math::FmaOp, math::ErfOp,
             tile::ElemwiseOp, tile::BroadcastOp>(op);
}

inline void resolveStructGepsAndScalarLoads(FunctionOpInterface fn,
                                            const StructRegistry &structs,
                                            AnalyzedStage &st,
                                            const DenseMap<Value, int> &ptrArgIndex) {
  // Map struct pointer args: arg -> "reinterpret_cast<const FtStruct_K *>(args->bufs[idx])"
  for (BlockArgument arg : fn.getArguments()) {
    auto ptrTy = dyn_cast<triton::PointerType>(arg.getType());
    if (!ptrTy) continue;
    if (auto sTy = dyn_cast<tile::StructType>(ptrTy.getPointeeType())) {
      int idx = ptrArgIndex.lookup(arg);
      st.gepPath[arg] = "(*reinterpret_cast<const " + structs.names.lookup(sTy) +
                        " *>(args->bufs[" + std::to_string(idx) + "]))";
    }
  }

  fn.walk([&](Operation *op) {
    if (auto sg = dyn_cast<tile::StructGepOp>(op)) {
      auto it = st.gepPath.find(sg.getPtr());
      if (it != st.gepPath.end())
        st.gepPath[sg.getResult()] = "(" + it->second + "." + sg.getField().str() + ")";
    } else if (auto ag = dyn_cast<tile::ArrayGepOp>(op)) {
      auto it = st.gepPath.find(ag.getPtr());
      if (it != st.gepPath.end()) {
        std::string idxStr = "0";
        if (auto cst = ag.getIndex().getDefiningOp<arith::ConstantOp>())
          if (auto ia = dyn_cast<IntegerAttr>(cst.getValue()))
            idxStr = std::to_string(ia.getInt());
        st.gepPath[ag.getResult()] = "(" + it->second + "[" + idxStr + "])";
      }
    } else if (auto ld = dyn_cast<triton::LoadOp>(op)) {
      if (isa<RankedTensorType>(ld.getResult().getType()))
        return;
      auto it = st.gepPath.find(ld.getPtr());
      if (it == st.gepPath.end())
        return;
      ScalarBinding sb;
      if (auto resPtr = dyn_cast<triton::PointerType>(ld.getResult().getType())) {
        sb.isRelocatedPtr = true;
        sb.pointeeCType = cScalarType(resPtr.getPointeeType());
        sb.expr = "ft_hx::relocate_ptr<" + sb.pointeeCType + ">(" + it->second + ", args)";
      } else {
        sb.expr = it->second;
      }
      st.scalarLoads[ld.getResult()] = sb;
    }
  });
}

inline AnalyzedStage analyzeStage(FunctionOpInterface fn,
                                  const StructRegistry &structs) {
  AnalyzedStage st;
  st.fn = fn;
  st.name = fn.getName().str();
  if (auto sch = fn->getAttrOfType<StringAttr>("hexagon.schedule"))
    st.schedule = sch.getValue().str();
  if (auto qm = fn->getAttrOfType<StringAttr>("hexagon.quant_mode"))
    st.quantMode = qm.getValue().str();
  if (auto sub = fn->getAttrOfType<IntegerAttr>("hexagon.sub_tile_elems"))
    st.subTileElems = sub.getInt();

  // Assign each pointer argument a dmabuf slot index in args->bufs[idx].
  DenseMap<Value, int> ptrArgIndex;
  int nextBufIdx = 0;
  for (BlockArgument arg : fn.getArguments()) {
    if (isa<triton::PointerType>(arg.getType()))
      ptrArgIndex[arg] = nextBufIdx++;
  }

  resolveStructGepsAndScalarLoads(fn, structs, st, ptrArgIndex);

  // Map tile.alloc -> GM pointer via tile.copy
  DenseMap<Value, Value> bufToGmIn;
  DenseMap<Value, Value> bufToGmOut;
  DenseMap<Value, tile::AllocOp> valToAlloc;

  unsigned cubeCount = 0;
  bool hasQuantWeight = false;
  fn.walk([&](Operation *op) {
    if (auto alloc = dyn_cast<tile::AllocOp>(op)) {
      valToAlloc[alloc.getResult()] = alloc;
    } else if (auto cp = dyn_cast<tile::CopyOp>(op)) {
      if (isa<tile::BufType>(cp.getDst().getType()))
        bufToGmIn[cp.getDst()] = cp.getSrc();
      else if (isa<tile::BufType>(cp.getSrc().getType()))
        bufToGmOut[cp.getSrc()] = cp.getDst();
    } else if (auto cube = dyn_cast<tile::CubeLaunchOp>(op)) {
      st.cubeOp = cube;
      ++cubeCount;
      if (auto bty = dyn_cast<tile::BufType>(cube.getB().getType())) {
        if (bty.getElementType().isInteger(8) || bty.getElementType().isInteger(4))
          hasQuantWeight = true;
      }
    }
  });

  auto resolveGmExpr = [&](Value ptrVal, std::string &expr, int &argIdx,
                           StringRef elemCType) {
    argIdx = -1;
    if (!ptrVal) return;
    if (auto it = ptrArgIndex.find(ptrVal); it != ptrArgIndex.end()) {
      argIdx = it->second;
      expr = "reinterpret_cast<" + elemCType.str() + " *>(args->bufs[" +
             std::to_string(argIdx) + "])";
      return;
    }
    if (auto sit = st.scalarLoads.find(ptrVal); sit != st.scalarLoads.end()) {
      expr = sit->second.expr;
      return;
    }
    // Check gm_offset
    if (auto gmo = ptrVal.getDefiningOp<tile::GmOffsetOp>()) {
      if (auto it = ptrArgIndex.find(gmo.getBase()); it != ptrArgIndex.end()) {
        argIdx = it->second;
        expr = "reinterpret_cast<" + elemCType.str() + " *>(args->bufs[" +
               std::to_string(argIdx) + "])";
      } else if (auto sit = st.scalarLoads.find(gmo.getBase());
                 sit != st.scalarLoads.end()) {
        expr = sit->second.expr;
      }
    }
  };

  // Collect scf.for (if present), tile.to_tensor (inputs), tile.store_tensor (outputs) and compute ops.
  fn.walk([&](scf::ForOp fo) {
    if (!st.loopOp)
      st.loopOp = fo;
  });

  fn.walk([&](Operation *op) {
    if (op->getParentOp() && isa<triton::ReduceOp>(op->getParentOp()))
      return;
    const bool inLoop = (st.loopOp && st.loopOp->isAncestor(op) && op != st.loopOp.getOperation());
    if (auto tt = dyn_cast<tile::ToTensorOp>(op)) {
      Value buf = tt.getSrc();
      if (st.cubeOp && buf == st.cubeOp.getAcc()) {
        st.cubeAccTensor = tt.getResult();
        return;
      }
      AnalyzedStage::BufInfo bi;
      bi.bufVal = buf;
      bi.isOutput = false;
      if (auto bty = dyn_cast<tile::BufType>(buf.getType()))
        bi.elemCType = cScalarType(bty.getElementType());
      if (auto alloc = valToAlloc.lookup(buf)) {
        if (alloc->hasAttr("hexagon.vtcm_resident")) {
          bi.isVtcmHandoff = true;
          if (auto hn = alloc->getAttrOfType<StringAttr>("hexagon.handoff_name"))
            bi.handoffName = hn.getValue().str();
          else if (auto c = alloc.getComment())
            bi.handoffName = c->str();
          else
            bi.handoffName = "handoff_0";
        }
      }
      if (auto gm = bufToGmIn.lookup(buf)) {
        bi.gmPtrVal = gm;
        resolveGmExpr(gm, bi.gmExpr, bi.gmArgIdx, bi.elemCType);
      }
      int idx = static_cast<int>(st.inputs.size());
      st.inputs.push_back(bi);
      st.toTensorToInputIdx[tt.getResult()] = idx;
      if (inLoop)
        st.loopInputIdxs.insert(idx);
    } else if (auto sto = dyn_cast<tile::StoreTensorOp>(op)) {
      Value buf = sto.getDst();
      AnalyzedStage::BufInfo bi;
      bi.bufVal = buf;
      bi.isOutput = true;
      if (auto bty = dyn_cast<tile::BufType>(buf.getType()))
        bi.elemCType = cScalarType(bty.getElementType());
      if (auto alloc = valToAlloc.lookup(buf)) {
        if (alloc->hasAttr("hexagon.vtcm_resident")) {
          bi.isVtcmHandoff = true;
          if (auto hn = alloc->getAttrOfType<StringAttr>("hexagon.handoff_name"))
            bi.handoffName = hn.getValue().str();
          else if (auto c = alloc.getComment())
            bi.handoffName = c->str();
          else
            bi.handoffName = "handoff_0";
        }
      }
      if (auto gm = bufToGmOut.lookup(buf)) {
        bi.gmPtrVal = gm;
        resolveGmExpr(gm, bi.gmExpr, bi.gmArgIdx, bi.elemCType);
      }
      int idx = static_cast<int>(st.outputs.size());
      st.outputs.push_back(bi);
      st.storeTensorToOutIdx[sto.getSrc()] = idx;
    } else if (isa<tile::ReduceOp, triton::ReduceOp>(op)) {
      st.reduceOps.push_back(op);
    } else if (isComputeSSAOp(op)) {
      st.computeOps.push_back(op);
      if (inLoop)
        st.loopBodyOps.push_back(op);
      else
        st.postLoopOps.push_back(op);
    }
  });

  if (st.schedule.empty()) {
    if (cubeCount >= 2)
      st.schedule = "flash_attn_prefill";
    else if (!st.quantMode.empty() || hasQuantWeight)
      st.schedule = "quant_matmul";
    else if (st.cubeOp)
      st.schedule = "cube_gemm";
    else if (!st.reduceOps.empty())
      st.schedule = "row_parallel";
    else if (st.loopOp)
      st.schedule = "generic_tile_loop";
    else
      st.schedule = "elem_1d";
  }
  if (st.schedule == "quant_matmul" && st.quantMode.empty())
    st.quantMode = "q8_0";
  return st;
}


// Topology emitter entry points (implemented in Emit*.cpp translation units)
void emitElem1DKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                      const hx::HexagonTargetSpec &spec,
                      const StructRegistry &structs);
void emitRowParallelKernel(llvm::raw_ostream &os,
                           MutableArrayRef<AnalyzedStage> stages,
                           const hx::HexagonTargetSpec &spec,
                           const StructRegistry &structs);
void emitCubeGemmKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                        const hx::HexagonTargetSpec &spec, bool asyncHmx);
void emitFlashAttnPrefillKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                                const hx::HexagonTargetSpec &spec,
                                bool asyncHmx);
void emitQuantMatmulKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                           const hx::HexagonTargetSpec &spec);
void emitGqaDecodeAttnKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                             const hx::HexagonTargetSpec &spec);
void emitQkNormRopeKvKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                            const hx::HexagonTargetSpec &spec);
void emitGenericTileLoopKernel(llvm::raw_ostream &os, AnalyzedStage &st,
                               const hx::HexagonTargetSpec &spec);

} // namespace mlir::triton::hexagon::emitter
