//===- TargetSpec.h - Cross-generation Hexagon target specification -*- C++ -*-===//
//
// Parameterizes code generation across Qualcomm Hexagon generations:
//   - v73-noieee : QCS8550 (4 HVX threads, 8 MB VTCM, QFloat Vqf32 only, HMX v73)
//   - v73-ieee   : QCS9075 (4 HVX threads, 8 MB VTCM, native IEEE HVX Vsf, HMX v73)
//   - v79        : SM8750  (4 HVX threads, 8 MB VTCM, native IEEE HVX Vsf, HMX v79)
//   - v81        : Next-gen(6 HVX threads, 8 MB VTCM, native IEEE HVX Vsf, HMX v81)
//
//===----------------------------------------------------------------------===//

#ifndef FLAGTREE_HEXAGON_TARGETSPEC_H
#define FLAGTREE_HEXAGON_TARGETSPEC_H

#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <string>

namespace mlir::triton::hexagon {

struct HexagonTargetSpec {
  std::string name = "v73-noieee";
  std::string march = "v73";
  uint32_t hvx_width_bytes = 128;      // 128B HVX = 32 x fp32 / 64 x fp16
  uint32_t num_hvx_threads = 4;        // 4 on v73/v79, 6 on v81
  uint32_t vtcm_bytes = 8u * 1024u * 1024u; // 8 MB VTCM
  uint32_t vtcm_usable_bytes = 7u * 1024u * 1024u; // Conservative usable budget
  bool has_hvx_ieee_fp = false;        // FALSE on QCS8550, TRUE on QCS9075/v79/v81
  bool has_hmx = true;
  bool has_async_hmx_thread = true;    // Dedicated 5th hardware thread for HVX || HMX
  uint32_t hmx_tile_m = 32;
  uint32_t hmx_tile_n = 32;
  uint32_t hmx_tile_k = 32;
  uint32_t udma_align_bytes = 128;
  uint32_t hmx_align_bytes = 2048;

  uint32_t lanesF32() const { return hvx_width_bytes / 4; }
  uint32_t lanesF16() const { return hvx_width_bytes / 2; }
  uint32_t perThreadVtcmBudget() const { return vtcm_usable_bytes / num_hvx_threads; }

  static HexagonTargetSpec fromName(llvm::StringRef targetName) {
    HexagonTargetSpec spec;
    if (targetName == "v73-noieee" || targetName == "qcs8550" || targetName.empty()) {
      spec.name = "v73-noieee";
      spec.march = "v73";
      spec.num_hvx_threads = 4;
      spec.has_hvx_ieee_fp = false;
    } else if (targetName == "v73-ieee" || targetName == "qcs9075") {
      spec.name = "v73-ieee";
      spec.march = "v73";
      spec.num_hvx_ieee_fp_set(4, true);
    } else if (targetName == "v79") {
      spec.name = "v79";
      spec.march = "v79";
      spec.num_hvx_ieee_fp_set(4, true);
    } else if (targetName == "v81") {
      spec.name = "v81";
      spec.march = "v81";
      spec.num_hvx_ieee_fp_set(6, true);
    } else {
      spec.name = targetName.str();
      spec.march = "v73";
      spec.num_hvx_threads = 4;
      spec.has_hvx_ieee_fp = false;
    }
    return spec;
  }

  std::string compilerFlags() const {
    std::string f = "-O3 -std=c++17 -fPIC -shared -m" + march +
                    " -mhvx -mhvx-length=128B -mhvx-qfloat";
    if (!has_hvx_ieee_fp)
      f += " -mno-hvx-ieee-fp";
    f += " -G0";
    if (has_hmx)
      f += " -mhmx";
    f += " -Drestrict=__restrict -fno-exceptions -fno-rtti";
    return f;
  }

private:
  void num_hvx_ieee_fp_set(uint32_t threads, bool ieee) {
    num_hvx_threads = threads;
    has_hvx_ieee_fp = ieee;
  }
};

} // namespace mlir::triton::hexagon

#endif // FLAGTREE_HEXAGON_TARGETSPEC_H
