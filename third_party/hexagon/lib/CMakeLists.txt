add_triton_library(HexagonCommonIR
  TritonToHexagonCommonIRPass.cpp
  HexagonBundleVtcmHandoffPass.cpp
  EmitElemAndRow.cpp
  EmitHmxAndFlash.cpp
  EmitQuantAndAttn.cpp
  EmitGenericLoop.cpp
  CommonIRToHexagonCPass.cpp

  DEPENDS
  HexagonPassesIncGen
  CommonIRTableGen
  CommonIRAttrDefsIncGen
  CommonIRTypesIncGen

  LINK_LIBS PUBLIC
  CommonIRIR
  CommonIRTransforms
  TritonIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRSupport
)
