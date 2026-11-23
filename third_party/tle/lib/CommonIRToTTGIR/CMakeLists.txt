add_triton_library(TleCommonIRToTTGIR
  CommonIRToTTGIR.cpp
  SelectAutoSharedLayout.cpp

  DEPENDS
  TleCommonIRToTTGIRPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRSCFDialect
  CommonIRIR
  TritonIR
  TritonGPUIR
)
