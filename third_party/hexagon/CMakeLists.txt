#===----------------------------------------------------------------------===#
# FlagTree CommonIR -> Hexagon C++17 Standalone General Operator Backend
#===----------------------------------------------------------------------===#

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include)

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
