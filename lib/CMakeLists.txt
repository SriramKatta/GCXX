set(LIB_INTERNAL_NAME gpu_cxx)

include(cmake/mdspan.cmake)
include(GNUInstallDirs)

add_library(${LIB_INTERNAL_NAME} INTERFACE)
add_library(gcxx::gcxx ALIAS ${LIB_INTERNAL_NAME})
# An installed package has no mdspan_headers target. It uses a private copy of
# mdspan.hpp, which does not overwrite another mdspan installation.
set(GCXX_INSTALL_MDSPAN_DIR
    "${CMAKE_INSTALL_INCLUDEDIR}/gcxx/third_party/mdspan"
)
target_include_directories(
  ${LIB_INTERNAL_NAME}
  INTERFACE "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
            "$<INSTALL_INTERFACE:${GCXX_INSTALL_MDSPAN_DIR}>"
)
target_link_libraries(
  ${LIB_INTERNAL_NAME} INTERFACE "$<BUILD_INTERFACE:mdspan_headers>"
)

set_target_properties(
  ${LIB_INTERNAL_NAME} PROPERTIES INTERFACE_POSITION_INDEPENDENT_CODE ON
)

set_property(
  TARGET ${LIB_INTERNAL_NAME} PROPERTY "${GCXX_GPU_LANG}_STANDARD" 17
)

target_compile_features(${LIB_INTERNAL_NAME} INTERFACE cxx_std_17)

target_compile_definitions(
  ${LIB_INTERNAL_NAME} INTERFACE "CMAKE_GCXX_${GCXX_GPU_LANG}_MODE"
)

if(GCXX_WITH_EXCEPTIONS)
  target_compile_definitions(
    ${LIB_INTERNAL_NAME} INTERFACE "GCXX_WITH_EXCEPTIONS"
  )
endif()

if(GCXX_ENABLE_RUNTIME_CHECKS)
  target_compile_definitions(
    ${LIB_INTERNAL_NAME} INTERFACE "GCXX_ENABLE_RUNTIME_CHECKS"
  )
endif()

# Debug builds use strict warnings: -Wall, -Wextra, -Wshadow, -Wconversion and
# -Werror. Thus you find problems in the gcxx headers early.
# The library is header-only. These INTERFACE options apply to each file that
# links to gcxx, such as examples, tests and benchmarks.
# For CUDA, -Xcompiler sends the flags to the host compiler. HIP uses clang and
# accepts the flags directly.
# The flags apply only when gcxx is the top-level project. BUILD_INTERFACE keeps
# them out of the installed package. Thus other projects do not get -Werror from
# gcxx.
#
# -Wno-reorder (CUDA only):
# nvcc changes the order of base-class initializers in the host code that it
# generates. Then gcc gives a -Wreorder warning, although the source is correct.
# The construction order does not change. It always follows the declaration
# order. To examine the generated code, use "nvcc --keep". For an example, see
# KernelNodeParams in lib/gcxx/runtime/graph/params/.
#
# -Wpedantic is off, because two parts of the macro core do not obey ISO C++17:
#   1. Some variadic macros get no variable arguments. See GCXX_REQUIRES_EXPR in
#      lib/gcxx/runtime/details/type_traits.hpp. C++17 has no standard solution.
#      __VA_OPT__ is available only from C++20.
#   2. Some macro arguments contain #if, #elif and #endif. There are
#      approximately 40 such calls, for example GCXX_SAFE_RUNTIME_CALL in
#      runtime_backend/. This method selects the backend at compile time.
# Enable -Wpedantic after a refactor of the macro core or a move to C++20.

if(GCXX_TOPLEVEL_PROJECT)
  target_compile_options(
    ${LIB_INTERNAL_NAME}
    INTERFACE
      "$<BUILD_INTERFACE:$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX,HIP>>:-Wall;-Wextra;-Wshadow;-Wconversion;-Werror>>"
      "$<BUILD_INTERFACE:$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-Xcompiler=-Wall,-Wextra,-Wshadow,-Wconversion,-Wno-reorder,-Werror>>"
  )
endif()

if(GCXX_CUDA_MODE)
  target_link_libraries(${LIB_INTERNAL_NAME} INTERFACE CUDA::cudart)
  set_target_properties(
    ${LIB_INTERNAL_NAME} PROPERTIES CMAKE_CUDA_SEPRABLE_COMPILATION ON
  )
elseif(GCXX_HIP_MODE)
  target_link_libraries(${LIB_INTERNAL_NAME} INTERFACE hip::host)
endif()

# BLAS backend (cuBLAS/hipBLAS).Consumers that use BlasHandle opt in by linking gcxx::blas.
# And including the appropriate header file
add_library(gcxx_blas INTERFACE)
add_library(gcxx::blas ALIAS gcxx_blas)
target_link_libraries(gcxx_blas INTERFACE gcxx::gcxx)
if(GCXX_CUDA_MODE)
  target_link_libraries(gcxx_blas INTERFACE CUDA::cublas)
elseif(GCXX_HIP_MODE)
  find_package(hipblas REQUIRED)
  target_link_libraries(gcxx_blas INTERFACE roc::hipblas)
endif()

# SPARSE backend (cuSPARSE/hipSPARSE, Generic API only). Consumers that use
# SparseHandle or the Sp*/Dn* descriptors opt in by linking gcxx::sparse.
add_library(gcxx_sparse INTERFACE)
add_library(gcxx::sparse ALIAS gcxx_sparse)
target_link_libraries(gcxx_sparse INTERFACE gcxx::gcxx)
if(GCXX_CUDA_MODE)
  target_link_libraries(gcxx_sparse INTERFACE CUDA::cusparse)
elseif(GCXX_HIP_MODE)
  find_package(hipsparse REQUIRED)
  target_link_libraries(gcxx_sparse INTERFACE roc::hipsparse)
endif()

# Register all library headers as clang-tidy targets.
# gcxx_tidy_add_target is a no-op when GCXX_ENABLE_CLANG_TIDY=OFF.
file(
  GLOB_RECURSE
  _gcxx_headers
  "${CMAKE_CURRENT_SOURCE_DIR}/gcxx/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/gcxx/*.hxx"
  "${CMAKE_CURRENT_SOURCE_DIR}/gcxx/*.hh"
  "${CMAKE_CURRENT_SOURCE_DIR}/gcxx/*.cuh"
)

# Skip backend headers for the *inactive* backend: they include that backend's
# SDK unconditionally (cuda_runtime.h / hip_runtime.h), which is not present
# when tidy runs inside a single-backend container.
set(_gcxx_tidy_exclude "")
if(GCXX_CUDA_MODE)
  set(_gcxx_tidy_exclude "backend/hip_[^/]*\\.hpp$")
elseif(GCXX_HIP_MODE)
  set(_gcxx_tidy_exclude "backend/cuda_[^/]*\\.hpp$")
endif()
if(_gcxx_tidy_exclude)
  list(
    FILTER
    _gcxx_headers
    EXCLUDE
    REGEX
    "${_gcxx_tidy_exclude}"
  )
endif()

gcxx_tidy_add_target(
  TARGET
  gcxx
  SOURCES
  ${_gcxx_headers}
)

# Only as the top-level project, so that the install of a parent project does not
# also install gcxx.
if(GCXX_TOPLEVEL_PROJECT)
  include(cmake/install.cmake)
endif()
