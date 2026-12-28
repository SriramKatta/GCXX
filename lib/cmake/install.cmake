# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sriram Katta
#
# Install rules for find_package(GCXX CONFIG).

include(CMakePackageConfigHelpers)

set(_gcxx_config_dir "${CMAKE_INSTALL_DATADIR}/cmake/GCXX")

install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/gcxx"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING
  PATTERN "*.hpp"
  PATTERN "*.inl"
)
install(FILES "${mdspan_SOURCE_DIR}/mdspan.hpp"
        DESTINATION "${GCXX_INSTALL_MDSPAN_DIR}"
)

# Each optional library has its own export set. Thus the package config can omit
# it when the consumer does not have the SDK library.
set_target_properties(${LIB_INTERNAL_NAME} PROPERTIES EXPORT_NAME gcxx)
set_target_properties(gcxx_blas PROPERTIES EXPORT_NAME blas)
set_target_properties(gcxx_sparse PROPERTIES EXPORT_NAME sparse)

install(TARGETS ${LIB_INTERNAL_NAME} EXPORT GCXXTargets)
install(TARGETS gcxx_blas EXPORT GCXXblasTargets)
install(TARGETS gcxx_sparse EXPORT GCXXsparseTargets)

foreach(_set IN ITEMS GCXXTargets GCXXblasTargets GCXXsparseTargets)
  install(
    EXPORT ${_set}
    NAMESPACE gcxx::
    DESTINATION "${_gcxx_config_dir}"
  )
endforeach()

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GCXXConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/GCXXConfig.cmake"
  INSTALL_DESTINATION "${_gcxx_config_dir}"
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/GCXXConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
  ARCH_INDEPENDENT
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/GCXXConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/GCXXConfigVersion.cmake"
        DESTINATION "${_gcxx_config_dir}"
)
