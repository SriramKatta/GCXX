// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_MEMORY_SCALARS_DEVICE_SCALAR_VIEW_HPP_
#define GCXX_RUNTIME_MEMORY_SCALARS_DEVICE_SCALAR_VIEW_HPP_

#include <type_traits>

#include <gcxx/internal/prologue.hpp>

GCXX_NAMESPACE_MAIN_BEGIN()

// Non-owning, copyable marker: "read this scalar from device memory".
// Selects device pointer mode in BLAS dispatch and is the stored factor type
// of blas::scaled_accessor. gcxx::blas::device_scalar aliases this type.
// Lifetime contract: the pointed-to value must outlive every view (and every
// BLAS call consuming it) — same as a raw pointer.
template <class T>
struct device_scalar_view {
  // NOLINTNEXTLINE(cppcoreguidelines-non-private-member-variables-in-classes)
  const T* ptr;
};

GCXX_NAMESPACE_MAIN_END()

GCXX_NAMESPACE_MAIN_DETAILS_BEGIN()

// Duck-typed detection of the owning gcxx::scalar, which carries a public
// `static constexpr bool is_gcxx_scalar = true`. Distinguishes scalar from
// buffer/uninit_buffer (those also carry a `properties` alias, so property
// detection would be ambiguous).
template <class T>
GCXX_CONCEPT has_owning_scalar_tag_v =
  GCXX_REQUIRES_EXPR((T))(requires(T::is_gcxx_scalar));

template <class T>
GCXX_CONCEPT is_owning_scalar_v =
  has_owning_scalar_tag_v<std::remove_cv_t<std::remove_reference_t<T>>>;

GCXX_NAMESPACE_MAIN_DETAILS_END()

#endif
