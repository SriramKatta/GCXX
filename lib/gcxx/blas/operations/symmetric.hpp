// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_BLAS_OPERATIONS_SYMMETRIC_HPP_
#define GCXX_BLAS_OPERATIONS_SYMMETRIC_HPP_

#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/details/type_traits.hpp>
#include <gcxx/runtime_backend/backend_blas.hpp>

GCXX_NAMESPACE_MAIN_BLAS_BEGIN()

// Triangle accessed; other side assumed symmetric (P1673R13 10.5).
struct upper_triangle_t {};
struct lower_triangle_t {};

inline constexpr auto upper = upper_triangle_t{};
inline constexpr auto lower = lower_triangle_t{};

GCXX_NAMESPACE_MAIN_BLAS_END()

GCXX_NAMESPACE_MAIN_BLAS_DETAILS_BEGIN()

// The two accepted fill-mode tags (compile-time uplo).
template <class Tag>
GCXX_CONCEPT is_fill_mode_tag_v =
  std::is_same_v<Tag, gcxx::blas::upper_triangle_t> ||
  std::is_same_v<Tag, gcxx::blas::lower_triangle_t>;

// Tag -> backend fill enum in one place; other tags fail at the call site.
template <class Fill>
struct fill_mode {
  static_assert(gcxx::details_::is_always_false_v<Fill>,
                "BLAS fill-mode argument must be gcxx::blas::upper or "
                "gcxx::blas::lower");
};

template <>
struct fill_mode<gcxx::blas::upper_triangle_t> {
  static constexpr auto value = driver::deviceBlasFillModeUpper;
};

template <>
struct fill_mode<gcxx::blas::lower_triangle_t> {
  static constexpr auto value = driver::deviceBlasFillModeLower;
};

template <class Fill>
inline constexpr auto fill_mode_v = fill_mode<Fill>::value;

GCXX_NAMESPACE_MAIN_BLAS_DETAILS_END()

#endif
