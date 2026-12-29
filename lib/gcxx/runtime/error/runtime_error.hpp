// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_ERROR_RUNTIME_ERROR_HPP_
#define GCXX_RUNTIME_ERROR_RUNTIME_ERROR_HPP_

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime_backend/backend_error.hpp>
#include <gcxx/runtime_backend/backend_handles.hpp>

#if defined(GCXX_WITH_EXCEPTIONS)
#include <gcxx/runtime/error/runtime_exception.hpp>
#endif

GCXX_NAMESPACE_MAIN_DETAILS_BEGIN()

inline auto throwGPUError(driver::deviceError_t err, const char* msg) -> void {
#if defined(GCXX_WITH_EXCEPTIONS)
  throw gcxx::Exception(err, msg);
#else
  std::cerr << driver::make_message(err, msg) << "\n";
  std::abort();
#endif
}

// Runs a cleanup step from a destructor or another noexcept function. A failure
// is reported on stderr, because an exception here would call std::terminate.
// Without exceptions, the failing call has already aborted.
template <typename func_t>
inline auto runNoThrow(func_t&& func) noexcept -> void {
#if defined(GCXX_WITH_EXCEPTIONS)
  try {
    func();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "GCXX cleanup failed: %s\n", e.what());
  }
#else
  func();
#endif
}

inline auto throwOutOfRange(const char* msg) -> void {
#if defined(GCXX_WITH_EXCEPTIONS)
  throw std::out_of_range{msg};
#else
  std::cerr << "out of range: " << msg << "\n";
  std::abort();
#endif
}

GCXX_NODISCARD GCXX_FH auto nonFatalErrorQuery(driver::deviceError_t err)
  -> bool {
  switch (err) {
    case driver::deviceErrSuccess:
      return true;
    case driver::deviceErrNotReady:
      return false;
    default:
      details_::throwGPUError(err, /*msg=*/"Failed to query GPU Stream");
  }
  return false;
}

GCXX_NAMESPACE_MAIN_DETAILS_END()


#endif
