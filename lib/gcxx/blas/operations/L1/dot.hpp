// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_BLAS_OPERATIONS_L1_DOT_HPP_
#define GCXX_BLAS_OPERATIONS_L1_DOT_HPP_

#include <type_traits>

#include <gcxx/blas/datatypes/datatypes.hpp>
#include <gcxx/blas/error/blas_error.hpp>
#include <gcxx/blas/handle/blas_handle_view.hpp>
#include <gcxx/blas/handle/blas_pointer_mode_guard.hpp>
#include <gcxx/blas/operations/details/integer_interface.hpp>
#include <gcxx/blas/operations/details/op_inference.hpp>
#include <gcxx/blas/operations/details/scalar.hpp>
#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/details/type_traits.hpp>
#include <gcxx/runtime_backend/backend_blas.hpp>

GCXX_NAMESPACE_MAIN_BLAS_BEGIN()

// dot: returning forms sync the stream; the device-resident scalar form is
// async.
namespace blas_impl {

  // Shared host/device-mode core: device_mode selects the result write's
  // pointer mode; host mode additionally syncs so the caller's stack
  // result is observable on return.
  GCXX_TEMPLATE(class TX, class ExtentsX, class LayoutX, class AccessorX,
                class TY, class ExtentsY, class LayoutY, class AccessorY,
                class R = TX)
  GCXX_REQUIRES(ExtentsX::rank() == 1 GCXX_AND ExtentsY::rank() == 1)
  auto dot_core(BlasHandleView h,
                const gcxx::mdspan<TX, ExtentsX, LayoutX, AccessorX>& x,
                const gcxx::mdspan<TY, ExtentsY, LayoutY, AccessorY>& y,
                R* result, const bool device_mode) -> void {

    // local alias for easier refrence
    using XVt = TX;
    using YVt = TY;
    using XIt = typename ExtentsX::index_type;
    using YIt = typename ExtentsY::index_type;

    // static asserts to verify no funny business
    static_assert(gcxx::details_::all_same_v<XIt, YIt>,
                  "dot operands x, y must share the same mdspan index_type");

    static_assert(gcxx::blas::details_::is_supported_blas_index_v<XIt>,
                  "BLAS operands must use int32_t or int64_t as their "
                  "mdspan index_type");

    static_assert(gcxx::details_::all_same_v<R, XVt, YVt>,
                  "dot result value type must match the operands' element "
                  "type");

    static_assert(std::is_same_v<XVt, float> || std::is_same_v<XVt, double>,
                  "dot currently supports only float/double element types "
                  "(complex support is a TODO)");

    // Select device pointer mode for this call; the result is written to the
    // device pointer asynchronously.
    const details_::BlasPointerModeGuard guard{h, device_mode};

    // run-time device-memory probe (no-op unless checks are enabled)
    details_::validate_device_view(x, "x");
    details_::validate_device_view(y, "y");

    // extract problem dimensions
    const auto [len_x, inc_x] = details_::infer_blas_vector_view(x);
    const auto [len_y, inc_y] = details_::infer_blas_vector_view(y);

    // extent compatibility: the backend takes a single n for both vectors, so
    // mismatched extents would read y past its allocation
    if (len_x != len_y) {
      details_::throwBlasError(
        GCXX_BLAS_STATUS(INVALID_VALUE),
        /*msg*/ "dot requires x and y to have the same length");
    }

    driver::deviceBlasStatus_t status{};
    GCXX_BLAS_DISPATCH_INT64(
      status, XIt, DotEx, h.getRawHandle(), len_x, x.data_handle(),
      cuda_datatype_v<XVt>, inc_x, y.data_handle(), cuda_datatype_v<YVt>, inc_y,
      static_cast<void*>(result), cuda_datatype_v<R>, cuda_datatype_v<R>);

    if (status != driver::deviceBlasStatusSuccess) {
      details_::throwBlasError(status, /*msg*/ "dot failed");
    }
    // Host-mode results are consumed by the caller right after the
    // call; device-mode writes are read out asynchronously.
    if (!device_mode) {
      h.getStream().sync();
    }
  }
  GCXX_TEMPLATE(class TX, class ExtentsX, class LayoutX, class AccessorX,
                class TY, class ExtentsY, class LayoutY, class AccessorY,
                class R = TX)
  GCXX_REQUIRES(ExtentsX::rank() == 1 GCXX_AND ExtentsY::rank() == 1)
  auto sync_dot(BlasHandleView h,
                const gcxx::mdspan<TX, ExtentsX, LayoutX, AccessorX>& x,
                const gcxx::mdspan<TY, ExtentsY, LayoutY, AccessorY>& y,
                R* result) -> void {
    dot_core(h, x, y, result, /*device_mode*/ false);
  }

}  // namespace blas_impl

// Returning form: dot(h, x, y) -> x . y (synchronizes).
GCXX_TEMPLATE(class TX, class ExtentsX, class LayoutX, class AccessorX,
              class TY, class ExtentsY, class LayoutY, class AccessorY)
GCXX_REQUIRES(ExtentsX::rank() == 1 GCXX_AND ExtentsY::rank() == 1)
GCXX_NODISCARD_MSG("discarding the computed result wastes the whole operation")
auto dot(BlasHandleView h,
         const gcxx::mdspan<TX, ExtentsX, LayoutX, AccessorX>& x,
         const gcxx::mdspan<TY, ExtentsY, LayoutY, AccessorY>& y) -> TX {
  TX result{};
  blas_impl::sync_dot(h, x, y, &result);
  return result;
}

// Returning form with host-side accumulation (synchronizes): init + x . y.
GCXX_TEMPLATE(class TX, class ExtentsX, class LayoutX, class AccessorX,
              class TY, class ExtentsY, class LayoutY, class AccessorY,
              class R = TX)
GCXX_REQUIRES(ExtentsX::rank() == 1 GCXX_AND ExtentsY::rank() == 1)
GCXX_NODISCARD_MSG("discarding the computed result wastes the whole operation")
auto dot(BlasHandleView h,
         const gcxx::mdspan<TX, ExtentsX, LayoutX, AccessorX>& x,
         const gcxx::mdspan<TY, ExtentsY, LayoutY, AccessorY>& y, R init) -> R {
  R result{};
  blas_impl::sync_dot(h, x, y, &result);
  return init + result;
}

// Async form: writes the result to the device_scalar_view pointer (device
// mode).
GCXX_TEMPLATE(class TX, class ExtentsX, class LayoutX, class AccessorX,
              class TY, class ExtentsY, class LayoutY, class AccessorY,
              class R = TX)
GCXX_REQUIRES(ExtentsX::rank() == 1 GCXX_AND ExtentsY::rank() == 1)
auto dot(BlasHandleView h,
         const gcxx::mdspan<TX, ExtentsX, LayoutX, AccessorX>& x,
         const gcxx::mdspan<TY, ExtentsY, LayoutY, AccessorY>& y,
         gcxx::device_scalar_view<R> result) -> void {
  blas_impl::dot_core(h, x, y, const_cast<R*>(result.ptr),
                      /*device_mode*/ true);
}

// Async form into an owning device-accessible scalar (device mode). The
// scalar must outlive the call; read it via result.value() (which syncs the
// scalar's stream) once the write is expected to be done.
GCXX_TEMPLATE(class TX, class ExtentsX, class LayoutX, class AccessorX,
              class TY, class ExtentsY, class LayoutY, class AccessorY,
              class R = TX, class... Properties)
GCXX_REQUIRES(ExtentsX::rank() == 1 GCXX_AND ExtentsY::rank() ==
              1 GCXX_AND is_device_accessible<Properties...>)
auto dot(BlasHandleView h,
         const gcxx::mdspan<TX, ExtentsX, LayoutX, AccessorX>& x,
         const gcxx::mdspan<TY, ExtentsY, LayoutY, AccessorY>& y,
         gcxx::scalar<R, Properties...>& result) -> void {
  blas_impl::dot_core(h, x, y, result.data(), /*device_mode*/ true);
}

GCXX_NAMESPACE_MAIN_BLAS_END()

#endif
