// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_BLAS_OPERATIONS_SCALED_ACCESSOR_HPP_
#define GCXX_BLAS_OPERATIONS_SCALED_ACCESSOR_HPP_

#include <type_traits>

#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/memory/scalars/device_scalar_view.hpp>
#include <gcxx/runtime/memory/scalars/scalar.hpp>
#include <gcxx/runtime/memory/spans/mdspan/mdspan.hpp>

GCXX_NAMESPACE_MAIN_BLAS_DETAILS_BEGIN()

// Falls back to Reference when factor*ref is ill-formed (device scalars).
template <class ScalingFactor, class Reference, class = void>
struct scaled_reference {
  using type = Reference;
};

template <class ScalingFactor, class Reference>
struct scaled_reference<ScalingFactor, Reference,
                        std::void_t<decltype(std::declval<ScalingFactor>() *
                                             std::declval<Reference>())>> {
  using type =
    decltype(std::declval<ScalingFactor>() * std::declval<Reference>());
};

template <class ScalingFactor, class Reference>
GCXX_CONCEPT is_host_multiplicable_v =
  GCXX_REQUIRES_EXPR((ScalingFactor, Reference), ScalingFactor factor,
                     Reference ref)(factor * ref);

GCXX_NAMESPACE_MAIN_BLAS_DETAILS_END()

GCXX_NAMESPACE_MAIN_BLAS_BEGIN()

// P1673-style scaled(alpha,x) view; blas unwraps the factor at dispatch.
template <class ScalingFactor, class NestedAccessor>
struct scaled_accessor : public NestedAccessor {
  static_assert(std::is_object_v<typename NestedAccessor::element_type>,
                "NestedAccessor::element_type must be an object type");

  using offset_policy =
    scaled_accessor<ScalingFactor, typename NestedAccessor::offset_policy>;
  using element_type = typename NestedAccessor::element_type;
  using reference    = typename details_::scaled_reference<
       ScalingFactor, typename NestedAccessor::reference>::type;
  using data_handle_type = typename NestedAccessor::data_handle_type;

  constexpr scaled_accessor() noexcept = default;

  constexpr scaled_accessor(const ScalingFactor& s,
                            const NestedAccessor& a) noexcept
      : NestedAccessor(a), scaling_factor_(s) {}

  GCXX_NODISCARD constexpr reference access(data_handle_type p,
                                            std::size_t i) const {
    static_assert(
      details_::is_host_multiplicable_v<ScalingFactor,
                                        typename NestedAccessor::reference>,
      "element access on a scaled view whose factor is not host-multipliable "
      "(e.g. a device-resident scalar factor) is not available; consumers "
      "such as gcxx::blas resolve the factor at dispatch time instead");
    return scaling_factor_ * NestedAccessor::access(p, i);
  }

  GCXX_NODISCARD constexpr data_handle_type offset(
    data_handle_type p, std::size_t i) const noexcept {
    return NestedAccessor::offset(p, i);
  }

  GCXX_NODISCARD constexpr const ScalingFactor& scaling_factor()
    const noexcept {
    return scaling_factor_;
  }

  constexpr const NestedAccessor& nested_accessor() const noexcept {
    return *this;
  }

 private:
  ScalingFactor scaling_factor_{};
};

// Identity trait, mirroring is_restrict_accessor_v.
template <class>
constexpr inline bool is_scaled_accessor_v = false;

template <class ScalingFactor, class NestedAccessor>
constexpr inline bool
  is_scaled_accessor_v<scaled_accessor<ScalingFactor, NestedAccessor>> = true;

// Elements read as alpha*x_i; mapping/handle unchanged, alpha in accessor.
// Owning scalars are excluded: the factor is stored by value in a freely
// copied mdspan, so move-only owners must decay to a device_scalar_view via
// the dedicated scalar overloads below.
GCXX_TEMPLATE(class ScalingFactor, class T, class Extents, class Layout,
              class Accessor)
GCXX_REQUIRES(std::is_object_v<T>
                GCXX_AND !gcxx::details_::is_owning_scalar_v<ScalingFactor>)
GCXX_NODISCARD_MSG("returns a new view; the operand is not modified")
constexpr auto scaled(ScalingFactor alpha,
                      const gcxx::mdspan<T, Extents, Layout, Accessor>& x) {
  return gcxx::mdspan(
    x.data_handle(), x.mapping(),
    scaled_accessor<ScalingFactor, Accessor>{alpha, x.accessor()});
}

// Removes one scaled layer; identity for unscaled views.
template <class T, class Extents, class Layout, class ScalingFactor,
          class Nested>
GCXX_NODISCARD_MSG("returns a new view; the operand is not modified")
constexpr auto strip_scaled(
  const gcxx::mdspan<T, Extents, Layout,
                     scaled_accessor<ScalingFactor, Nested>>& x) {
  return gcxx::mdspan(x.data_handle(), x.mapping(),
                      x.accessor().nested_accessor());
}

GCXX_TEMPLATE(class T, class Extents, class Layout, class Accessor)
GCXX_REQUIRES(!is_scaled_accessor_v<Accessor>)
GCXX_NODISCARD_MSG("returns a new view; the operand is not modified")
constexpr auto strip_scaled(
  const gcxx::mdspan<T, Extents, Layout, Accessor>& x) {
  return gcxx::mdspan(x.data_handle(), x.mapping(), x.accessor());
}

// scaled() bridge: owning scalars decay to a copyable factor at the boundary
// because scaled_accessor stores its factor by value inside a freely copied
// mdspan. The mdspan does NOT keep the scalar alive — the caller must keep it
// alive for the lifetime of every BLAS call consuming the view.

// Device-accessible owner (device/pinned/managed) -> device_scalar_view
// factor; BLAS dispatch resolves it to device pointer mode.
GCXX_TEMPLATE(typename VT, typename... Properties, typename T, typename Extents,
              typename Layout, typename Accessor)
GCXX_REQUIRES(is_device_accessible<Properties...>)
GCXX_NODISCARD_MSG("returns a new view; the operand is not modified")
constexpr auto scaled(const gcxx::scalar<VT, Properties...>& alpha,
                      const gcxx::mdspan<T, Extents, Layout, Accessor>& x) {
  // Reuse the generic factor overload: device_scalar_view is not an owner,
  // so it takes the plain path.
  return scaled(device_scalar_view<VT>{alpha.data()}, x);
}

// Host-only owner -> resolved to a host value factor here (host storage is
// directly readable).
GCXX_TEMPLATE(typename VT, typename... Properties, typename T, typename Extents,
              typename Layout, typename Accessor)
GCXX_REQUIRES(!is_device_accessible<Properties...> GCXX_AND
                is_host_accessible<Properties...>)
GCXX_NODISCARD_MSG("returns a new view; the operand is not modified")
constexpr auto scaled(const gcxx::scalar<VT, Properties...>& alpha,
                      const gcxx::mdspan<T, Extents, Layout, Accessor>& x) {
  return scaled(alpha.value(), x);
}

// A temporary owner would dangle inside the copied accessor; pass the scalar
// by lvalue instead. (Plain template<> on purpose: this overload must not
// pair GCXX_TEMPLATE with GCXX_REQUIRES.)
template <typename VT, typename... Properties, typename T, typename Extents,
          typename Layout, typename Accessor>
GCXX_NODISCARD_MSG("returns a new view; the operand is not modified")
constexpr auto scaled(gcxx::scalar<VT, Properties...>&& alpha,
                      const gcxx::mdspan<T, Extents, Layout, Accessor>& x) =
  delete;

GCXX_NAMESPACE_MAIN_BLAS_END()

// Generic trait propagation only fits 1-param wrappers, hence these.
GCXX_NAMESPACE_MAIN_BEGIN()

template <class ScalingFactor, class NestedAccessor>
constexpr inline bool
  is_device_view_v<blas::scaled_accessor<ScalingFactor, NestedAccessor>> =
    gcxx::is_device_view_v<NestedAccessor>;

template <class ScalingFactor, class NestedAccessor>
constexpr inline bool
  is_host_view_v<blas::scaled_accessor<ScalingFactor, NestedAccessor>> =
    gcxx::is_host_view_v<NestedAccessor>;

GCXX_NAMESPACE_MAIN_END()

#endif
