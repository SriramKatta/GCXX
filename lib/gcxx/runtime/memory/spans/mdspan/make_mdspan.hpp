// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_MEMORY_SPANS_MDSPAN_MAKE_MDSPAN_HPP_
#define GCXX_RUNTIME_MEMORY_SPANS_MDSPAN_MAKE_MDSPAN_HPP_

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/details/type_traits.hpp>
#include <gcxx/runtime/memory/buffers/properties.hpp>
#include <gcxx/runtime/memory/spans/mdspan/mdspan.hpp>
#include <gcxx/runtime/memory/spans/span/span.hpp>

GCXX_NAMESPACE_MAIN_BEGIN()

// Step between neighbouring elements of a strided view. A distinct type, so
// that make_mdspan(buf, n, gcxx::stride{2}) cannot be read as an n x 2 matrix.
template <class Idx = int>
struct stride {
  static_assert(std::is_integral_v<Idx>, "stride requires an integral type");

  constexpr explicit stride(Idx step) : value(step) {}

  Idx value;
};

GCXX_NAMESPACE_MAIN_END()

GCXX_NAMESPACE_MAIN_DETAILS_BEGIN()

// Element type as seen through the argument, so a const buffer gives const T.
template <class SpanLike>
using viewed_element_t = std::remove_pointer_t<decltype(gcxx::details_::data(
  std::declval<std::remove_reference_t<SpanLike>&>()))>;

// Accessor matching the execution spaces in the buffer's properties.
template <class Buffer,
          class Base = gcxx::default_accessor<viewed_element_t<Buffer>>,
          class R    = remove_cvref_t<Buffer>>
using buffer_accessor_t = std::conditional_t<
  gcxx::is_host_accessible_v<R> && gcxx::is_device_accessible_v<R>,
  gcxx::managed_accessor<Base>,
  std::conditional_t<gcxx::is_device_accessible_v<R>,
                     gcxx::device_accessor<Base>, gcxx::host_accessor<Base>>>;

// A view must not outlive its storage: only lvalues and gcxx spans may be
// viewed.
template <class SpanLike>
constexpr inline bool is_viewable_storage_v =
  std::is_lvalue_reference_v<SpanLike> ||
  is_gcxx_span_specialization_v<SpanLike>;

// An lvalue span-like type whose properties pick the accessor. Memory resources
// declare properties too, but are not span-like.
template <class Buffer>
constexpr inline bool is_viewable_buffer_v =
  std::is_lvalue_reference_v<Buffer> && gcxx::is_span_like_v<Buffer> &&
  gcxx::contains_execution_space_property_v<remove_cvref_t<Buffer>>;

// Whether the caller may name Accessor for SpanLike. A type that declares
// execution spaces must cover what the accessor needs. A type that declares
// none, such as a span, is taken at the caller's word.
template <template <class> class Accessor, class SpanLike,
          class A = Accessor<gcxx::default_accessor<int>>,
          class R = remove_cvref_t<SpanLike>>
constexpr inline bool is_viewable_as_v =
  is_viewable_storage_v<SpanLike> &&
  gcxx::is_host_device_managed_accessor_v<A> &&
  (!gcxx::contains_execution_space_property_v<R> ||
   ((gcxx::is_host_accessible_v<R> || gcxx::is_device_accessor_v<A>) &&
    (gcxx::is_device_accessible_v<R> || gcxx::is_host_accessor_v<A>)));

template <template <class> class Accessor, class SpanLike>
using named_accessor_t =
  Accessor<gcxx::default_accessor<viewed_element_t<SpanLike>>>;

template <class Idx, class... Sizes>
GCXX_NODISCARD constexpr auto make_dextents(Sizes... sizes) {
  return gcxx::dextents<Idx, sizeof...(Sizes)>{static_cast<Idx>(sizes)...};
}

// Builds the view after checking that the extents fit in the storage.
template <class Accessor, class Layout, class SpanLike, class Extents>
GCXX_NODISCARD constexpr auto view_as_mdspan(SpanLike& storage,
                                             const Extents& exts) {
  const auto size = static_cast<std::size_t>(gcxx::details_::size(storage));
  std::size_t required = 1;
  for (std::size_t r = 0; r < Extents::rank(); ++r) {
    const auto extent = static_cast<std::size_t>(exts.extent(r));
    // Divide instead of multiplying so that the check cannot overflow. A
    // negative extent converts to a huge value and fails here too.
    GCXX_RUNTIME_EXPECT(extent == 0 || required <= size / extent,
                        "make_mdspan: extents exceed the size of the storage");
    required *= extent;
  }

  using element_t = typename Accessor::element_type;
  const typename Layout::template mapping<Extents> map(exts);
  return gcxx::mdspan<element_t, Extents, Layout, Accessor>(
    gcxx::details_::data(storage), map);
}

// 1-D layout_stride view of `count` elements. Does no bounds checking.
template <class Accessor, class Idx, class SpanLike>
GCXX_NODISCARD constexpr auto strided_view(SpanLike&& storage, Idx count,
                                           Idx step) {
  using element_t = typename Accessor::element_type;
  using extents_t = gcxx::extents<Idx, gcxx::dynamic_extent>;
  const gcxx::layout_stride::mapping<extents_t> map(extents_t{count},
                                                    std::array{step});
  return gcxx::mdspan<element_t, extents_t, gcxx::layout_stride, Accessor>(
    gcxx::details_::data(std::forward<SpanLike>(storage)), map);
}

// Reachable elements at stride >= 1: floor((size-1)/stride)+1, else 0.
template <class Idx, class SpanLike>
GCXX_NODISCARD constexpr auto strided_length(const SpanLike& storage,
                                             Idx stride) -> Idx {
  const Idx cap = static_cast<Idx>(gcxx::details_::size(storage));
  return (cap > Idx{0}) ? ((cap - Idx{1}) / stride) + Idx{1} : Idx{0};
}

// Strided view of `count` elements, after checking that they all fit.
template <class Accessor, class Idx, class SpanLike>
GCXX_NODISCARD constexpr auto view_as_strided_mdspan(SpanLike& storage,
                                                     Idx count, Idx step) {
  GCXX_RUNTIME_EXPECT(step > Idx{0}, "make_mdspan: stride must be positive");
  const auto size = static_cast<std::size_t>(gcxx::details_::size(storage));
  // Divide so that the check cannot overflow; a negative count fails too.
  GCXX_RUNTIME_EXPECT(
    count == Idx{0} ||
      (size > 0 && static_cast<std::size_t>(count) - 1 <=
                     (size - 1) / static_cast<std::size_t>(step)),
    "make_mdspan: strided view exceeds the size of the storage");
  return strided_view<Accessor, Idx>(storage, count, step);
}

// Strided view as long as the storage allows.
template <class Accessor, class Idx, class SpanLike>
GCXX_NODISCARD constexpr auto view_as_strided_mdspan(SpanLike& storage,
                                                     Idx step) {
  // Checked first because the length is derived by dividing by it.
  GCXX_RUNTIME_EXPECT(step > Idx{0}, "make_mdspan: stride must be positive");
  return strided_view<Accessor, Idx>(storage,
                                     strided_length<Idx>(storage, step), step);
}

GCXX_NAMESPACE_MAIN_DETAILS_END()

GCXX_NAMESPACE_MAIN_BEGIN()

// Contiguous view of a buffer: make_mdspan(buf, m, n). The accessor follows the
// buffer's properties and the layout defaults to layout_right.
GCXX_TEMPLATE(class Idx = int, class Buffer, class... Sizes)
GCXX_REQUIRES(
  std::is_integral_v<Idx> GCXX_AND details_::is_viewable_buffer_v<Buffer>
    GCXX_AND(sizeof...(Sizes) > 0) GCXX_AND(std::is_integral_v<Sizes>&&...))
GCXX_NODISCARD constexpr auto make_mdspan(Buffer&& storage, Sizes... sizes) {
  return details_::view_as_mdspan<details_::buffer_accessor_t<Buffer>,
                                  gcxx::layout_right>(
    storage, details_::make_dextents<Idx>(sizes...));
}

// Same, with a chosen layout: make_mdspan<gcxx::layout_left>(buf, m, n).
GCXX_TEMPLATE(class Layout, class Idx = int, class Buffer, class... Sizes)
GCXX_REQUIRES(!std::is_integral_v<Layout> GCXX_AND std::is_integral_v<Idx>
                GCXX_AND details_::is_viewable_buffer_v<Buffer>
                  GCXX_AND(sizeof...(Sizes) > 0)
                    GCXX_AND(std::is_integral_v<Sizes> && ...))
GCXX_NODISCARD constexpr auto make_mdspan(Buffer&& storage, Sizes... sizes) {
  return details_::view_as_mdspan<details_::buffer_accessor_t<Buffer>, Layout>(
    storage, details_::make_dextents<Idx>(sizes...));
}

// Same, keeping static extents: make_mdspan(buf, gcxx::extents<int, 2, 2>{}).
GCXX_TEMPLATE(class Layout = gcxx::layout_right, class Buffer, class Idx,
              std::size_t... Es)
GCXX_REQUIRES(details_::is_viewable_buffer_v<Buffer>)
GCXX_NODISCARD constexpr auto make_mdspan(
  Buffer&& storage, const gcxx::extents<Idx, Es...>& exts) {
  return details_::view_as_mdspan<details_::buffer_accessor_t<Buffer>, Layout>(
    storage, exts);
}

// Strided 1-D view, as long as the buffer allows: make_mdspan(buf,
// gcxx::stride{2}). The result uses layout_stride.
GCXX_TEMPLATE(class Idx = int, class Buffer, class Step)
GCXX_REQUIRES(
  std::is_integral_v<Idx> GCXX_AND details_::is_viewable_buffer_v<Buffer>)
GCXX_NODISCARD constexpr auto make_mdspan(Buffer&& storage,
                                          gcxx::stride<Step> step) {
  return details_::view_as_strided_mdspan<details_::buffer_accessor_t<Buffer>,
                                          Idx>(storage,
                                               static_cast<Idx>(step.value));
}

// Strided 1-D view with an explicit length: make_mdspan(buf, n,
// gcxx::stride{2}).
GCXX_TEMPLATE(class Idx = int, class Buffer, class Size, class Step)
GCXX_REQUIRES(std::is_integral_v<Idx> GCXX_AND std::is_integral_v<Size> GCXX_AND
                details_::is_viewable_buffer_v<Buffer>)
GCXX_NODISCARD constexpr auto make_mdspan(Buffer&& storage, Size count,
                                          gcxx::stride<Step> step) {
  return details_::view_as_strided_mdspan<details_::buffer_accessor_t<Buffer>,
                                          Idx>(storage, static_cast<Idx>(count),
                                               static_cast<Idx>(step.value));
}

// The overloads below name the accessor, as in
// make_mdspan<gcxx::device_accessor>(buf, n). A buffer must declare the memory
// space the accessor needs. Spans are accepted on the caller's word.
GCXX_TEMPLATE(template <class> class Accessor, class Idx = int, class SpanLike,
              class... Sizes)
GCXX_REQUIRES(std::is_integral_v<Idx> GCXX_AND gcxx::is_span_like_v<SpanLike>
                GCXX_AND details_::is_viewable_as_v<Accessor, SpanLike>
                  GCXX_AND(sizeof...(Sizes) > 0)
                    GCXX_AND(std::is_integral_v<Sizes>&&...))
GCXX_NODISCARD constexpr auto make_mdspan(SpanLike&& storage, Sizes... sizes) {
  return details_::view_as_mdspan<
    details_::named_accessor_t<Accessor, SpanLike>, gcxx::layout_right>(
    storage, details_::make_dextents<Idx>(sizes...));
}

GCXX_TEMPLATE(template <class> class Accessor, class Layout, class Idx = int,
              class SpanLike, class... Sizes)
GCXX_REQUIRES(!std::is_integral_v<Layout> GCXX_AND std::is_integral_v<Idx>
                GCXX_AND gcxx::is_span_like_v<SpanLike>
                  GCXX_AND details_::is_viewable_as_v<Accessor, SpanLike>
                    GCXX_AND(sizeof...(Sizes) > 0)
                      GCXX_AND(std::is_integral_v<Sizes> && ...))
GCXX_NODISCARD constexpr auto make_mdspan(SpanLike&& storage, Sizes... sizes) {
  return details_::view_as_mdspan<
    details_::named_accessor_t<Accessor, SpanLike>, Layout>(
    storage, details_::make_dextents<Idx>(sizes...));
}

GCXX_TEMPLATE(template <class> class Accessor,
              class Layout = gcxx::layout_right, class SpanLike, class Idx,
              std::size_t... Es)
GCXX_REQUIRES(gcxx::is_span_like_v<SpanLike> GCXX_AND
                details_::is_viewable_as_v<Accessor, SpanLike>)
GCXX_NODISCARD constexpr auto make_mdspan(
  SpanLike&& storage, const gcxx::extents<Idx, Es...>& exts) {
  return details_::view_as_mdspan<
    details_::named_accessor_t<Accessor, SpanLike>, Layout>(storage, exts);
}

GCXX_TEMPLATE(template <class> class Accessor, class Idx = int, class SpanLike,
              class Step)
GCXX_REQUIRES(std::is_integral_v<Idx> GCXX_AND gcxx::is_span_like_v<SpanLike>
                GCXX_AND details_::is_viewable_as_v<Accessor, SpanLike>)
GCXX_NODISCARD constexpr auto make_mdspan(SpanLike&& storage,
                                          gcxx::stride<Step> step) {
  return details_::view_as_strided_mdspan<
    details_::named_accessor_t<Accessor, SpanLike>, Idx>(
    storage, static_cast<Idx>(step.value));
}

GCXX_TEMPLATE(template <class> class Accessor, class Idx = int, class SpanLike,
              class Size, class Step)
GCXX_REQUIRES(std::is_integral_v<Idx> GCXX_AND std::is_integral_v<Size> GCXX_AND
                gcxx::is_span_like_v<SpanLike>
                  GCXX_AND details_::is_viewable_as_v<Accessor, SpanLike>)
GCXX_NODISCARD constexpr auto make_mdspan(SpanLike&& storage, Size count,
                                          gcxx::stride<Step> step) {
  return details_::view_as_strided_mdspan<
    details_::named_accessor_t<Accessor, SpanLike>, Idx>(
    storage, static_cast<Idx>(count), static_cast<Idx>(step.value));
}

// Shorthand for make_mdspan<gcxx::device_accessor>(storage, sizes...).
GCXX_TEMPLATE(class Idx = int, class SpanLike, class... Sizes)
GCXX_REQUIRES(
  std::is_integral_v<Idx> GCXX_AND gcxx::is_span_like_v<SpanLike> GCXX_AND
    details_::is_viewable_as_v<gcxx::device_accessor, SpanLike>
      GCXX_AND(sizeof...(Sizes) > 0) GCXX_AND(std::is_integral_v<Sizes>&&...))
GCXX_NODISCARD constexpr auto make_device_mdspan(SpanLike&& storage,
                                                 Sizes... sizes) {
  return make_mdspan<gcxx::device_accessor, Idx>(
    std::forward<SpanLike>(storage), sizes...);
}

GCXX_NAMESPACE_MAIN_END()

#endif
