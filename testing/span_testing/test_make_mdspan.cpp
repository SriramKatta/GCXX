// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
// make_mdspan / make_device_mdspan. Device buffer cases are compile-time only;
// the runtime cases use host memory, so no GPU is needed.

#include "tests_common.hpp"

#include <array>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <gcxx/api.hpp>

namespace {

  template <class T>
  using dev_acc = gcxx::device_accessor<gcxx::default_accessor<T>>;
  template <class T>
  using host_acc = gcxx::host_accessor<gcxx::default_accessor<T>>;
  template <class T>
  using managed_acc = gcxx::managed_accessor<gcxx::default_accessor<T>>;

  template <class Buffer>
  using view_t = decltype(gcxx::make_mdspan(std::declval<Buffer>(), 2, 3));

  template <class, class = void>
  constexpr bool can_view = false;
  template <class S>
  constexpr bool can_view<S, std::void_t<view_t<S>>> = true;

  template <class, class = void>
  constexpr bool can_view_device = false;
  template <class S>
  constexpr bool can_view_device<
    S, std::void_t<decltype(gcxx::make_device_mdspan(std::declval<S>(), 2))>> =
    true;

  using device_buf = gcxx::device_buffer<double>;
  using uninit_buf = gcxx::uninit_device_buffer<double>;
  using host_buf   = gcxx::host_buffer<double>;
  using managed_buf =
    gcxx::buffer<double, gcxx::host_accessible, gcxx::device_accessible>;

  // Shape: int indices, rank from the argument count, layout_right.
  static_assert(
    std::is_same_v<view_t<device_buf&>,
                   gcxx::mdspan<double, gcxx::dextents<int, 2>,
                                gcxx::layout_right, dev_acc<double>>>);

  // The accessor follows the buffer's properties.
  static_assert(
    std::is_same_v<view_t<uninit_buf&>::accessor_type, dev_acc<double>>);
  static_assert(
    std::is_same_v<view_t<host_buf&>::accessor_type, host_acc<double>>);
  static_assert(
    std::is_same_v<view_t<managed_buf&>::accessor_type, managed_acc<double>>);

  // A const buffer gives a view of const elements.
  static_assert(
    std::is_same_v<view_t<const device_buf&>::element_type, const double>);

  // Chosen index type and layout.
  static_assert(std::is_same_v<decltype(gcxx::make_mdspan<std::int64_t>(
                                 std::declval<device_buf&>(), 2))::index_type,
                               std::int64_t>);
  static_assert(
    std::is_same_v<decltype(gcxx::make_mdspan<gcxx::layout_left>(
                     std::declval<device_buf&>(), 2, 3))::layout_type,
                   gcxx::layout_left>);

  // Temporaries dangle; spans and vectors declare no properties.
  static_assert(!can_view<device_buf>);
  static_assert(!can_view<std::vector<double>&>);
  static_assert(!can_view<gcxx::span<double>>);

  // The explicit device form takes spans, but no temporary owner and no
  // host-only buffer.
  static_assert(can_view_device<gcxx::span<double>>);
  static_assert(can_view_device<std::array<double, 4>&>);
  static_assert(!can_view_device<std::vector<double>>);
  static_assert(!can_view_device<host_buf&>);
  static_assert(!can_view_device<device_buf>);

  // Strided views are 1-D, layout_stride, with the buffer's accessor.
  static_assert(
    std::is_same_v<decltype(gcxx::make_mdspan(std::declval<device_buf&>(),
                                              gcxx::stride{2})),
                   gcxx::mdspan<double, gcxx::dextents<int, 1>,
                                gcxx::layout_stride, dev_acc<double>>>);
  static_assert(std::is_same_v<decltype(gcxx::make_mdspan<std::int64_t>(
                                 std::declval<host_buf&>(), 2,
                                 gcxx::stride{2}))::index_type,
                               std::int64_t>);

  // A named accessor: spans are accepted, buffers must declare the space.
  template <template <class> class Acc, class S, class = void>
  constexpr bool can_name = false;
  template <template <class> class Acc, class S>
  constexpr bool can_name<
    Acc, S,
    std::void_t<decltype(gcxx::make_mdspan<Acc>(std::declval<S>(), 2))>> = true;

  static_assert(can_name<gcxx::device_accessor, device_buf&>);
  static_assert(can_name<gcxx::device_accessor, gcxx::span<double>>);
  static_assert(can_name<gcxx::device_accessor, managed_buf&>);
  static_assert(can_name<gcxx::host_accessor, managed_buf&>);
  static_assert(can_name<gcxx::managed_accessor, managed_buf&>);
  static_assert(!can_name<gcxx::device_accessor, host_buf&>);
  static_assert(!can_name<gcxx::host_accessor, device_buf&>);
  static_assert(!can_name<gcxx::managed_accessor, device_buf&>);
  static_assert(!can_name<gcxx::device_accessor, device_buf>);
  static_assert(!can_name<gcxx::device_accessor, std::vector<double>>);
  static_assert(
    std::is_same_v<decltype(gcxx::make_mdspan<gcxx::device_accessor>(
                     std::declval<const device_buf&>(), 2))::accessor_type,
                   dev_acc<const double>>);

  TEST(MakeNamedAccessorMdspanTest, ViewsStridedStorage) {
    std::array<double, 7> storage{};
    auto view =
      gcxx::make_mdspan<gcxx::device_accessor>(storage, gcxx::stride{3});
    static_assert(
      std::is_same_v<decltype(view)::accessor_type, dev_acc<double>>);
    EXPECT_EQ(view.extent(0), 3);
    EXPECT_EQ(view.stride(0), 3);
  }

  host_buf make_host_buffer(std::size_t n) {
    return host_buf(gcxx::StreamView::Null(), host_mock_resource{}, n);
  }

  TEST(MakeStridedMdspanTest, DerivesLengthFromSize) {
    auto buf  = make_host_buffer(7);
    auto view = gcxx::make_mdspan(buf, gcxx::stride{3});
    EXPECT_EQ(view.data_handle(), buf.data());
    EXPECT_EQ(view.extent(0), 3);  // elements 0, 3 and 6
    EXPECT_EQ(view.stride(0), 3);
  }

  TEST(MakeStridedMdspanTest, TakesExplicitLength) {
    auto buf  = make_host_buffer(7);
    auto view = gcxx::make_mdspan(buf, 2, gcxx::stride{3});
    EXPECT_EQ(view.extent(0), 2);
    EXPECT_EQ(view.stride(0), 3);
  }

#ifndef NDEBUG
  TEST(MakeStridedMdspanDeathTest, RejectsBadStrideAndLength) {
    auto buf = make_host_buffer(7);
    EXPECT_DEATH((void)gcxx::make_mdspan(buf, gcxx::stride{0}),
                 "stride must be positive");
    EXPECT_DEATH((void)gcxx::make_mdspan(buf, 4, gcxx::stride{3}),
                 "exceeds the size");
    EXPECT_DEATH((void)gcxx::make_mdspan(buf, 2, 4), "exceed the size");
  }
#endif

  TEST(MakeDeviceMdspanTest, ViewsStorageWithGivenExtents) {
    std::array<double, 6> storage{};
    auto view = gcxx::make_device_mdspan(storage, 2, 3);
    EXPECT_EQ(view.data_handle(), storage.data());
    EXPECT_EQ(view.extent(0), 2);
    EXPECT_EQ(view.extent(1), 3);
    EXPECT_EQ(view.stride(0), 3);
  }

  TEST(MakeDeviceMdspanTest, AllowsViewSmallerThanStorage) {
    std::array<double, 6> storage{};
    auto view = gcxx::make_device_mdspan(storage, 2, 2);
    EXPECT_EQ(view.size(), 4U);
  }

}  // namespace
