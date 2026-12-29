// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_DETAILS_EVENT_EVENT_VIEW_INL_
#define GCXX_RUNTIME_DETAILS_EVENT_EVENT_VIEW_INL_

#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/flags/event_flags.hpp>

#include <gcxx/runtime/event/event_view.hpp>

#include <utility>

GCXX_NAMESPACE_MAIN_BEGIN()

constexpr EventView::EventView(deviceEvent_t rawEvent) noexcept
    : m_event(rawEvent) {}

constexpr EventView::EventView(const EventView& eventRef) noexcept
    : m_event(eventRef.getRawHandle()) {}

GCXX_FHC
auto EventView::getRawHandle() const noexcept -> deviceEvent_t {
  return m_event;
}

constexpr EventView::operator bool() const noexcept {
  return m_event != driver::INVALID_EVENT;
}

constexpr auto EventView::operator=(const EventView& eventRef) noexcept
  -> EventView& {
  m_event = eventRef.getRawHandle();
  return *this;
}

GCXX_NODISCARD constexpr auto operator==(const EventView& lhs,
                          const EventView& rhs) noexcept -> bool {
  return lhs.m_event == rhs.m_event;
}

GCXX_NODISCARD constexpr auto operator!=(const EventView& lhs,
                          const EventView& rhs) noexcept -> bool {
  return !(lhs == rhs);
}

GCXX_FH auto EventView::hasOccurred() const -> bool {
  const auto err = driver::eventQueryNoThrow(m_event);
  return details_::nonFatalErrorQuery(err);
}

// recordInStream(...) is defined in details/stream/stream_view.inl

GCXX_FH auto EventView::sync() const -> void {
  driver::eventSynchronize(m_event);
}

template <typename DurationT>
GCXX_FH auto EventView::elapsedTimeSince(const EventView& startEvent) const
  -> DurationT {
  this->sync();
  const auto ms =
    driver::eventElapsedTime(startEvent.getRawHandle(), getRawHandle());
  return ConvertDuration<DurationT>(ms);
}

template <typename DurationT>
GCXX_FH auto EventView::elapsedTimeBetween(
  const EventView& startEvent, const EventView& endEvent) -> DurationT {
  return endEvent.elapsedTimeSince<DurationT>(startEvent);
}

GCXX_NAMESPACE_MAIN_END()


#endif
