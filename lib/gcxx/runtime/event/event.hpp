// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_EVENT_EVENT_HPP_
#define GCXX_RUNTIME_EVENT_EVENT_HPP_

#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/event/event_view.hpp>
#include <gcxx/runtime/flags/event_flags.hpp>

GCXX_NAMESPACE_MAIN_BEGIN()

class Event : public EventView {

 public:
  GCXX_FH auto destroy() -> void;
  GCXX_FH Event(flags::eventCreate createFlag = flags::eventCreate::None);

  GCXX_FH ~Event();

  Event(const Event&) = delete;

  Event& operator=(const Event&) = delete;

  GCXX_FH Event(Event&& other) noexcept;

  GCXX_FH auto operator=(Event&& other) noexcept -> Event&;

  GCXX_NODISCARD_MSG(
    "releases ownership; discarding the result leaks the resource")
  GCXX_FH auto release() noexcept -> EventView;
};

GCXX_NAMESPACE_MAIN_END()

#include <gcxx/runtime/details/event/event.inl>

#endif
