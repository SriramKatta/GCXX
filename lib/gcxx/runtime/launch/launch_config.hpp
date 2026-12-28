// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_LAUNCH_LAUNCH_CONFIG_HPP
#define GCXX_RUNTIME_LAUNCH_LAUNCH_CONFIG_HPP

#include <gcxx/internal/prologue.hpp>

#include <gcxx/runtime/stream/stream_view.hpp>
#include <gcxx/runtime_backend/backend_launch.hpp>

GCXX_NAMESPACE_MAIN_BEGIN()

class LaunchConfig {
 public:
  using deviceLaunchConfig_t = driver::deviceLaunchConfig_t;
  LaunchConfig(dim3 griddim = {1, 1, 1}, dim3 blockdim = {1, 1, 1},
               std::size_t smemBytes = 0,
               const StreamView& sv  = StreamView::Null())
      : config_{} {
    // Field assignment, not positional aggregate init: cudaLaunchConfig_st
    // grows fields across toolkit releases (e.g. 12.5+), and brace lists would
    // silently leave the new tail fields uninitialized.
    config_.gridDim          = griddim;
    config_.blockDim         = blockdim;
    config_.dynamicSmemBytes = smemBytes;
    config_.stream           = sv.getRawHandle();
    config_.numAttrs         = 0;
    config_.attrs            = nullptr;
  }

  void print() {}

  deviceLaunchConfig_t config_ = {};
};

GCXX_NAMESPACE_MAIN_END()


#endif