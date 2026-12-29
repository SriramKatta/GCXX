// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once

#ifndef GCXX_RUNTIME_DETAILS_DEVICE_ENSURE_DEVICE_INL_
#define GCXX_RUNTIME_DETAILS_DEVICE_ENSURE_DEVICE_INL_

#include <gcxx/internal/prologue.hpp>


GCXX_NAMESPACE_MAIN_DETAILS_BEGIN()

// Constructor: takes a CUDA stream
GCXX_FH EnsureCurrentDevice::EnsureCurrentDevice(device_t new_dev)
    // Get current device
    : m_old_device(driver::deviceGet()), m_changed(false) {
  m_changed = (m_old_device != new_dev);
  driver::deviceSet(new_dev);
}

// Destructor: restore old device if changed
GCXX_FH EnsureCurrentDevice::~EnsureCurrentDevice() {
  if (m_changed) {
    gcxx::details_::runNoThrow([this] { driver::deviceSet(m_old_device); });
  }
}

GCXX_NAMESPACE_MAIN_DETAILS_END()


#endif