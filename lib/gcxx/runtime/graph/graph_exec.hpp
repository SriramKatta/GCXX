// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_RUNTIME_GRAPH_GRAPH_EXEC_HPP_
#define GCXX_RUNTIME_GRAPH_GRAPH_EXEC_HPP_

#include <gcxx/internal/prologue.hpp>

#include <gcxx/runtime/graph/fwd.hpp>
#include <gcxx/runtime/graph/graph_exec_view.hpp>

GCXX_NAMESPACE_MAIN_BEGIN()

class GraphExec : public GraphExecView {
  GCXX_FH GraphExec(deviceGraphExec_t exec) noexcept : GraphExecView(exec) {}

 public:
  GCXX_FH auto destroy() -> void;

  GCXX_FH GraphExec() noexcept : GraphExecView() {}

  GCXX_FH explicit GraphExec(const GraphView& graph);

  GCXX_NODISCARD_MSG("returns a new object or handle that is lost if discarded")
  GCXX_FH static auto create(const GraphView& graph) -> GraphExec;

  GCXX_NODISCARD_MSG("returns a new object or handle that is lost if discarded")
  GCXX_FH static auto createFromRaw(deviceGraphExec_t exec) -> GraphExec;

  GCXX_FH ~GraphExec() noexcept;

  GraphExec(const GraphExec&)            = delete;
  GraphExec& operator=(const GraphExec&) = delete;

  GCXX_FH GraphExec(GraphExec&& other) noexcept;
  GCXX_FH auto operator=(GraphExec&& other) noexcept -> GraphExec&;

  GCXX_NODISCARD_MSG(
    "releases ownership; discarding the result leaks the resource")
  GCXX_FH auto release() noexcept -> GraphExecView;

  GCXX_FH auto update(const GraphView& graph) -> void;
};

GCXX_NAMESPACE_MAIN_END()

#include <gcxx/runtime/details/graph/graph_exec.inl>


#endif
