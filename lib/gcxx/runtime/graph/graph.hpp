// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_API_RUNTIME_GRAPH_GRAPH_HPP_
#define GCXX_API_RUNTIME_GRAPH_GRAPH_HPP_

#include <gcxx/internal/prologue.hpp>

#include <gcxx/runtime/graph/fwd.hpp>
#include <gcxx/runtime/graph/graph_view.hpp>

GCXX_NAMESPACE_MAIN_BEGIN()

class Graph : public GraphView {
  GCXX_FH Graph(deviceGraph_t graph) noexcept : GraphView(graph) {}


 public:
  GCXX_FH auto destroy() -> void;
  GCXX_FH Graph(flags::graphCreate createFlag = flags::graphCreate::None);

  GCXX_NODISCARD_MSG("returns a new object or handle that is lost if discarded")
  GCXX_FH static auto create(
    flags::graphCreate createFlag = flags::graphCreate::None) -> Graph;


  GCXX_FH ~Graph() noexcept;

  Graph(const Graph&)            = delete;
  Graph& operator=(const Graph&) = delete;

  GCXX_FH Graph(Graph&& other) noexcept;
  GCXX_FH auto operator=(Graph&& other) noexcept -> Graph&;

  GCXX_NODISCARD_MSG(
    "releases ownership; discarding the result leaks the resource")
  GCXX_FH auto release() noexcept -> GraphView;

  GCXX_NODISCARD_MSG("returns a new object or handle that is lost if discarded")
  GCXX_FH static auto createFromRaw(deviceGraph_t graph) -> Graph;

  GCXX_NODISCARD_MSG("returns a new object or handle that is lost if discarded")
  GCXX_FH auto instantiate() const -> GraphExec;

  GCXX_NODISCARD_MSG("returns a new object or handle that is lost if discarded")
  GCXX_FH auto clone() const -> Graph;
};

GCXX_NAMESPACE_MAIN_END()

#include <gcxx/runtime/details/graph/graph.inl>


#endif
