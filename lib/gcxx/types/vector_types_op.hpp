// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Sriram Katta
#pragma once
#ifndef GCXX_TYPES_VECTOR_TYPES_OP_HPP
#define GCXX_TYPES_VECTOR_TYPES_OP_HPP

#include <gcxx/functional/functional.hpp>
#include <gcxx/internal/prologue.hpp>
#include <gcxx/runtime/details/type_traits.hpp>
#include <gcxx/types/vector_types.hpp>
#include <type_traits>
#include <utility>


GCXX_NAMESPACE_MAIN_DETAILS_BEGIN()

// LHS and RHS are unrelated template parameters — an operation is vectorized
// when EITHER operand is a vector — so the two sides are not equivalent.

template <typename... VECTYs>
GCXX_CONCEPT at_least_one_vec_type_v = (is_vectype_v<VECTYs> || ...);

template <typename LHS, typename RHS>
using vector_operand_t = std::conditional_t<is_vectype_v<LHS>, LHS, RHS>;

// Element type of an operand: value_type for vectors, the type itself for
// scalars.
template <typename T, bool = is_vectype_v<T>>
struct operand_element {
  using type = T;
};

template <typename T>
struct operand_element<T, true> {
  using type = typename vec_traits<T>::value_type;
};

template <typename T>
using operand_element_t = typename operand_element<T>::type;

// Type the component-wise arithmetic is carried out in.
template <typename LHS, typename RHS>
using common_element_t =
  std::common_type_t<operand_element_t<LHS>, operand_element_t<RHS>>;

namespace impl {
  // Indexed component accessor
  GCXX_TEMPLATE(int I, typename V)
  GCXX_REQUIRES(is_vectype_v<remove_cvref_t<V>>)
  GCXX_NODISCARD GCXX_FHDC auto& vec_comp(V& v) {
    if constexpr (I == 0) {
      return v.x;
    } else if constexpr (I == 1) {
      return v.y;
    } else if constexpr (I == 2) {
      return v.z;
    } else if constexpr (I == 3) {
      return v.w;
    } else {
      static_assert(is_always_false_v<V>,
                    "vector types have at most four components");
    }
  }

  // Scalar overload
  GCXX_TEMPLATE(int I, typename S)
  GCXX_REQUIRES(!is_vectype_v<S>)
  GCXX_NODISCARD GCXX_FHDC S vec_comp(S scalar) {
    return scalar;
  }

  template <typename A, typename B, typename Op, std::size_t... Is>
  GCXX_NODISCARD GCXX_FHDC auto vec_apply(const A& a, const B& b, Op op,
                                          std::index_sequence<Is...>) {
    vector_operand_t<A, B> result{};
    ((vec_comp<Is>(result) = op(vec_comp<Is>(a), vec_comp<Is>(b))), ...);
    return result;
  }

  // A must be the vector operand (it receives the writes).
  template <typename A, typename B, typename Op, std::size_t... Is>
  GCXX_FHDC A& vec_apply_inplace(A& a, const B& b, Op op,
                                 std::index_sequence<Is...>) {
    ((vec_comp<Is>(a) = op(vec_comp<Is>(a), vec_comp<Is>(b))), ...);
    return a;
  }

  template <typename LHS, typename RHS, typename Op>
  GCXX_NODISCARD GCXX_FHDC auto apply_binary_dispatch(const LHS& lhs,
                                                      const RHS& rhs, Op op) {
    constexpr bool lhs_is_vec = is_vectype_v<LHS>;
    constexpr bool rhs_is_vec = is_vectype_v<RHS>;

    static_assert(lhs_is_vec || rhs_is_vec,
                  "vector operators requires at least one vector operand");

    if constexpr (lhs_is_vec && rhs_is_vec) {
      static_assert(vec_traits<LHS>::size == vec_traits<RHS>::size,
                    "vector operators require matching component counts");
    }

    using traits = vec_traits<vector_operand_t<LHS, RHS>>;

    using result_t  = typename traits::value_type;
    using base_t    = common_element_t<LHS, RHS>;
    constexpr int N = traits::size;

    auto op_base = [&](const auto& a_comp, const auto& b_comp) -> result_t {
      return static_cast<result_t>(
        op(static_cast<base_t>(a_comp), static_cast<base_t>(b_comp)));
    };

    if constexpr (!lhs_is_vec) {
      const base_t s_lhs = static_cast<base_t>(lhs);
      return vec_apply(s_lhs, rhs, op_base, std::make_index_sequence<N>{});
    } else if constexpr (!rhs_is_vec) {
      const base_t s_rhs = static_cast<base_t>(rhs);
      return vec_apply(lhs, s_rhs, op_base, std::make_index_sequence<N>{});
    } else {
      return vec_apply(lhs, rhs, op_base, std::make_index_sequence<N>{});
    }
  }

  template <typename LHS, typename RHS, typename Op>
  GCXX_FHDC LHS& apply_inplace_dispatch(LHS& lhs, const RHS& rhs, Op op) {
    constexpr bool lhs_is_vec = is_vectype_v<LHS>;

    static_assert(lhs_is_vec,
                  "inplace vector operators requires lhs to be vector");

    // A vector rhs must match lhs's component count
    if constexpr (is_vectype_v<RHS>) {
      static_assert(vec_traits<LHS>::size == vec_traits<RHS>::size,
                    "inplace operators require matching component counts");
    }

    using traits = vec_traits<LHS>;

    using result_t = typename traits::value_type;
    using base_t   = common_element_t<LHS, RHS>;

    constexpr int N = traits::size;

    auto op_base = [&](const auto& a_comp, const auto& b_comp) -> result_t {
      // Mirrors apply_binary_dispatch: all widening/narrowing is explicit and
      // localized to the op boundary.
      return static_cast<result_t>(
        op(static_cast<base_t>(a_comp), static_cast<base_t>(b_comp)));
    };

    // A scalar rhs must be materialized exactly once (e.g. v += v.x) to prevent
    // suprise results
    if constexpr (!is_vectype_v<RHS>) {
      const base_t s_rhs = static_cast<base_t>(rhs);
      return vec_apply_inplace(lhs, s_rhs, op_base,
                               std::make_index_sequence<N>{});
    } else {
      return vec_apply_inplace(lhs, rhs, op_base,
                               std::make_index_sequence<N>{});
    }
  }

}  // namespace impl

GCXX_NAMESPACE_MAIN_DETAILS_END()

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::at_least_one_vec_type_v<LHS, RHS>)
GCXX_NODISCARD GCXX_FHDC auto operator+(const LHS& lhs, const RHS& rhs)
  -> gcxx::details_::vector_operand_t<LHS, RHS> {
  using gcxx::details_::impl::apply_binary_dispatch;
  return apply_binary_dispatch(lhs, rhs, gcxx::plus{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::at_least_one_vec_type_v<LHS, RHS>)
GCXX_NODISCARD GCXX_FHDC auto operator-(const LHS& lhs, const RHS& rhs)
  -> gcxx::details_::vector_operand_t<LHS, RHS> {
  using gcxx::details_::impl::apply_binary_dispatch;
  return apply_binary_dispatch(lhs, rhs, gcxx::minus{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::at_least_one_vec_type_v<LHS, RHS>)
GCXX_NODISCARD GCXX_FHDC auto operator*(const LHS& lhs, const RHS& rhs)
  -> gcxx::details_::vector_operand_t<LHS, RHS> {
  using gcxx::details_::impl::apply_binary_dispatch;
  return apply_binary_dispatch(lhs, rhs, gcxx::multiplies{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::at_least_one_vec_type_v<LHS, RHS>)
GCXX_NODISCARD GCXX_FHDC auto operator/(const LHS& lhs, const RHS& rhs)
  -> gcxx::details_::vector_operand_t<LHS, RHS> {
  using gcxx::details_::impl::apply_binary_dispatch;
  return apply_binary_dispatch(lhs, rhs, gcxx::divides{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::at_least_one_vec_type_v<LHS, RHS>)
GCXX_NODISCARD GCXX_FHDC auto operator%(const LHS& lhs, const RHS& rhs)
  -> gcxx::details_::vector_operand_t<LHS, RHS> {
  // Remainder is an integral-only
  using elem_t = gcxx::details_::common_element_t<LHS, RHS>;
  static_assert(std::is_integral_v<elem_t>,
                "vector operator% only supports integral element types");
  using gcxx::details_::impl::apply_binary_dispatch;
  return apply_binary_dispatch(lhs, rhs, gcxx::modulus{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::is_vectype_v<LHS>)
GCXX_FHDC auto operator+=(LHS& lhs, const RHS& rhs) -> LHS& {
  using gcxx::details_::impl::apply_inplace_dispatch;
  return apply_inplace_dispatch(lhs, rhs, gcxx::plus{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::is_vectype_v<LHS>)
GCXX_FHDC auto operator-=(LHS& lhs, const RHS& rhs) -> LHS& {
  using gcxx::details_::impl::apply_inplace_dispatch;
  return apply_inplace_dispatch(lhs, rhs, gcxx::minus{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::is_vectype_v<LHS>)
GCXX_FHDC auto operator/=(LHS& lhs, const RHS& rhs) -> LHS& {

  using gcxx::details_::impl::apply_inplace_dispatch;
  return apply_inplace_dispatch(lhs, rhs, gcxx::divides{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::is_vectype_v<LHS>)
GCXX_FHDC auto operator*=(LHS& lhs, const RHS& rhs) -> LHS& {
  using gcxx::details_::impl::apply_inplace_dispatch;
  return apply_inplace_dispatch(lhs, rhs, gcxx::multiplies{});
}

GCXX_TEMPLATE(typename LHS, typename RHS)
GCXX_REQUIRES(gcxx::details_::is_vectype_v<LHS>)
GCXX_FHDC auto operator%=(LHS& lhs, const RHS& rhs) -> LHS& {
  // Remainder is an integral-only
  using elem_t = gcxx::details_::common_element_t<LHS, RHS>;
  static_assert(std::is_integral_v<elem_t>,
                "vector operator%= only supports integral element types");
  using gcxx::details_::impl::apply_inplace_dispatch;
  return apply_inplace_dispatch(lhs, rhs, gcxx::modulus{});
}

// TODO: Use expression templates to avoid temporaries (CppCon 2019 talk).


#endif