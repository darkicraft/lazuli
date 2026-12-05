#pragma once

#include <lazuli/decomp/lu.hpp>
#include <lazuli/matrix/vector.hpp>

#include "lu_impl.hpp"
#include <cstddef>

namespace lazuli::detail::decomp::impl {

template <scalar T>
[[nodiscard]] expected<vector<T>, error> solve_impl(const matrix<T>& a,
                                                    const vector<T>& b,
                                                    options settings) {
    if (b.size() != a.rows()) {
        return unexpected{
            make_error(error_code::dimension_mismatch, "right-hand side has the wrong length")};
    }
    auto factors = lu_impl(a, settings);
    if (!factors) {
        return unexpected{factors.error()};
    }

    matrix<T> rhs(b.size(), 1);
    for (std::size_t row = 0; row < b.size(); ++row) {
        rhs(row, 0) = b[row];
    }
    const matrix<T> solution = substitute(*factors, rhs);

    vector<T> result(b.size());
    for (std::size_t row = 0; row < b.size(); ++row) {
        result[row] = solution(row, 0);
    }
    return result;
}

template <scalar T>
[[nodiscard]] expected<matrix<T>, error> inverse_impl(const matrix<T>& a, options settings) {
    if (a.rows() != a.cols()) {
        return unexpected{make_error(error_code::not_square, "inverse needs a square matrix")};
    }
    auto factors = lu_impl(a, settings);
    if (!factors) {
        return unexpected{factors.error()};
    }

    const std::size_t n = a.rows();
    matrix<T> identity(n, n);
    for (std::size_t index = 0; index < n; ++index) {
        identity(index, index) = T{1};
    }
    return substitute(*factors, identity);
}

template <scalar T>
[[nodiscard]] T det_impl(const matrix<T>& a) {
    if (a.rows() != a.cols()) {
        fail_dimension_mismatch("det needs a square matrix");
    }
    auto factors = lu_impl<T>(a, options{});
    if (!factors) {
        return T{};
    }
    T value = (factors->swaps % 2 == 0) ? T{1} : T{-1};
    for (std::size_t index = 0; index < a.rows(); ++index) {
        value *= factors->u(index, index);
    }
    return value;
}

}  // namespace lazuli::detail::decomp::impl
