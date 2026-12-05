#pragma once

/// @file
/// @brief Shared numeric helpers for the linear algebra tests.

#include <lazuli/lazuli.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lazuli::bench::naive {

void matmul(const lazuli::detail::matrix_view<const double>& a,
            const lazuli::detail::matrix_view<const double>& b,
            lazuli::detail::matrix_view<double> out);

}  // namespace lazuli::bench::naive

namespace lazuli::test {

[[nodiscard]] inline lazuli::matrix<double> naive_product(const lazuli::matrix<double>& left,
                                                          const lazuli::matrix<double>& right) {
    lazuli::matrix<double> product(left.rows(), right.cols());
    lazuli::bench::naive::matmul(left, right, product);
    return product;
}

[[nodiscard]] inline double max_abs_difference(const lazuli::matrix<double>& left,
                                               const lazuli::matrix<double>& right) {
    REQUIRE(left.rows() == right.rows());
    REQUIRE(left.cols() == right.cols());
    double worst = 0.0;
    for (std::size_t row = 0; row < left.rows(); ++row) {
        for (std::size_t column = 0; column < left.cols(); ++column) {
            worst = std::max(worst, std::abs(left(row, column) - right(row, column)));
        }
    }
    return worst;
}

[[nodiscard]] inline double solve_residual(const lazuli::matrix<double>& a,
                                           const lazuli::vector<double>& x,
                                           const lazuli::vector<double>& b) {
    double worst = 0.0;
    for (std::size_t row = 0; row < a.rows(); ++row) {
        double sum = 0.0;
        for (std::size_t column = 0; column < a.cols(); ++column) {
            sum += a(row, column) * x[column];
        }
        worst = std::max(worst, std::abs(sum - b[row]));
    }
    return worst;
}

/// The permutation matrix implied by the factorisation's pivot list.
[[nodiscard]] inline lazuli::matrix<double> permutation_of(
    const lazuli::lu_result<double>& factors) {
    const std::size_t n = factors.pivots.size();
    lazuli::matrix<double> permutation(n, n);
    for (std::size_t row = 0; row < n; ++row) {
        permutation(row, factors.pivots[row]) = 1.0;
    }
    return permutation;
}

[[nodiscard]] inline lazuli::matrix<double> identity(std::size_t n) {
    lazuli::matrix<double> result(n, n);
    for (std::size_t index = 0; index < n; ++index) {
        result(index, index) = 1.0;
    }
    return result;
}

[[nodiscard]] inline bool is_upper_triangular(const lazuli::matrix<double>& matrix,
                                              double tolerance) {
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = 0; column < row && column < matrix.cols(); ++column) {
            if (std::abs(matrix(row, column)) > tolerance) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace lazuli::test
