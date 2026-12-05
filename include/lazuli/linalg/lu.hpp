#pragma once

/// @file
/// @brief LU factorisation and the operations derived from it.
///
/// Everything returns `expected` rather than throwing. The public throwing facade is a
/// header-only layer in `lazuli/facade.hpp`; keeping `throw` out of this header means it stays
/// usable with exceptions disabled.

#include <lazuli/core/error.hpp>
#include <lazuli/core/expected.hpp>
#include <lazuli/core/options.hpp>
#include <lazuli/matrix/matrix.hpp>
#include <lazuli/matrix/vector.hpp>
#include <lazuli/matrix/view.hpp>

#include <cstddef>
#include <vector>

namespace lazuli::detail::linalg {

/// The factors of `P A = L U`.
template <scalar T>
struct lu_result {
    matrix<T> l;
    matrix<T> u;
    /// Row permutation: row `i` of `P A` is row `pivots[i]` of `A`.
    std::vector<std::size_t> pivots;
    /// Number of row interchanges, whose parity is the sign of the determinant.
    std::size_t swaps = 0;
};

expected<lu_result<float>, error> lu(const matrix<float>& a, options settings = {});
expected<lu_result<double>, error> lu(const matrix<double>& a, options settings = {});

/// Factors a square matrix in place, overwriting it with `L` below the diagonal and `U` on and
/// above it. Returns the row permutation.
expected<std::vector<std::size_t>, error> lu_in_place(matrix_view<float> work,
                                                      options settings = {});
expected<std::vector<std::size_t>, error> lu_in_place(matrix_view<double> work,
                                                      options settings = {});

expected<vector<float>, error> solve(const matrix<float>& a,
                                     const vector<float>& b,
                                     options settings = {});
expected<vector<double>, error> solve(const matrix<double>& a,
                                      const vector<double>& b,
                                      options settings = {});

float det(const matrix<float>& a);
double det(const matrix<double>& a);

expected<matrix<float>, error> inverse(const matrix<float>& a, options settings = {});
expected<matrix<double>, error> inverse(const matrix<double>& a, options settings = {});

}  // namespace lazuli::detail::linalg
