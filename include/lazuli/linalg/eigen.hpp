#pragma once

/// @file
/// @brief Eigenvalues of a symmetric matrix.

#include <lazuli/core/error.hpp>
#include <lazuli/core/expected.hpp>
#include <lazuli/matrix/matrix.hpp>
#include <lazuli/matrix/vector.hpp>

namespace lazuli::detail::linalg {

/// Eigenvalues of a symmetric matrix, ascending. Jacobi rotations, so this is O(n^3) per sweep
/// and meant for modest sizes.
expected<vector<float>, error> eigenvalues(const matrix<float>& a);
expected<vector<double>, error> eigenvalues(const matrix<double>& a);

}  // namespace lazuli::detail::linalg
