#pragma once

/// @file
/// @brief Cholesky factorisation for symmetric positive-definite matrices.

#include <lazuli/core/error.hpp>
#include <lazuli/core/expected.hpp>
#include <lazuli/core/options.hpp>
#include <lazuli/matrix/matrix.hpp>

namespace lazuli::detail::linalg {

expected<matrix<float>, error> cholesky(const matrix<float>& a, options settings = {});
expected<matrix<double>, error> cholesky(const matrix<double>& a, options settings = {});

}  // namespace lazuli::detail::linalg
