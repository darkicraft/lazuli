#pragma once

/// @file
/// @brief Householder QR factorisation.

#include <lazuli/core/error.hpp>
#include <lazuli/core/expected.hpp>
#include <lazuli/core/options.hpp>
#include <lazuli/matrix/matrix.hpp>

namespace lazuli::detail::decomp {

/// The factors of `A = Q R`, with `Q` square and orthogonal and `R` upper triangular.
template <scalar T>
struct qr_result {
    matrix<T> q;
    matrix<T> r;
};

expected<qr_result<float>, error> qr(const matrix<float>& a, options settings = {});
expected<qr_result<double>, error> qr(const matrix<double>& a, options settings = {});

}  // namespace lazuli::detail::decomp
