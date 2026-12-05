#pragma once

#include <lazuli/decomp/qr.hpp>
#include <lazuli/matrix/view.hpp>

#include "common.hpp"
#include <cmath>
#include <cstddef>
#include <vector>

namespace lazuli::detail::decomp::impl {

template <scalar T>
[[nodiscard]] expected<qr_result<T>, error> qr_impl(const matrix<T>& a, options /*settings*/) {
    const std::size_t m = a.rows();
    const std::size_t n = a.cols();
    if (m < n) {
        return unexpected{make_error(error_code::dimension_mismatch,
                                     "QR needs at least as many rows as columns")};
    }

    matrix<T> work = a;
    std::vector<T> diagonal(n);
    std::vector<T> tau(n);

    for (std::size_t k = 0; k < n; ++k) {
        T square = T{};
        for (std::size_t row = k; row < m; ++row) {
            square += work(row, k) * work(row, k);
        }
        const T norm = std::sqrt(square);
        if (norm == T{}) {
            diagonal[k] = T{};
            tau[k] = T{};
            continue;
        }
        const T alpha = work(k, k) >= T{} ? -norm : norm;
        work(k, k) -= alpha;

        T squared = T{};
        for (std::size_t row = k; row < m; ++row) {
            squared += work(row, k) * work(row, k);
        }
        tau[k] = T{2} / squared;
        diagonal[k] = alpha;

        for (std::size_t column = k + 1; column < n; ++column) {
            T dot = T{};
            for (std::size_t row = k; row < m; ++row) {
                dot += work(row, k) * work(row, column);
            }
            dot *= tau[k];
            for (std::size_t row = k; row < m; ++row) {
                work(row, column) -= dot * work(row, k);
            }
        }
    }

    qr_result<T> result;
    result.r = matrix<T>(m, n);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t column = row; column < n; ++column) {
            result.r(row, column) = row == column ? diagonal[row] : work(row, column);
        }
    }

    result.q = matrix<T>(m, m);
    for (std::size_t index = 0; index < m; ++index) {
        result.q(index, index) = T{1};
    }
    for (std::size_t step = n; step > 0; --step) {
        const std::size_t k = step - 1;
        if (tau[k] == T{}) {
            continue;
        }
        for (std::size_t column = 0; column < m; ++column) {
            T dot = T{};
            for (std::size_t row = k; row < m; ++row) {
                dot += work(row, k) * result.q(row, column);
            }
            dot *= tau[k];
            for (std::size_t row = k; row < m; ++row) {
                result.q(row, column) -= dot * work(row, k);
            }
        }
    }
    return result;
}

}  // namespace lazuli::detail::decomp::impl
