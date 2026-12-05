#pragma once

#include <lazuli/decomp/cholesky.hpp>
#include <lazuli/kernel/matmul.hpp>
#include <lazuli/matrix/view.hpp>

#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace lazuli::detail::decomp::impl {

template <scalar T>
[[nodiscard]] expected<matrix<T>, error> cholesky_impl(const matrix<T>& a, options settings) {
    if (a.rows() != a.cols()) {
        return unexpected{make_error(error_code::not_square, "Cholesky needs a square matrix")};
    }
    const std::size_t n = a.rows();

    // A product-based SPD matrix is symmetric only to rounding, so compare with a tolerance
    // scaled to the values involved instead of demanding bit equality.
    const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < row; ++column) {
            const T left = a(row, column);
            const T right = a(column, row);
            const T scale_value = std::max(std::abs(left), std::abs(right)) + T{1};
            if (std::abs(left - right) > tolerance * scale_value) {
                return unexpected{make_error(error_code::not_positive_definite,
                                             "Cholesky needs a symmetric matrix")};
            }
        }
    }

    matrix<T> work = a;
    for (std::size_t k = 0; k < n; k += panel_width) {
        const std::size_t end = std::min(k + panel_width, n);
        const std::size_t width = end - k;

        for (std::size_t column = 0; column < width; ++column) {
            T diagonal = work(k + column, k + column);
            for (std::size_t inner = 0; inner < column; ++inner) {
                diagonal -= work(k + column, k + inner) * work(k + column, k + inner);
            }
            if (diagonal <= T{}) {
                return unexpected{make_error(error_code::not_positive_definite,
                                             "matrix is not positive definite")};
            }
            const T root = std::sqrt(diagonal);
            work(k + column, k + column) = root;
            for (std::size_t row = column + 1; row < width; ++row) {
                T value = work(k + row, k + column);
                for (std::size_t inner = 0; inner < column; ++inner) {
                    value -= work(k + row, k + inner) * work(k + column, k + inner);
                }
                work(k + row, k + column) = value / root;
            }
        }

        if (end == n) {
            continue;
        }

        const std::size_t trailing = n - end;
        // Serial for the same reason as the LU panel solve: it is memory-bound, and threads
        // make it slower. The trailing update below is where the parallelism goes.
        const std::size_t stride = work.row_stride();
        for (std::size_t row = end; row < n; ++row) {
            T* target = work.data() + row * stride + k;
            for (std::size_t column = 0; column < width; ++column) {
                const T* diagonal_row = work.data() + (k + column) * stride + k;
                T value = target[column];
                for (std::size_t inner = 0; inner < column; ++inner) {
                    value -= target[inner] * diagonal_row[inner];
                }
                target[column] = value / diagonal_row[column];
            }
        }

        kernel::matmul_subtract(work.block(end, k, trailing, width),
                                work.block(end, k, trailing, width).transpose(),
                                work.block(end, end, trailing, trailing),
                                settings);
    }

    matrix<T> lower(n, n);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column <= row; ++column) {
            lower(row, column) = work(row, column);
        }
    }
    return lower;
}

}  // namespace lazuli::detail::decomp::impl
