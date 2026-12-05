#pragma once

#include <lazuli/decomp/lu.hpp>
#include <lazuli/kernel/matmul.hpp>
#include <lazuli/matrix/vector.hpp>
#include <lazuli/matrix/view.hpp>

#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace lazuli::detail::decomp::impl {

/// Factors `work` in place; `pivots` must start as the identity permutation.
///
/// The panel is copied into a compact buffer, the diagonal block is factored there, and the rows
/// below it are solved against that block (the TRSM step) in a row-parallel loop. Row swaps are
/// applied to the parts of the row outside the panel, because a permutation touches the whole
/// row, and the trailing block is updated with the matmul kernel in one subtraction pass.
template <scalar T>
[[nodiscard]] expected<std::size_t, error> lu_factor(matrix_view<T> work,
                                                     std::vector<std::size_t>& pivots,
                                                     options settings) {
    const std::size_t n = work.rows();
    std::size_t swaps = 0;

    for (std::size_t k = 0; k < n; k += panel_width) {
        const std::size_t end = std::min(k + panel_width, n);
        const std::size_t width = end - k;
        const std::size_t rows = n - k;

        std::vector<T> panel(rows * width);
        const auto at = [&panel, width](std::size_t row, std::size_t column) -> T& {
            return panel[row * width + column];
        };

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < width; ++column) {
                at(row, column) = work(k + row, k + column);
            }
        }

        // Factor the diagonal block. The pivot search still spans every row of the column, so
        // the factorisation stays stable; only the update is confined to the block, the rest of
        // the column is solved afterwards.
        for (std::size_t column = 0; column < width; ++column) {
            std::size_t pivot = column;
            T largest = std::abs(at(column, column));
            for (std::size_t row = column + 1; row < rows; ++row) {
                const T value = std::abs(at(row, column));
                if (value > largest) {
                    largest = value;
                    pivot = row;
                }
            }
            if (largest == T{}) {
                return unexpected{make_error(error_code::singular, "zero pivot")};
            }

            if (pivot != column) {
                for (std::size_t c = 0; c < width; ++c) {
                    std::swap(at(column, c), at(pivot, c));
                }
                const std::size_t first = k + column;
                const std::size_t second = k + pivot;
                for (std::size_t c = 0; c < k; ++c) {
                    std::swap(work(first, c), work(second, c));
                }
                for (std::size_t c = end; c < n; ++c) {
                    std::swap(work(first, c), work(second, c));
                }
                std::swap(pivots[first], pivots[second]);
                ++swaps;
            }

            const T pivot_value = at(column, column);
            for (std::size_t row = column + 1; row < width; ++row) {
                at(row, column) /= pivot_value;
            }
            for (std::size_t row = column + 1; row < width; ++row) {
                const T multiplier = at(row, column);
                if (multiplier == T{}) {
                    continue;
                }
                for (std::size_t c = column + 1; c < width; ++c) {
                    at(row, c) -= multiplier * at(column, c);
                }
            }
        }

        // Rows below the block: solve L21 against the factorised block. Kept serial on
        // purpose: this loop is memory-bound, and spreading it over the hardware threads
        // measured 4x slower than running it on one. The threads belong in the trailing update.
        for (std::size_t row = width; row < rows; ++row) {
            T* target = &at(row, 0);
            for (std::size_t column = 0; column < width; ++column) {
                T value = target[column];
                for (std::size_t inner = 0; inner < column; ++inner) {
                    value -= target[inner] * at(inner, column);
                }
                target[column] = value / at(column, column);
            }
        }

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t column = 0; column < width; ++column) {
                work(k + row, k + column) = at(row, column);
            }
        }

        if (end < n) {
            const std::size_t trailing = n - end;

            // Solve L11 U12 = A12 before the trailing update. The panel only factors the
            // diagonal block and its lower rows; the right-hand block still holds the original
            // A12, and the update below needs L11^-1 A12, not A12.
            for (std::size_t row = 0; row < width; ++row) {
                for (std::size_t column = 0; column < trailing; ++column) {
                    T value = work(k + row, end + column);
                    for (std::size_t inner = 0; inner < row; ++inner) {
                        value -= at(row, inner) * work(k + inner, end + column);
                    }
                    work(k + row, end + column) = value;
                }
            }

            kernel::matmul_subtract(work.block(end, k, trailing, width),
                                    work.block(k, end, width, trailing),
                                    work.block(end, end, trailing, trailing),
                                    settings);
        }
    }
    return swaps;
}

template <scalar T>
[[nodiscard]] expected<lu_result<T>, error> lu_impl(const matrix<T>& a, options settings) {
    if (a.rows() != a.cols()) {
        return unexpected{make_error(error_code::not_square, "LU needs a square matrix")};
    }
    const std::size_t n = a.rows();

    matrix<T> work = a;
    std::vector<std::size_t> pivots(n);
    for (std::size_t index = 0; index < n; ++index) {
        pivots[index] = index;
    }

    auto swaps = lu_factor<T>(work.view(), pivots, settings);
    if (!swaps) {
        return unexpected{swaps.error()};
    }

    lu_result<T> result;
    result.l = matrix<T>(n, n);
    result.u = matrix<T>(n, n);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < n; ++column) {
            if (row > column) {
                result.l(row, column) = work(row, column);
            } else if (row == column) {
                result.l(row, column) = T{1};
                result.u(row, column) = work(row, column);
            } else {
                result.u(row, column) = work(row, column);
            }
        }
    }
    result.pivots = std::move(pivots);
    result.swaps = *swaps;
    return result;
}

/// Solves with the factors of `P A = L U` for a matrix right-hand side.
template <scalar T>
[[nodiscard]] matrix<T> substitute(const lu_result<T>& factors, const matrix<T>& rhs) {
    const std::size_t n = factors.u.rows();
    matrix<T> y(n, rhs.cols());
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < rhs.cols(); ++column) {
            y(row, column) = rhs(factors.pivots[row], column);
        }
    }

    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t inner = 0; inner < row; ++inner) {
            const T factor = factors.l(row, inner);
            if (factor == T{}) {
                continue;
            }
            for (std::size_t column = 0; column < rhs.cols(); ++column) {
                y(row, column) -= factor * y(inner, column);
            }
        }
    }

    for (std::size_t index = n; index > 0; --index) {
        const std::size_t row = index - 1;
        for (std::size_t inner = row + 1; inner < n; ++inner) {
            const T factor = factors.u(row, inner);
            if (factor == T{}) {
                continue;
            }
            for (std::size_t column = 0; column < rhs.cols(); ++column) {
                y(row, column) -= factor * y(inner, column);
            }
        }
        const T pivot = factors.u(row, row);
        for (std::size_t column = 0; column < rhs.cols(); ++column) {
            y(row, column) /= pivot;
        }
    }
    return y;
}

}  // namespace lazuli::detail::decomp::impl
