#pragma once

/// @file
/// @brief Template implementations of the decompositions.
///
/// Private to the library: only `decomp.cpp` includes it, which is what keeps the algorithms out
/// of user translation units while still letting them be written once for both scalar types.

#include <lazuli/core/error.hpp>
#include <lazuli/core/options.hpp>
#include <lazuli/core/scalar.hpp>
#include <lazuli/decomp/decomp.hpp>
#include <lazuli/kernel/matmul.hpp>
#include <lazuli/matrix/vector.hpp>
#include <lazuli/matrix/view.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace lazuli::detail::decomp {

namespace impl {

/// Panel width shared by the factorisations.
inline constexpr std::size_t panel_width = 64;

[[nodiscard]] inline error make_error(error_code code, std::string message) {
    return error{code, std::move(message)};
}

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

template <scalar T>
[[nodiscard]] expected<vector<T>, error> eigenvalues_impl(const matrix<T>& a) {
    if (a.rows() != a.cols()) {
        return unexpected{make_error(error_code::not_square, "eigenvalues need a square matrix")};
    }
    const std::size_t n = a.rows();

    const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < row; ++column) {
            const T left = a(row, column);
            const T right = a(column, row);
            const T scale_value = std::max(std::abs(left), std::abs(right)) + T{1};
            if (std::abs(left - right) > tolerance * scale_value) {
                return unexpected{
                    make_error(error_code::not_symmetric, "eigenvalues need a symmetric matrix")};
            }
        }
    }

    matrix<T> work = a;
    T frobenius = T{};
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < n; ++column) {
            frobenius += work(row, column) * work(row, column);
        }
    }
    frobenius = std::sqrt(frobenius);
    const T threshold = frobenius * std::sqrt(std::numeric_limits<T>::epsilon());

    constexpr std::size_t max_sweeps = 60;
    for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        T off_diagonal = T{};
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = row + 1; column < n; ++column) {
                off_diagonal += work(row, column) * work(row, column);
            }
        }
        if (std::sqrt(off_diagonal) <= threshold) {
            vector<T> values(n);
            for (std::size_t index = 0; index < n; ++index) {
                values[index] = work(index, index);
            }
            std::sort(values.begin(), values.end());
            return values;
        }

        for (std::size_t p = 0; p + 1 < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const T apq = work(p, q);
                if (std::abs(apq) <= threshold / static_cast<T>(n)) {
                    continue;
                }
                const T theta = (work(q, q) - work(p, p)) / (T{2} * apq);
                const T sign = theta >= T{} ? T{1} : T{-1};
                const T t = sign / (std::abs(theta) + std::sqrt(theta * theta + T{1}));
                const T c = T{1} / std::sqrt(t * t + T{1});
                const T s = t * c;

                for (std::size_t index = 0; index < n; ++index) {
                    if (index == p || index == q) {
                        continue;
                    }
                    const T aip = work(index, p);
                    const T aiq = work(index, q);
                    work(index, p) = c * aip - s * aiq;
                    work(index, q) = s * aip + c * aiq;
                    work(p, index) = work(index, p);
                    work(q, index) = work(index, q);
                }
                const T app = work(p, p);
                const T aqq = work(q, q);
                work(p, p) = c * c * app - T{2} * s * c * apq + s * s * aqq;
                work(q, q) = s * s * app + T{2} * s * c * apq + c * c * aqq;
                work(p, q) = T{};
                work(q, p) = T{};
            }
        }
    }
    return unexpected{make_error(error_code::not_converged, "Jacobi sweeps did not converge")};
}

}  // namespace impl

}  // namespace lazuli::detail::decomp
