#include <lazuli/linalg/lu.hpp>

#include "detail/lu_impl.hpp"

namespace lazuli::detail::linalg {

expected<lu_result<float>, error> lu(const matrix<float>& a, options settings) {
    return impl::lu_impl<float>(a, settings);
}

expected<lu_result<double>, error> lu(const matrix<double>& a, options settings) {
    return impl::lu_impl<double>(a, settings);
}

expected<std::vector<std::size_t>, error> lu_in_place(matrix_view<float> work, options settings) {
    if (work.rows() != work.cols()) {
        return unexpected{impl::make_error(error_code::not_square, "LU needs a square matrix")};
    }
    std::vector<std::size_t> pivots(work.rows());
    for (std::size_t index = 0; index < work.rows(); ++index) {
        pivots[index] = index;
    }
    const auto swaps = impl::lu_factor<float>(work, pivots, settings);
    if (!swaps) {
        return unexpected{swaps.error()};
    }
    return pivots;
}

expected<std::vector<std::size_t>, error> lu_in_place(matrix_view<double> work, options settings) {
    if (work.rows() != work.cols()) {
        return unexpected{impl::make_error(error_code::not_square, "LU needs a square matrix")};
    }
    std::vector<std::size_t> pivots(work.rows());
    for (std::size_t index = 0; index < work.rows(); ++index) {
        pivots[index] = index;
    }
    const auto swaps = impl::lu_factor<double>(work, pivots, settings);
    if (!swaps) {
        return unexpected{swaps.error()};
    }
    return pivots;
}

}  // namespace lazuli::detail::linalg
