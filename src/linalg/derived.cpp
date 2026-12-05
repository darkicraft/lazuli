#include <lazuli/linalg/lu.hpp>

#include "detail/derived_impl.hpp"

namespace lazuli::detail::linalg {

expected<vector<float>, error> solve(const matrix<float>& a,
                                     const vector<float>& b,
                                     options settings) {
    return impl::solve_impl<float>(a, b, settings);
}

expected<vector<double>, error> solve(const matrix<double>& a,
                                      const vector<double>& b,
                                      options settings) {
    return impl::solve_impl<double>(a, b, settings);
}

float det(const matrix<float>& a) {
    return impl::det_impl<float>(a);
}

double det(const matrix<double>& a) {
    return impl::det_impl<double>(a);
}

expected<matrix<float>, error> inverse(const matrix<float>& a, options settings) {
    return impl::inverse_impl<float>(a, settings);
}

expected<matrix<double>, error> inverse(const matrix<double>& a, options settings) {
    return impl::inverse_impl<double>(a, settings);
}

}  // namespace lazuli::detail::linalg
