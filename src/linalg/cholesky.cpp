#include <lazuli/linalg/cholesky.hpp>

#include "detail/cholesky_impl.hpp"

namespace lazuli::detail::linalg {

expected<matrix<float>, error> cholesky(const matrix<float>& a, options settings) {
    return impl::cholesky_impl<float>(a, settings);
}

expected<matrix<double>, error> cholesky(const matrix<double>& a, options settings) {
    return impl::cholesky_impl<double>(a, settings);
}

}  // namespace lazuli::detail::linalg
