#include <lazuli/linalg/qr.hpp>

#include "detail/qr_impl.hpp"

namespace lazuli::detail::linalg {

expected<qr_result<float>, error> qr(const matrix<float>& a, options settings) {
    return impl::qr_impl<float>(a, settings);
}

expected<qr_result<double>, error> qr(const matrix<double>& a, options settings) {
    return impl::qr_impl<double>(a, settings);
}

}  // namespace lazuli::detail::linalg
