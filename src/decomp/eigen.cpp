#include <lazuli/decomp/eigen.hpp>

#include "detail/eigen_impl.hpp"

namespace lazuli::detail::decomp {

expected<vector<float>, error> eigenvalues(const matrix<float>& a) {
    return impl::eigenvalues_impl<float>(a);
}

expected<vector<double>, error> eigenvalues(const matrix<double>& a) {
    return impl::eigenvalues_impl<double>(a);
}

}  // namespace lazuli::detail::decomp
