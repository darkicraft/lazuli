#include <catch2/catch_test_macros.hpp>

#include "helpers.hpp"
#include <cmath>
#include <cstddef>

using lazuli::test::identity;
using lazuli::test::is_upper_triangular;
using lazuli::test::max_abs_difference;
using lazuli::test::naive_product;
using lazuli::test::permutation_of;
using lazuli::test::solve_residual;

TEST_CASE("decomp: Cholesky rebuilds a positive-definite matrix") {
    const auto b = lazuli::matrix<double>::random(30, 30, 31, {-1.0, 1.0});
    lazuli::matrix<double> spd = b.transpose() * b;
    for (std::size_t index = 0; index < 30; ++index) {
        spd(index, index) += 30.0;
    }

    const auto lower = lazuli::nt::cholesky(spd);
    REQUIRE(lower.has_value());
    REQUIRE(max_abs_difference((*lower) * lower->transpose(), spd) <= 1e-10);
}

TEST_CASE("decomp: Cholesky rejects a matrix that is not positive definite") {
    const lazuli::matrix<double> indefinite{{1.0, 2.0}, {2.0, 1.0}};
    const auto lower = lazuli::nt::cholesky(indefinite);
    REQUIRE(!lower.has_value());
    REQUIRE(lower.error().code == lazuli::error_code::not_positive_definite);
}

TEST_CASE("decomp: Cholesky rejects an asymmetric matrix") {
    const lazuli::matrix<double> asymmetric{{1.0, 2.0}, {0.0, 1.0}};
    const auto lower = lazuli::nt::cholesky(asymmetric);
    REQUIRE(!lower.has_value());
    REQUIRE(lower.error().code == lazuli::error_code::not_positive_definite);
}
