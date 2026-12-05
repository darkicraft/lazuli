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

TEST_CASE("linalg: LU reproduces PA on a matrix that needs pivoting") {
    const lazuli::matrix<double> a{{0.0, 2.0}, {3.0, 4.0}};
    const auto factors = lazuli::nt::lu(a);
    REQUIRE(factors.has_value());

    const lazuli::matrix<double> product = factors->l * factors->u;
    const lazuli::matrix<double> expected = permutation_of(*factors) * a;
    REQUIRE(max_abs_difference(product, expected) <= 1e-12);
    REQUIRE(factors->l(0, 0) == 1.0);
    REQUIRE(factors->l(1, 1) == 1.0);
    REQUIRE(factors->l(0, 1) == 0.0);
    REQUIRE(factors->u(1, 0) == 0.0);
}

TEST_CASE("linalg: LU on a random matrix reproduces PA") {
    const auto a = lazuli::matrix<double>::random(40, 40, 7, {-1.0, 1.0});
    const auto factors = lazuli::nt::lu(a);
    REQUIRE(factors.has_value());
    const lazuli::matrix<double> product = naive_product(factors->l, factors->u);
    const lazuli::matrix<double> expected = naive_product(permutation_of(*factors), a);
    REQUIRE(max_abs_difference(product, expected) <= 1e-10);
}

TEST_CASE("linalg: LU reproduces PA across a panel boundary") {
    const auto a = lazuli::matrix<double>::random(96, 96, 67, {-1.0, 1.0});
    const auto factors = lazuli::nt::lu(a);
    REQUIRE(factors.has_value());
    const lazuli::matrix<double> product = naive_product(factors->l, factors->u);
    const lazuli::matrix<double> expected = naive_product(permutation_of(*factors), a);
    REQUIRE(max_abs_difference(product, expected) <= 1e-10);
}

TEST_CASE("linalg: LU rejects a non-square matrix") {
    const lazuli::matrix<double> wide(2, 3);
    const auto factors = lazuli::nt::lu(wide);
    REQUIRE(!factors.has_value());
    REQUIRE(factors.error().code == lazuli::error_code::not_square);
}

TEST_CASE("linalg: LU reports a singular matrix") {
    const lazuli::matrix<double> singular{{1.0, 2.0}, {2.0, 4.0}};
    const auto factors = lazuli::nt::lu(singular);
    REQUIRE(!factors.has_value());
    REQUIRE(factors.error().code == lazuli::error_code::singular);
}

TEST_CASE("linalg: in-place LU writes the factors and returns the permutation") {
    lazuli::matrix<double> a{{0.0, 2.0}, {3.0, 4.0}};
    const auto pivots = lazuli::nt::lu_in_place(a.view());
    REQUIRE(pivots.has_value());
    REQUIRE(pivots->size() == 2);

    // Rows 0 and 1 were exchanged, so the permutation is (1, 0).
    REQUIRE((*pivots)[0] == 1);
    REQUIRE((*pivots)[1] == 0);

    // The factors are in the same buffer: unit lower below the diagonal, upper on and above it.
    REQUIRE(std::abs(a(0, 0) - 3.0) <= 1e-12);
    REQUIRE(std::abs(a(0, 1) - 4.0) <= 1e-12);
}

TEST_CASE("linalg: in-place LU rejects a non-square view") {
    lazuli::matrix<double> wide(2, 3);
    const auto pivots = lazuli::nt::lu_in_place(wide.view());
    REQUIRE(!pivots.has_value());
    REQUIRE(pivots.error().code == lazuli::error_code::not_square);
}
