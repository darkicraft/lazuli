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

TEST_CASE("decomp: solve") {
    const auto a = lazuli::matrix<double>::random(50, 50, 11, {-1.0, 1.0});
    const auto b = lazuli::vector<double>::random(50, 13, {-1.0, 1.0});
    const auto x = lazuli::nt::solve(a, b);
    REQUIRE(x.has_value());
    REQUIRE(solve_residual(a, *x, b) <= 1e-10);
}

TEST_CASE("decomp: solve honours the thread setting") {
    const auto a = lazuli::matrix<double>::random(120, 120, 17, {-1.0, 1.0});
    const auto b = lazuli::vector<double>::random(120, 19, {-1.0, 1.0});
    const auto one = lazuli::nt::solve(a, b, lazuli::options{1});
    const auto four = lazuli::nt::solve(a, b, lazuli::options{4});
    REQUIRE(one.has_value());
    REQUIRE(four.has_value());
    for (std::size_t index = 0; index < b.size(); ++index) {
        REQUIRE(std::abs((*one)[index] - (*four)[index]) <= 1e-10);
    }
}

TEST_CASE("decomp: solve rejects a mismatched right-hand side") {
    const lazuli::matrix<double> a(3, 3);
    const lazuli::vector<double> b(2);
    const auto x = lazuli::nt::solve(a, b);
    REQUIRE(!x.has_value());
    REQUIRE(x.error().code == lazuli::error_code::dimension_mismatch);
}

TEST_CASE("decomp: solve reports a singular matrix") {
    const lazuli::matrix<double> singular{{0.0, 1.0}, {0.0, 2.0}};
    const lazuli::vector<double> b{1.0, 1.0};
    const auto x = lazuli::nt::solve(singular, b);
    REQUIRE(!x.has_value());
    REQUIRE(x.error().code == lazuli::error_code::singular);
}

TEST_CASE("decomp: determinant of known matrices") {
    REQUIRE(std::abs(lazuli::det(lazuli::matrix<double>{{4.0, 3.0}, {6.0, 3.0}}) + 6.0) <= 1e-12);
    REQUIRE(std::abs(lazuli::det(lazuli::matrix<double>{{1.0, 0.0}, {0.0, 1.0}}) - 1.0) <= 1e-12);
    REQUIRE(std::abs(lazuli::det(lazuli::matrix<double>{{0.0, 1.0}, {1.0, 0.0}}) + 1.0) <= 1e-12);
    REQUIRE(lazuli::det(lazuli::matrix<double>{{1.0, 2.0}, {2.0, 4.0}}) == 0.0);
}

TEST_CASE("decomp: determinant matches the product of the LU diagonal") {
    const auto a = lazuli::matrix<double>::random(30, 30, 23, {-1.0, 1.0});
    const auto factors = lazuli::nt::lu(a);
    REQUIRE(factors.has_value());
    double product = factors->swaps % 2 == 0 ? 1.0 : -1.0;
    for (std::size_t index = 0; index < 30; ++index) {
        product *= factors->u(index, index);
    }
    REQUIRE(std::abs(lazuli::det(a) - product) <= 1e-9);
}

TEST_CASE("decomp: inverse multiplies back to the identity") {
    const auto a = lazuli::matrix<double>::random(40, 40, 29, {-1.0, 1.0});
    const auto inverse = lazuli::nt::inverse(a);
    REQUIRE(inverse.has_value());

    lazuli::matrix<double> identity(40, 40);
    for (std::size_t index = 0; index < 40; ++index) {
        identity(index, index) = 1.0;
    }
    REQUIRE(max_abs_difference(a * (*inverse), identity) <= 1e-9);
}

TEST_CASE("decomp: inverse rejects a singular matrix") {
    const lazuli::matrix<double> singular{{1.0, 1.0}, {1.0, 1.0}};
    const auto inverse = lazuli::nt::inverse(singular);
    REQUIRE(!inverse.has_value());
    REQUIRE(inverse.error().code == lazuli::error_code::singular);
}

TEST_CASE("decomp: float works as well as double") {
    const auto a = lazuli::matrix<float>::random(30, 30, 37, {-1.0F, 1.0F});
    const auto b = lazuli::vector<float>::random(30, 41, {-1.0F, 1.0F});

    const auto x = lazuli::nt::solve(a, b);
    REQUIRE(x.has_value());
    float worst = 0.0F;
    for (std::size_t row = 0; row < a.rows(); ++row) {
        float sum = 0.0F;
        for (std::size_t column = 0; column < a.cols(); ++column) {
            sum += a(row, column) * (*x)[column];
        }
        worst = std::max(worst, std::abs(sum - b[row]));
    }
    REQUIRE(worst <= 1e-3F);

    const auto factors = lazuli::nt::lu(a);
    REQUIRE(factors.has_value());
    REQUIRE(std::abs(lazuli::det(a)) > 0.0F);
}
