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

TEST_CASE("decomp: QR of a square matrix") {
    const auto a = lazuli::matrix<double>::random(40, 40, 43, {-1.0, 1.0});
    const auto factors = lazuli::nt::qr(a);
    REQUIRE(factors.has_value());
    REQUIRE(factors->q.rows() == 40);
    REQUIRE(factors->q.cols() == 40);
    REQUIRE(factors->r.rows() == 40);
    REQUIRE(factors->r.cols() == 40);
    REQUIRE(is_upper_triangular(factors->r, 1e-12));
    REQUIRE(max_abs_difference(factors->q * factors->r, a) <= 1e-10);
}

TEST_CASE("decomp: Q is orthogonal") {
    const auto a = lazuli::matrix<double>::random(30, 30, 47, {-1.0, 1.0});
    const auto factors = lazuli::nt::qr(a);
    REQUIRE(factors.has_value());
    const lazuli::matrix<double> product = factors->q.transpose() * factors->q;
    REQUIRE(max_abs_difference(product, identity(30)) <= 1e-12);
}

TEST_CASE("decomp: QR of a tall matrix") {
    const auto a = lazuli::matrix<double>::random(50, 30, 53, {-1.0, 1.0});
    const auto factors = lazuli::nt::qr(a);
    REQUIRE(factors.has_value());
    REQUIRE(factors->q.rows() == 50);
    REQUIRE(factors->q.cols() == 50);
    REQUIRE(factors->r.rows() == 50);
    REQUIRE(factors->r.cols() == 30);
    REQUIRE(is_upper_triangular(factors->r, 1e-12));
    REQUIRE(max_abs_difference(factors->q * factors->r, a) <= 1e-10);
}

TEST_CASE("decomp: QR of the identity") {
    const auto factors = lazuli::nt::qr(identity(4));
    REQUIRE(factors.has_value());
    REQUIRE(max_abs_difference(factors->q * factors->r, identity(4)) <= 1e-12);

    // The signs of the factors are free: (Q, R) and (-Q, -R) are both valid, so only the
    // magnitudes are asserted.
    REQUIRE(is_upper_triangular(factors->r, 1e-12));
    for (std::size_t index = 0; index < 4; ++index) {
        REQUIRE(std::abs(std::abs(factors->r(index, index)) - 1.0) <= 1e-12);
    }
}

TEST_CASE("decomp: QR of a rank-deficient matrix still reconstructs") {
    lazuli::matrix<double> a{{1.0, 2.0}, {2.0, 4.0}};
    const auto factors = lazuli::nt::qr(a);
    REQUIRE(factors.has_value());
    REQUIRE(max_abs_difference(factors->q * factors->r, a) <= 1e-12);
}

TEST_CASE("decomp: QR rejects a matrix with more columns than rows") {
    const lazuli::matrix<double> wide(3, 5);
    const auto factors = lazuli::nt::qr(wide);
    REQUIRE(!factors.has_value());
    REQUIRE(factors.error().code == lazuli::error_code::dimension_mismatch);
}

TEST_CASE("decomp: QR works in float") {
    const auto a = lazuli::matrix<float>::random(20, 20, 61, {-1.0F, 1.0F});
    const auto factors = lazuli::nt::qr(a);
    REQUIRE(factors.has_value());
    float worst = 0.0F;
    const lazuli::matrix<float> product = factors->q * factors->r;
    for (std::size_t row = 0; row < 20; ++row) {
        for (std::size_t column = 0; column < 20; ++column) {
            worst = std::max(worst, std::abs(product(row, column) - a(row, column)));
        }
    }
    REQUIRE(worst <= 1e-4F);
}
