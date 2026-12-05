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

TEST_CASE("linalg: eigenvalues of a diagonal matrix") {
    lazuli::matrix<double> diagonal(3, 3);
    diagonal(0, 0) = 5.0;
    diagonal(1, 1) = -2.0;
    diagonal(2, 2) = 1.0;

    const auto values = lazuli::nt::eigenvalues(diagonal);
    REQUIRE(values.has_value());
    REQUIRE(values->size() == 3);
    REQUIRE(std::abs((*values)[0] + 2.0) <= 1e-12);
    REQUIRE(std::abs((*values)[1] - 1.0) <= 1e-12);
    REQUIRE(std::abs((*values)[2] - 5.0) <= 1e-12);
}

TEST_CASE("linalg: eigenvalues of a known symmetric matrix") {
    const lazuli::matrix<double> a{{2.0, 1.0, 0.0}, {1.0, 2.0, 0.0}, {0.0, 0.0, 3.0}};
    const auto values = lazuli::nt::eigenvalues(a);
    REQUIRE(values.has_value());
    REQUIRE(std::abs((*values)[0] - 1.0) <= 1e-12);
    REQUIRE(std::abs((*values)[1] - 3.0) <= 1e-12);
    REQUIRE(std::abs((*values)[2] - 3.0) <= 1e-12);
}

TEST_CASE("linalg: eigenvalues agree with the trace and the Frobenius norm") {
    const auto b = lazuli::matrix<double>::random(60, 60, 59, {-1.0, 1.0});
    lazuli::matrix<double> a = b + b.transpose();
    for (std::size_t index = 0; index < 60; ++index) {
        a(index, index) += 3.0;
    }

    const auto values = lazuli::nt::eigenvalues(a);
    REQUIRE(values.has_value());

    double trace = 0.0;
    double squares = 0.0;
    for (std::size_t row = 0; row < 60; ++row) {
        trace += a(row, row);
        for (std::size_t column = 0; column < 60; ++column) {
            squares += a(row, column) * a(row, column);
        }
    }
    double value_sum = 0.0;
    double value_squares = 0.0;
    for (std::size_t index = 0; index < values->size(); ++index) {
        value_sum += (*values)[index];
        value_squares += (*values)[index] * (*values)[index];
    }
    REQUIRE(std::abs(value_sum - trace) <= 1e-9);
    REQUIRE(std::abs(value_squares - squares) <= 1e-8);
}

TEST_CASE("linalg: eigenvalues reject an asymmetric matrix") {
    const lazuli::matrix<double> asymmetric{{1.0, 2.0}, {0.0, 1.0}};
    const auto values = lazuli::nt::eigenvalues(asymmetric);
    REQUIRE(!values.has_value());
    REQUIRE(values.error().code == lazuli::error_code::not_symmetric);
}

TEST_CASE("linalg: eigenvalues reject a non-square matrix") {
    const lazuli::matrix<double> wide(2, 3);
    const auto values = lazuli::nt::eigenvalues(wide);
    REQUIRE(!values.has_value());
    REQUIRE(values.error().code == lazuli::error_code::not_square);
}

TEST_CASE("linalg: eigenvalues work in float") {
    const auto a = lazuli::matrix<float>::random(20, 20, 61, {-1.0F, 1.0F});
    lazuli::matrix<float> symmetric = a + a.transpose();
    const auto values = lazuli::nt::eigenvalues(symmetric);
    REQUIRE(values.has_value());
    REQUIRE(values->size() == 20);
}
