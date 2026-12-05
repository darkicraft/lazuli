#include <lazuli/lazuli.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <omp.h>
#include <vector>

namespace lazuli::bench {

extern const std::size_t benchmark_sizes[3];
double best_of(int count, const std::function<void()>& prepare, const std::function<void()>& work);
double gflops(double flops, double seconds);
void print_stage_header();
void print_stage_row(std::size_t n, double naive, double simd, double blocked, double full);
void print_library_row(std::size_t n, double blocked, double full);

namespace naive {
void matmul(const lazuli::detail::matrix_view<const double>& a,
            const lazuli::detail::matrix_view<const double>& b,
            lazuli::detail::matrix_view<double> out);
}

namespace simd {
void matmul(lazuli::detail::matrix_view<const double> a,
            lazuli::detail::matrix_view<const double> b,
            lazuli::detail::matrix_view<double> out);
}

}  // namespace lazuli::bench

namespace lazuli::bench {

using lazuli::detail::matrix;
using lazuli::detail::options;

void run_matmul_at(std::size_t n, int repetitions) {
    const auto a = matrix<double>::random(n, n, 1, {-1.0, 1.0});
    const auto b = matrix<double>::random(n, n, 2, {-1.0, 1.0});
    matrix<double> out(n, n);
    const double flops =
        2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    const auto zero = [&out] { out.fill(0.0); };
    const double naive = best_of(repetitions, zero, [&] { naive::matmul(a, b, out); });
    const double simd = best_of(repetitions, zero, [&] { simd::matmul(a, b, out); });
    const double blocked =
        best_of(repetitions, zero, [&] { lazuli::detail::linalg::matmul(a, b, out, options{1}); });
    const double full =
        best_of(repetitions, zero, [&] { lazuli::detail::linalg::matmul(a, b, out, options{0}); });
    print_stage_row(
        n, gflops(flops, naive), gflops(flops, simd), gflops(flops, blocked), gflops(flops, full));
}

void run_matmul_library_at(std::size_t n, int repetitions) {
    const auto a = matrix<double>::random(n, n, 1, {-1.0, 1.0});
    const auto b = matrix<double>::random(n, n, 2, {-1.0, 1.0});
    matrix<double> out(n, n);
    const double flops =
        2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
    const auto zero = [&out] { out.fill(0.0); };
    const double blocked =
        best_of(repetitions, zero, [&] { lazuli::detail::linalg::matmul(a, b, out, options{1}); });
    const double full =
        best_of(repetitions, zero, [&] { lazuli::detail::linalg::matmul(a, b, out, options{0}); });
    print_library_row(n, gflops(flops, blocked), gflops(flops, full));
}

void run_matmul(int repetitions) {
    std::printf("\nmatmul, double, best of %d\n", repetitions);
    print_stage_header();
    for (const std::size_t n : benchmark_sizes) {
        run_matmul_at(n, repetitions);
    }

    // One thread and the largest staged size keep OpenMP scheduling and thread-count drift out of
    // the comparison. The library never changes global state; the benchmark restores it below.
    const int tax_runs = std::max(repetitions, 7);
    const std::size_t tax_size = benchmark_sizes[2];
    const int previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);

    std::printf("\nabstraction tax, one thread, n=%zu, paired median of %d\n", tax_size, tax_runs);
    std::printf("  %-5s %9s %12s %11s %9s %11s\n",
                "n",
                "direct",
                "expression",
                "noalias",
                "expr tax",
                "noalias tax");

    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    const auto a = matrix<double>::random(tax_size, tax_size, 9, {-1.0, 1.0});
    const auto b = matrix<double>::random(tax_size, tax_size, 10, {-1.0, 1.0});
    matrix<double> out(tax_size, tax_size);
    const double flops = 2.0 * static_cast<double>(tax_size) * static_cast<double>(tax_size) *
                         static_cast<double>(tax_size);

    // The difference is smaller than the machine's run-to-run drift, so measure the three paths
    // in a rotating order and report the median of each. That keeps one slow patch from
    // dominating the result.
    const auto measure = [&out](const std::function<void()>& work) {
        out.fill(0.0);
        const auto start = std::chrono::steady_clock::now();
        work();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const std::function<void()> direct_work = [&] {
        lazuli::detail::linalg::matmul(a, b, out, options{0});
    };
    const std::function<void()> expression_work = [&] { out = a * b; };
    const std::function<void()> noalias_work = [&] { out.noalias() = a * b; };

    (void)measure(direct_work);
    (void)measure(expression_work);
    (void)measure(noalias_work);

    std::vector<double> direct_times;
    std::vector<double> expression_times;
    std::vector<double> noalias_times;
    std::vector<double> expression_taxes;
    std::vector<double> noalias_taxes;
    for (int run = 0; run < tax_runs; ++run) {
        double direct = 0.0;
        double expression = 0.0;
        double noalias = 0.0;
        switch (run % 3) {
        case 0:
            direct = measure(direct_work);
            expression = measure(expression_work);
            noalias = measure(noalias_work);
            break;
        case 1:
            expression = measure(expression_work);
            noalias = measure(noalias_work);
            direct = measure(direct_work);
            break;
        default:
            noalias = measure(noalias_work);
            direct = measure(direct_work);
            expression = measure(expression_work);
            break;
        }
        direct_times.push_back(direct);
        expression_times.push_back(expression);
        noalias_times.push_back(noalias);
        expression_taxes.push_back(100.0 * (expression / direct - 1.0));
        noalias_taxes.push_back(100.0 * (noalias / direct - 1.0));
    }

    omp_set_num_threads(previous_threads);

    const double direct = median(direct_times);
    const double expression = median(expression_times);
    const double noalias = median(noalias_times);
    const double expression_tax = median(expression_taxes);
    const double noalias_tax = median(noalias_taxes);
    std::printf("  %-5zu %9.2f %12.2f %11.2f %+8.1f%% %+10.1f%%\n",
                tax_size,
                gflops(flops, direct),
                gflops(flops, expression),
                gflops(flops, noalias),
                expression_tax,
                noalias_tax);
    std::printf("  (negative tax means the expression path was faster within run-to-run noise)\n");
}

}  // namespace lazuli::bench
