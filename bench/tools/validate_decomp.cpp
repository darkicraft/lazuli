// File-backed validation for the decompositions.
//
// The Python driver generates inputs and writes .lzm files; this tool performs one operation and
// writes its result back in the same format. Keeping the numerical work here means the external
// check uses the same library entry points as users, not a test-only copy.
//
//   cmake --build build --target bench_validate_decomp
//   ./build/bench/tools/validate_decomp lu a.lzm --l L.lzm --u U.lzm --pivots pivots.txt

#include <lazuli/lazuli.hpp>

#include <cstddef>
#include <cstdio>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view usage =
    "usage: validate_decomp <lu|cholesky|qr|eigenvalues|solve|det|inverse> <input.lzm>\n"
    "       [rhs.lzm] [--output FILE] [--l FILE] [--u FILE] [--q FILE] [--r FILE]\n"
    "       [--pivots FILE]\n";

int fail(const std::string& message) {
    std::fprintf(stderr, "%s\n", message.c_str());
    return 1;
}

int usage_error() {
    std::fwrite(usage.data(), 1, usage.size(), stderr);
    return 2;
}

int save_matrix(const std::string& path, const lazuli::matrix<double>& matrix) {
    const auto result = lazuli::nt::io::save(path, matrix);
    if (!result) {
        return fail("cannot write " + path + ": " + result.error().message);
    }
    return 0;
}

int save_column(const std::string& path, const lazuli::vector<double>& values) {
    const auto result = lazuli::nt::io::save(path, values.as_column());
    if (!result) {
        return fail("cannot write " + path + ": " + result.error().message);
    }
    return 0;
}

int save_pivots(const std::string& path, const std::vector<std::size_t>& pivots) {
    std::ofstream stream(path);
    if (!stream) {
        return fail("cannot write " + path);
    }
    for (const std::size_t pivot : pivots) {
        stream << pivot << '\n';
    }
    stream.close();
    if (!stream) {
        return fail("cannot write " + path);
    }
    return 0;
}

int load_matrix(const std::string& path, lazuli::matrix<double>& matrix) {
    auto loaded = lazuli::nt::io::load<double>(path);
    if (!loaded) {
        return fail("cannot load " + path + ": " + loaded.error().message);
    }
    matrix = *loaded;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> positionals;
    std::string output;
    std::string l_path;
    std::string u_path;
    std::string q_path;
    std::string r_path;
    std::string pivots_path;

    for (int index = 1; index < argc; ++index) {
        const std::string_view argument{argv[index]};
        const auto take = [&](std::string& target) {
            if (index + 1 >= argc) {
                return false;
            }
            target = argv[++index];
            return true;
        };
        if (argument == "--output") {
            if (!take(output)) {
                return usage_error();
            }
        } else if (argument == "--l") {
            if (!take(l_path)) {
                return usage_error();
            }
        } else if (argument == "--u") {
            if (!take(u_path)) {
                return usage_error();
            }
        } else if (argument == "--q") {
            if (!take(q_path)) {
                return usage_error();
            }
        } else if (argument == "--r") {
            if (!take(r_path)) {
                return usage_error();
            }
        } else if (argument == "--pivots") {
            if (!take(pivots_path)) {
                return usage_error();
            }
        } else if (!argument.empty() && argument.front() == '-') {
            return usage_error();
        } else {
            positionals.emplace_back(argument);
        }
    }

    if (positionals.size() < 2 || positionals.size() > 3) {
        return usage_error();
    }

    const std::string& operation = positionals[0];
    lazuli::matrix<double> a;
    if (const int status = load_matrix(positionals[1], a); status != 0) {
        return status;
    }

    if (operation == "lu") {
        if (l_path.empty() || u_path.empty() || pivots_path.empty()) {
            return usage_error();
        }
        const auto factors = lazuli::nt::lu(a);
        if (!factors) {
            return fail("lu failed: " + factors.error().message);
        }
        if (const int status = save_matrix(l_path, factors->l); status != 0) {
            return status;
        }
        if (const int status = save_matrix(u_path, factors->u); status != 0) {
            return status;
        }
        return save_pivots(pivots_path, factors->pivots);
    }

    if (operation == "cholesky") {
        if (output.empty()) {
            return usage_error();
        }
        const auto lower = lazuli::nt::cholesky(a);
        if (!lower) {
            return fail("cholesky failed: " + lower.error().message);
        }
        return save_matrix(output, *lower);
    }

    if (operation == "qr") {
        if (q_path.empty() || r_path.empty()) {
            return usage_error();
        }
        const auto factors = lazuli::nt::qr(a);
        if (!factors) {
            return fail("qr failed: " + factors.error().message);
        }
        if (const int status = save_matrix(q_path, factors->q); status != 0) {
            return status;
        }
        return save_matrix(r_path, factors->r);
    }

    if (operation == "eigenvalues") {
        if (output.empty()) {
            return usage_error();
        }
        const auto values = lazuli::nt::eigenvalues(a);
        if (!values) {
            return fail("eigenvalues failed: " + values.error().message);
        }
        return save_column(output, *values);
    }

    if (operation == "solve") {
        if (positionals.size() != 3 || output.empty()) {
            return usage_error();
        }
        lazuli::matrix<double> rhs;
        if (const int status = load_matrix(positionals[2], rhs); status != 0) {
            return status;
        }
        if (rhs.cols() != 1) {
            return fail("right-hand side must have one column");
        }
        lazuli::vector<double> b(rhs.rows());
        for (std::size_t row = 0; row < rhs.rows(); ++row) {
            b[row] = rhs(row, 0);
        }
        const auto solution = lazuli::nt::solve(a, b);
        if (!solution) {
            return fail("solve failed: " + solution.error().message);
        }
        return save_column(output, *solution);
    }

    if (operation == "det") {
        if (output.empty()) {
            return usage_error();
        }
        lazuli::matrix<double> result(1, 1);
        result(0, 0) = lazuli::det(a);
        return save_matrix(output, result);
    }

    if (operation == "inverse") {
        if (output.empty()) {
            return usage_error();
        }
        const auto inverse = lazuli::nt::inverse(a);
        if (!inverse) {
            return fail("inverse failed: " + inverse.error().message);
        }
        return save_matrix(output, *inverse);
    }

    return usage_error();
}
