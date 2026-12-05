#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace lazuli::bench {

void print_library_header();
void print_thread_header();
void run_cholesky_library_at(std::size_t n, int repetitions);
void run_lu_library_at(std::size_t n, int repetitions);
void run_matmul_library_at(std::size_t n, int repetitions);
void run_threads_at(std::size_t n, int repetitions);

}  // namespace lazuli::bench

namespace lazuli::bench {

namespace {

std::string normalize(const std::string& line) {
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = line.find_last_not_of(" \t\r\n");
    std::string text = line.substr(first, last - first + 1);
    for (char& character : text) {
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }
    return text;
}

bool parse_size(const std::string& text, std::size_t& size) {
    if (text.empty() || !std::isdigit(static_cast<unsigned char>(text.front()))) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE || value == 0 || value > 8192) {
        return false;
    }
    size = static_cast<std::size_t>(value);
    return true;
}

}  // namespace

void run_custom(int repetitions) {
    std::printf("\ncustom operation [m]atmul [l]u [c]holesky [t]hreads: ");
    std::fflush(stdout);
    std::string operation;
    if (!std::getline(std::cin, operation)) {
        return;
    }
    operation = normalize(operation);
    if (operation != "m" && operation != "matmul" && operation != "l" && operation != "lu" &&
        operation != "c" && operation != "cholesky" && operation != "t" && operation != "threads") {
        std::printf("unknown operation; choose m, l, c or t\n");
        return;
    }

    std::printf("matrix size (1-8192): ");
    std::fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line)) {
        return;
    }
    std::size_t n = 0;
    if (!parse_size(normalize(line), n)) {
        std::printf("invalid matrix size; expected an integer from 1 to 8192\n");
        return;
    }
    if (n > 2048) {
        std::printf("  (large size: the one-thread stage runs first and can take minutes)\n");
        std::fflush(stdout);
    }

    if (operation == "m" || operation == "matmul") {
        std::printf("\nmatmul, double, n=%zu, best of %d (library only)\n", n, repetitions);
        print_library_header();
        run_matmul_library_at(n, repetitions);
    } else if (operation == "l" || operation == "lu") {
        std::printf("\nLU, double, n=%zu, best of %d (library only)\n", n, repetitions);
        print_library_header();
        run_lu_library_at(n, repetitions);
    } else if (operation == "c" || operation == "cholesky") {
        std::printf("\nCholesky, double, n=%zu, best of %d (library only)\n", n, repetitions);
        print_library_header();
        run_cholesky_library_at(n, repetitions);
    } else {
        std::printf("\nmatmul thread sweep, double, n=%zu, best of %d\n", n, repetitions);
        print_thread_header();
        run_threads_at(n, repetitions);
    }
}

}  // namespace lazuli::bench
