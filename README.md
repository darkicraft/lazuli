# Lazuli

A C++20 dense linear algebra library built around lazy expressions, a blocked AVX2 kernel,
and per-call OpenMP parallelism.

## Requirements

- CMake ≥ 3.28
- GCC ≥ 13, or Clang ≥ 18
- OpenMP (GCC's `libgomp` or Clang's `libomp`)
- x86-64 with AVX2/FMA for the fast path; other targets use the scalar fallback

Only `float` and `double` are supported. `matrix<int>`, `matrix<long double>`
and complex are rejected at compile time.

## Build

```shell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel "$(nproc)"
ctest --test-dir build --output-on-failure
```

Useful options:

```shell
-DLAZULI_BUILD_TESTS=OFF
-DLAZULI_BUILD_EXAMPLES=OFF
-DLAZULI_BUILD_BENCH=OFF
-DLAZULI_WARNINGS_AS_ERRORS=OFF
-DLAZULI_VALIDATE_NUMPY=ON
```

CI builds the minimum GCC and Clang, runs ASan/UBSan, checks the
`-fno-exceptions` build, and verifies formatting.

Examples are built and run as smoke tests by default. The build mirrors the
source tree. For example:

```text
examples/matrix/basic.cpp      -> build/examples/matrix/basic
examples/expr/basic.cpp        -> build/examples/expr/basic
examples/decomp/lu.cpp         -> build/examples/decomp/lu
examples/io/basic.cpp          -> build/examples/io/basic
examples/errors/handling.cpp   -> build/examples/errors/handling
```

Run one from the repository root:

```shell
cmake --build build --target decomp_lu
./build/examples/decomp/lu
```

The full list is in [`examples/README.md`](examples/README.md).

## Consumption

There are no install rules or `find_package(lazuli)` config yet. Consume the source tree with
`add_subdirectory` or `FetchContent`:

```cmake
set(LAZULI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LAZULI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LAZULI_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/lazuli) # or whatever the name of the folder is
target_link_libraries(my_app PRIVATE lazuli::lazuli)
```

The options keep the tests, examples and benchmark out of a consumer build.

## Basic usage

```cpp
#include <lazuli/lazuli.hpp>

#include <cstdio>
#include <format>

int main() {
    const lazuli::matrix<double> a{{4.0, 3.0}, {6.0, 3.0}};
    const lazuli::vector<double> b{1.0, 2.0};

    const lazuli::vector<double> x = lazuli::solve(a, b);
    std::printf("det = %.2f\n", lazuli::det(a));
    std::printf("x = %.2f %.2f\n", x[0], x[1]);

    // Lazy expressions evaluate on assignment; eval() keeps the result.
    const lazuli::matrix<double> gram = (a * a.transpose()).eval();
    std::printf("a a^T = %s\n", std::format("{}", gram).c_str());

    const auto factors = lazuli::lu(a);
    std::printf("L[0,0] = %.2f, %zu row swap(s)\n", factors.l(0, 0), factors.swaps);
}
```

To read/write the matrix `a` from above:

```cpp
lazuli::io::save("a.lzm", a);
const lazuli::matrix<double> restored = lazuli::io::load<double>("a.lzm");
```

## Error handling

The default facade throws a typed exception; the `nt` facade returns
`lazuli::expected`:

```cpp
// Default: the answer, or a typed exception.
try {
    (void)lazuli::lu(lazuli::matrix<double>(2, 3));
} catch (const lazuli::not_square& failure) {
    std::puts(failure.what());
}

// No-throw: the failure stays in the return type.
const auto result = lazuli::nt::lu(lazuli::matrix<double>(2, 3));
if (!result) {
    std::printf("%s\n", result.error().message.c_str());
}
```

With `-fno-exceptions`, only `lazuli::nt::` exists; using a throwing name is a compile-time
error that points at the `nt` equivalent. Checked indexing (`.at()`, `.block()`) still throws,
or aborts if the library itself was built without exceptions.

## Feature overview

| Area | Available |
|---|---|
| Storage | `matrix`, `vector`, aligned row-major storage, zero/`uninitialized`/`random` factories |
| Views | `block`, `row`, `col`, `transpose`; strided, non-owning, write-back |
| Expressions | fused elementwise chains, matrix/vector products, aliasing detection, `noalias()`, `eval()` |
| Kernel | packed and blocked AVX2/FMA 12x4 (double) and 12x8 (float), scalar fallback |
| Parallelism | OpenMP over output tiles, per-call `lazuli::options{threads}` |
| Factorisations | LU with partial pivoting, `lu_in_place`, `solve`, `det`, `inverse`, Cholesky, Householder QR, Jacobi eigenvalues |
| Errors | stable `error_code`, typed exceptions, `lazuli::nt` `lazuli::expected` facade |
| I/O | versioned binary `save` / `load`, exact round-trip |
| Display | `std::format` (and `std::print`/`std::println` where `<print>` exists): compact, `{:#}` per row, per-element specs, NumPy-style truncation |
| Helpers | `matrix<T>::identity`, `.norm()`, `.approx_equal(other, tolerance)` |

## Validation

The test suite uses Catch2 and independent naive C++ oracles; it also checks algebraic identities
such as `P A = L U`, `L Lᵀ = A`, `Q R = A`, `A A⁻¹ = I`, and solve residuals.

Two external checks run in CI:

- `tools/validate_matmul.py` compares matmul with `numpy.matmul`.
- `tools/validate_decomp.py` compares LU, Cholesky, QR, eigenvalues, solve, determinant, and
  inverse with NumPy's LAPACK-backed `numpy.linalg`, and compares the LU and QR factors with
  `scipy.linalg`.

To run them through CTest, configure with `-DLAZULI_VALIDATE_NUMPY=ON` and run
`ctest -L validation`. The tests are only registered when Python can import NumPy and SciPy; point
`-DPython3_EXECUTABLE` at a virtual environment if needed.

## Threading

Thread count is a per-call setting; the library never changes process-wide
OpenMP state:

```cpp
const auto automatic = (a * b).eval();                  // runtime default
const auto single    = (a * b).eval(lazuli::options{1});
const auto four      = (a * b).eval(lazuli::options{4});
```

`lazuli::options{0}` means "whatever the runtime considers the default", so
`OMP_NUM_THREADS` is respected.

## Performance

At 1024³ `double` on a 15 W Ryzen 5 PRO 5650U, the blocked AVX2 kernel reaches
17.4 GFLOPS on one thread and 80.6 GFLOPS on six. OpenBLAS 0.3.32 reaches 20.8
and 84.6 GFLOPS on the same sizes and is the reference ceiling. The benchmark
menu and the staged table are in [`bench/README.md`](bench/README.md).

```shell
cmake --build build --target bench
./build/bench/bench
```

## Limitations

- `float` and `double` only; complex is parked.
- `eigenvalues` is symmetric-only (Jacobi); there is no general eigensolver.
- Binary I/O only; no MatrixMarket or text format yet.
- Linux is the supported target; Windows is deferred until after the last
  milestone.
- `find_package(lazuli)` and install rules are not implemented yet.
- The API is alpha; names and signatures may change.

## Third-party dependencies

- [Catch2](https://github.com/catchorg/Catch2) v3.16.1 — tests only, fetched at
  configure time.
- [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/) — external
  validation only, never linked or shipped.
- [OpenBLAS](https://www.openblas.net/) — optional benchmark reference,
  detected with `pkg-config`; never linked into the library.

The library itself needs only the C++ standard library and OpenMP.

## License

MIT — see [LICENSE](LICENSE).
