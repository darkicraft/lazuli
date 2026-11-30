# Benchmarks

One executable, one menu, one file per operation. It times each operation at 256, 512 and 1024,
prints GFLOPS and the speedup against the naive stage, and returns to the menu.

```sh
cmake --build build/release --target bench
./build/release/bench/bench
```

```
lazuli benchmark | AVX2 | 12 hardware threads | 3 iterations

  m  matmul       naive / SIMD / blocked 1t / full all
  l  LU           naive / SIMD / blocked 1t / full all
  c  Cholesky     naive / SIMD / blocked 1t / full all
  t  thread sweep matmul at 1, 2, 4, 6, 8, 12 threads
  o  OpenBLAS     reference, if built
  x  custom       one operation at a chosen matrix size
  a  all staged   matmul + LU + Cholesky + thread sweep
  i  iterations   set repetitions (current: 3)
  ?  help
  q  quit

bench [3]>
```

The full menu is printed at startup and by `?`; after an operation only the one-line key
footer and the prompt are printed. Mnemonic keys are the primary interface; `1`–`8` and the full
names (`matmul`, `lu`, `cholesky`, `threads`, `openblas`, `custom`, `all`, `iterations`, `help`,
`quit`) are aliases. Input is trimmed and case-insensitive.

`iterations` controls how many timed repetitions each stage gets; the first run is always
discarded. The `-O0` naive stage is slow at 1024, so use `1` for a quick look. `a` runs matmul,
LU, Cholesky and the thread sweep in sequence for a report snapshot. `x` runs one operation at
one matrix size with the current iteration count.

## Layout

```text
bench/
  main.cpp                  menu and dispatch only
  operations/               one file per menu entry
    matmul.cpp              run_matmul
    lu.cpp                  run_lu
    cholesky.cpp            run_cholesky
    custom.cpp              run_custom
    threads.cpp             run_threads
    openblas.cpp            run_openblas
  references/
    naive/                  matmul + LU/Cholesky, compiled with -O0
    simd/                   explicit AVX2/FMA matmul + LU/Cholesky
    openblas.*              optional OpenBLAS wrapper
  common/bench.cpp          best_of, gflops, stage-row formatting
  tools/validate_matmul.cpp file-backed matmul validator
  tools/validate_decomp.cpp file-backed decomposition validator
```

The menu is the benchmark. `tools/validate_matmul.cpp` is not a menu entry; it is the
file-backed matmul validator used by `tools/validate_matmul.py`.

There are no internal headers: the benchmark is a demo, not a reusable component, so each
translation unit declares the few helpers it calls. `common/bench.cpp` owns the shared timing
and formatting functions.

## The stages

- **naive** — the frozen matmul baseline and hand-written LU/Cholesky, compiled with `-O0`.
- **SIMD** — explicit AVX2/FMA with no packing, blocking or threads.
- **blocked** — the library kernel/factorisation at one thread.
- **full** — the library at the default thread count.

## Measured, one quick run, iterations = 1

| Operation | n | naive | SIMD | blocked/1t | full/all | SIMD vs naive | full vs naive |
|---|---|---|---|---|---|---|---|
| matmul | 256 | 0.14 | 8.34 | 14.42 | 43.59 | 57.6x | 301x |
| matmul | 512 | 0.13 | 7.36 | 14.16 | 41.65 | 57.5x | 325x |
| matmul | 1024 | 0.14 | 4.71 | 17.80 | 48.64 | 34.7x | 359x |
| lu | 256 | 0.15 | 3.61 | 5.06 | 3.09 | 24.2x | 20.7x |
| lu | 512 | 0.15 | 3.66 | 8.26 | 9.93 | 23.8x | 64.6x |
| lu | 1024 | 0.15 | 2.95 | 9.15 | 9.98 | 19.7x | 66.4x |
| cholesky | 256 | 0.13 | 4.89 | 2.95 | 2.70 | 37.7x | 20.8x |
| cholesky | 512 | 0.14 | 4.21 | 3.74 | 4.23 | 31.0x | 31.2x |
| cholesky | 1024 | 0.15 | 4.06 | 4.05 | 7.78 | 26.7x | 51.2x |

Matmul gains most from blocking and threads. LU at 256 loses to parallel overhead. The simple
vectorised Cholesky beats the library’s blocked path at small sizes because the library pays for
its panels and for allocating its result; the library’s full version wins at 1024.

## Abstraction tax

The matmul entry ends with a one-row abstraction-tax table at 1024:

```text
abstraction tax, one thread, n=1024, paired median of 7
  n        direct   expression     noalias  expr tax noalias tax
  1024      29.33        28.75       28.24     -0.2%       +0.7%
```

- `direct` calls `kernel::matmul(a, b, out, options{0})`.
- `expression` is `out = a * b`.
- `noalias` is `out.noalias() = a * b`.

All three write into a preallocated destination, so no allocation is in the timed region. The
row runs on one thread and reports the median of paired ratios over at least seven runs; one
thread and the largest staged size keep OpenMP scheduling and thread-count drift out of the
comparison. The tax is `100 * (path / direct - 1)`, so a negative value means the expression path
measured faster. Expect values around zero; run-to-run noise on this laptop is a few percent.

## Other menu options

- **thread sweep** — the kernel at powers of two up to the hardware count, half the
  hardware count when it is at least four, and the full hardware count. On 12 threads that is
  1, 2, 4, 6, 8, 12; on 64 it is 1, 2, 4, 8, 16, 32, 64.
- **OpenBLAS reference** — if `pkg-config` found OpenBLAS at configure time. One thread and the
  hardware thread count; the numbers are indicative only.
- **custom** — prompts for one operation (`m`, `l`, `c` or `t`) and a matrix size from 1 to 8192,
  then runs only that operation at that size with the current iteration count. `m`, `l` and `c`
  use the library stages (`blocked/1t`, `full/all`) and skip the `-O0` naive/SIMD stages, which
  are impractical at arbitrary sizes; `t` runs the thread sweep at that size. It does not run the
  abstraction tax.

## Naive reference and validator

`lazuli_naive` is built whenever tests or benchmarks are enabled, because the tests use its
matmul as their independent correctness reference. It is compiled with `-O0`.

`bench/tools/validate_matmul.cpp` builds `build/bench/tools/validate_matmul`. It reads two `.lzm`
files, runs matmul, and writes the result for the NumPy check in `tools/validate_matmul.py`.

`bench/tools/validate_decomp.cpp` builds `build/bench/tools/validate_decomp`. It runs one
decomposition or derived operation on a `.lzm` input and writes the factors or result for
`tools/validate_decomp.py`, which compares against NumPy's LAPACK-backed `numpy.linalg` and
against the LU/QR factors from `scipy.linalg`.
