include(FetchContent)

# One checkout of the test framework shared by every build directory.
set(FETCHCONTENT_BASE_DIR
    "${PROJECT_SOURCE_DIR}/.deps"
    CACHE PATH "Shared download cache for FetchContent")

set(CATCH_BUILD_TESTING
    OFF
    CACHE BOOL "" FORCE)

FetchContent_Declare(
    catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.16.1
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(catch2)

list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)

add_executable(
    lazuli_tests
    bench/baseline.cpp
    core/aligned.cpp
    core/error.cpp
    core/expected.cpp
    core/facade.cpp
    decomp/cholesky.cpp
    decomp/derived.cpp
    decomp/eigen.cpp
    decomp/lu.cpp
    decomp/qr.cpp
    expr/alias.cpp
    expr/elementwise.cpp
    expr/matmul.cpp
    expr/vector.cpp
    io/io.cpp
    kernel/matmul.cpp
    matrix/fill.cpp
    matrix/helpers.cpp
    matrix/matrix.cpp
    matrix/random.cpp
    matrix/scalar.cpp
    matrix/vector.cpp
    matrix/view.cpp)

target_link_libraries(
    lazuli_tests
    PRIVATE lazuli::lazuli
            lazuli_naive
            Catch2::Catch2WithMain)
target_include_directories(lazuli_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
lazuli_set_warnings(lazuli_tests)

# One ctest entry per TEST_CASE, discovered at build time.
include(Catch)
catch_discover_tests(lazuli_tests)

# The public headers must remain usable without exceptions, and the
# probe doubles as a check that the umbrella is self-sufficient.
add_library(lazuli_public_surface STATIC public_surface.cpp)
target_link_libraries(lazuli_public_surface PRIVATE lazuli::lazuli)
target_include_directories(
    lazuli_public_surface
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
lazuli_set_warnings(lazuli_public_surface)
target_compile_options(lazuli_public_surface PRIVATE -fno-exceptions)

# Optional external validation. It needs the benchmark validators, Python 3,
# NumPy and SciPy; when any of those are missing the tests are not registered.
if(LAZULI_VALIDATE_NUMPY)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(NOT Python3_Interpreter_FOUND)
        message(WARNING "LAZULI_VALIDATE_NUMPY: Python 3 was not found")
    elseif(NOT LAZULI_BUILD_BENCH)
        message(WARNING "LAZULI_VALIDATE_NUMPY needs LAZULI_BUILD_BENCH")
    else()
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import numpy, scipy"
            RESULT_VARIABLE lazuli_validation_python
            OUTPUT_QUIET ERROR_QUIET)
        if(lazuli_validation_python EQUAL 0)
            add_test(
                NAME validation:matmul
                COMMAND
                    ${Python3_EXECUTABLE}
                    ${PROJECT_SOURCE_DIR}/tools/validate_matmul.py
                    --bench ${PROJECT_BINARY_DIR}/bench/tools/validate_matmul
                    --size 256 --seed 0)
            add_test(
                NAME validation:decomp
                COMMAND
                    ${Python3_EXECUTABLE}
                    ${PROJECT_SOURCE_DIR}/tools/validate_decomp.py
                    --bench ${PROJECT_BINARY_DIR}/bench/tools/validate_decomp
                    --size 256 --seed 0)
            set_tests_properties(
                validation:matmul validation:decomp
                PROPERTIES LABELS validation TIMEOUT 300)
        else()
            message(
                WARNING
                    "LAZULI_VALIDATE_NUMPY: NumPy/SciPy not importable")
        endif()
    endif()
endif()
