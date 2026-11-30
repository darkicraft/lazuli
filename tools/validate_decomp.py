#!/usr/bin/env python3
"""Validate the decompositions against NumPy's LAPACK-backed linalg.

Generates well-conditioned inputs, writes them in lazuli's binary format, runs the
validate_decomp tool on each one, and compares the result with NumPy.

    .venv/bin/python tools/validate_decomp.py --size 256 --seed 0
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
from scipy.linalg import lu as scipy_lu
from scipy.linalg import qr as scipy_qr

HEADER = struct.Struct("<4sHBBQQ")
MAGIC = b"LZLI"
VERSION = 1
TAG_FLOAT64 = 2
HEADER_SIZE = HEADER.size


def write_matrix(path: pathlib.Path, matrix: np.ndarray) -> None:
    data = np.ascontiguousarray(matrix, dtype="<f8")
    rows, cols = data.shape
    with open(path, "wb") as stream:
        stream.write(HEADER.pack(MAGIC, VERSION, TAG_FLOAT64, 0, rows, cols))
        stream.write(data.tobytes(order="C"))


def read_matrix(path: pathlib.Path) -> np.ndarray:
    with open(path, "rb") as stream:
        header = HEADER.unpack(stream.read(HEADER_SIZE))
        magic, version, tag, _reserved, rows, cols = header
        if magic != MAGIC:
            raise ValueError(f"{path}: not a lazuli file")
        if version != VERSION:
            raise ValueError(f"{path}: unsupported version {version}")
        if tag != TAG_FLOAT64:
            raise ValueError(f"{path}: expected float64, got tag {tag}")
        payload = stream.read(rows * cols * 8)
        if len(payload) != rows * cols * 8:
            raise ValueError(f"{path}: truncated payload")
    return np.frombuffer(payload, dtype="<f8").reshape(rows, cols).copy()


def run_tool(bench: pathlib.Path, arguments: list[str]) -> None:
    command = [str(bench.resolve()), *arguments]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{' '.join(command)} failed: {detail}")


def compare(name: str, actual: np.ndarray, expected: np.ndarray, tolerance: float) -> bool:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        print(f"{name}: shape mismatch {actual.shape} vs {expected.shape}", file=sys.stderr)
        return False
    difference = np.abs(actual - expected)
    scale = float(np.linalg.norm(expected))
    relative = float(np.linalg.norm(difference) / scale) if scale else float(
        np.linalg.norm(difference)
    )
    print(f"{name}: max_abs={difference.max():.3e} relative={relative:.3e}")
    return relative <= tolerance


def compare_scalar(name: str, actual: float, expected: float, tolerance: float) -> bool:
    relative = abs(actual - expected) / max(1.0, abs(expected))
    print(f"{name}: actual={actual:.6e} expected={expected:.6e} relative={relative:.3e}")
    return relative <= tolerance


def require_shape(name: str, actual: np.ndarray, shape: tuple[int, ...]) -> bool:
    if actual.shape != shape:
        print(f"{name}: shape mismatch {actual.shape} vs {shape}", file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--bench",
        type=pathlib.Path,
        default=pathlib.Path("build/bench/tools/validate_decomp"),
    )
    parser.add_argument("--keep", action="store_true", help="keep the generated files")
    options = parser.parse_args()

    if not options.bench.is_file():
        print(f"validator binary not found: {options.bench}", file=sys.stderr)
        return 2
    if options.size < 2:
        print("--size must be at least 2", file=sys.stderr)
        return 2

    rng = np.random.default_rng(options.seed)
    n = options.size
    base = rng.uniform(-1.0, 1.0, (n, n))
    a = base + n * np.eye(n)
    spd = base @ base.T + n * np.eye(n)
    symmetric = base + base.T
    tall = rng.uniform(-1.0, 1.0, (n + 32, n))
    b = rng.uniform(-1.0, 1.0, n)
    det_matrix = np.eye(n) + 0.01 * base

    workdir = pathlib.Path(tempfile.mkdtemp(prefix="lazuli-decomp-"))
    paths = {
        "a": workdir / "a.lzm",
        "spd": workdir / "spd.lzm",
        "symmetric": workdir / "symmetric.lzm",
        "tall": workdir / "tall.lzm",
        "b": workdir / "b.lzm",
        "det": workdir / "det.lzm",
    }
    write_matrix(paths["a"], a)
    write_matrix(paths["spd"], spd)
    write_matrix(paths["symmetric"], symmetric)
    write_matrix(paths["tall"], tall)
    write_matrix(paths["b"], b.reshape(-1, 1))
    write_matrix(paths["det"], det_matrix)

    tolerance = 1e-9
    passed = True
    print(f"validate_decomp: n={n} seed={options.seed}")

    try:
        # LU: P A = L U.
        lu_l = workdir / "lu_l.lzm"
        lu_u = workdir / "lu_u.lzm"
        lu_pivots = workdir / "lu_pivots.txt"
        run_tool(
            options.bench,
            [
                "lu",
                str(paths["a"]),
                "--l",
                str(lu_l),
                "--u",
                str(lu_u),
                "--pivots",
                str(lu_pivots),
            ],
        )
        lower = read_matrix(lu_l)
        upper = read_matrix(lu_u)
        pivots = np.loadtxt(lu_pivots, dtype=np.int64, ndmin=1)
        passed &= require_shape("lu.lower.shape", lower, (n, n))
        passed &= require_shape("lu.upper.shape", upper, (n, n))
        if pivots.size != n or not np.array_equal(np.sort(pivots), np.arange(n)):
            print("lu.pivots: not a permutation of the rows", file=sys.stderr)
            passed = False
        else:
            passed &= compare("lu.reconstruction", lower @ upper, a[pivots, :], tolerance)

            # LAPACK reference: A = P L U, so P^T A = L U.
            permutation, lower_ref, upper_ref = scipy_lu(a)
            if not np.array_equal(a[pivots, :], permutation.T @ a):
                print("lu.reference.permutation: pivots disagree with LAPACK", file=sys.stderr)
                passed = False
            passed &= compare("lu.reference.lower", lower, lower_ref, tolerance)
            passed &= compare("lu.reference.upper", upper, upper_ref, tolerance)
        passed &= compare("lu.lower", lower, np.tril(lower), tolerance)
        passed &= compare("lu.upper", upper, np.triu(upper), tolerance)

        # Cholesky: L L^T = A, and NumPy's L is unique for an SPD matrix.
        cholesky_l = workdir / "cholesky_l.lzm"
        run_tool(
            options.bench,
            ["cholesky", str(paths["spd"]), "--output", str(cholesky_l)],
        )
        lower = read_matrix(cholesky_l)
        passed &= require_shape("cholesky.lower.shape", lower, (n, n))
        passed &= compare("cholesky.reconstruction", lower @ lower.T, spd, tolerance)
        passed &= compare("cholesky.reference", lower, np.linalg.cholesky(spd), tolerance)

        # QR: Q R = A, Q^T Q = I.
        qr_q = workdir / "qr_q.lzm"
        qr_r = workdir / "qr_r.lzm"
        run_tool(
            options.bench,
            [
                "qr",
                str(paths["tall"]),
                "--q",
                str(qr_q),
                "--r",
                str(qr_r),
            ],
        )
        q = read_matrix(qr_q)
        r = read_matrix(qr_r)
        passed &= require_shape("qr.q.shape", q, (tall.shape[0], tall.shape[0]))
        passed &= require_shape("qr.r.shape", r, tall.shape)
        passed &= compare("qr.reconstruction", q @ r, tall, tolerance)
        passed &= compare(
            "qr.orthogonality", q.T @ q, np.eye(tall.shape[0]), tolerance
        )
        passed &= compare("qr.triangular", r, np.triu(r), tolerance)

        # LAPACK reference. Signs are free per Householder column, so align them before
        # comparing the factors.
        q_ref, r_ref = scipy_qr(tall, mode="full")
        diagonal_signs = np.sign(np.diag(r)) * np.sign(np.diag(r_ref))
        diagonal_signs[diagonal_signs == 0] = 1.0
        signs = np.ones(tall.shape[0])
        signs[:n] = diagonal_signs
        passed &= compare("qr.reference.q", q * signs, q_ref, tolerance)
        passed &= compare("qr.reference.r", signs[:, None] * r, r_ref, tolerance)

        # Jacobi eigenvalues of a symmetric matrix.
        eigenvalues = workdir / "eigenvalues.lzm"
        run_tool(
            options.bench,
            ["eigenvalues", str(paths["symmetric"]), "--output", str(eigenvalues)],
        )
        value_matrix = read_matrix(eigenvalues)
        passed &= require_shape("eigenvalues.shape", value_matrix, (n, 1))
        values = value_matrix.reshape(-1)
        expected = np.linalg.eigvalsh(symmetric)
        passed &= compare("eigenvalues.reference", np.sort(values), expected, tolerance)

        # Solve A x = b.
        solution = workdir / "solution.lzm"
        run_tool(
            options.bench,
            [
                "solve",
                str(paths["a"]),
                str(paths["b"]),
                "--output",
                str(solution),
            ],
        )
        solution_matrix = read_matrix(solution)
        passed &= require_shape("solve.shape", solution_matrix, (n, 1))
        x = solution_matrix.reshape(-1)
        expected = np.linalg.solve(a, b)
        passed &= compare("solve.reference", x, expected, tolerance)
        residual = np.linalg.norm(a @ x - b) / np.linalg.norm(b)
        print(f"solve.residual: {residual:.3e}")
        passed &= residual <= tolerance

        # Determinant on a matrix whose determinant does not overflow.
        determinant = workdir / "det.lzm"
        run_tool(
            options.bench,
            ["det", str(paths["det"]), "--output", str(determinant)],
        )
        det_values = read_matrix(determinant).reshape(-1)
        if det_values.size != 1:
            print(f"det.shape: expected one value, got {det_values.size}", file=sys.stderr)
            passed = False
        else:
            expected_det = float(np.linalg.det(det_matrix))
            passed &= compare_scalar(
                "det.reference", float(det_values[0]), expected_det, tolerance
            )

        # Inverse: A^-1 A = I.
        inverse = workdir / "inverse.lzm"
        run_tool(
            options.bench,
            ["inverse", str(paths["a"]), "--output", str(inverse)],
        )
        actual_inverse = read_matrix(inverse)
        passed &= require_shape("inverse.shape", actual_inverse, (n, n))
        passed &= compare(
            "inverse.reconstruction", a @ actual_inverse, np.eye(n), tolerance
        )
        passed &= compare(
            "inverse.reference", actual_inverse, np.linalg.inv(a), tolerance
        )
    except (RuntimeError, ValueError) as failure:
        print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    finally:
        if options.keep:
            print(f"kept: {workdir}")
        else:
            for path in workdir.iterdir():
                path.unlink(missing_ok=True)
            workdir.rmdir()

    if not passed:
        print("FAIL: decompositions disagree with NumPy", file=sys.stderr)
        return 1
    print("PASS: decompositions agree with NumPy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
