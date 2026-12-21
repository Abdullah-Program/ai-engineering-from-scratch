"""Phase 1, Lesson 03 — Matrix Transformations exercises.

Covers all 3 exercises from docs/en.md while keeping transformations.py untouched.
"""

import math
import numpy as np

from transformations import (
    det_2x2,
    eigenvalues_2x2,
    fmt,
    mat_mul,
    mat_vec_mul,
    rotation_2d,
    scaling_2d,
    shearing_2d,
)


def dist(p, q):
    return math.hypot(q[0] - p[0], q[1] - p[1])


def pairwise_distances(points):
    """Return the 4 side lengths + 2 diagonal lengths for a 4-corner polygon."""
    return {
        "side_01": dist(points[0], points[1]),
        "side_12": dist(points[1], points[2]),
        "side_23": dist(points[2], points[3]),
        "side_30": dist(points[3], points[0]),
        "diag_02": dist(points[0], points[2]),
        "diag_13": dist(points[1], points[3]),
    }


# Exercise 1: Rotation, scaling, and shearing on a unit square
def exercise_1():
    print("=== Exercise 1: Unit Square Transformations ===")
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    labels = ["p0(0,0)", "p1(1,0)", "p2(1,1)", "p3(0,1)"]

    transforms = [
        ("Rotate 45 deg", rotation_2d(math.radians(45))),
        ("Scale (2.0, 0.5)", scaling_2d(2.0, 0.5)),
        ("Shear (kx=0.5, ky=0.0)", shearing_2d(0.5, 0.0)),
    ]

    orig_dists = pairwise_distances(square)
    for name, mat in transforms:
        transformed = [mat_vec_mul(mat, pt) for pt in square]
        print(f"\n{name} (det={det_2x2(mat):.4f}):")
        for label, before, after in zip(labels, square, transformed):
            print(f"  {label} -> {fmt(after)}")

        if name.startswith("Rotate"):
            new_dists = pairwise_distances(transformed)
            print("  Distance preservation check (4 sides + 2 diagonals):")
            for k in orig_dists:
                assert math.isclose(orig_dists[k], new_dists[k], abs_tol=1e-9)
                print(f"    {k}: {orig_dists[k]:.6f} -> {new_dists[k]:.6f} (OK)")


# Exercise 2: Eigenvalues of [[4, 2], [1, 3]] by hand, from scratch, and NumPy
def exercise_2():
    print("\n=== Exercise 2: Eigenvalues of [[4, 2], [1, 3]] ===")
    A = [[4, 2], [1, 3]]
    trace = A[0][0] + A[1][1]
    det = det_2x2(A)
    print(f"Characteristic equation: lambda^2 - {trace}*lambda + {det} = 0")
    print("Factored: (lambda - 5)(lambda - 2) = 0  =>  hand solution: 5, 2")

    scratch_vals = sorted(eigenvalues_2x2(A), reverse=True)
    np_raw = np.linalg.eigvals(np.array(A, dtype=float))
    assert np.allclose(np_raw.imag, 0.0, atol=1e-9)
    np_vals = sorted(np_raw.real.tolist(), reverse=True)

    print(f"From-scratch eigenvalues_2x2: {[round(v, 6) for v in scratch_vals]}")
    print(f"NumPy eigvals:                {[round(v, 6) for v in np_vals]}")

    assert math.isclose(sum(scratch_vals), trace, abs_tol=1e-9)
    assert math.isclose(scratch_vals[0] * scratch_vals[1], det, abs_tol=1e-9)
    assert math.isclose(scratch_vals[0], 5.0, abs_tol=1e-9)
    assert math.isclose(scratch_vals[1], 2.0, abs_tol=1e-9)
    for sv, nv in zip(scratch_vals, np_vals):
        assert math.isclose(sv, nv, abs_tol=1e-9)
    print("Verified: sum == trace (7), product == det (10), matches NumPy.")


# Exercise 3: Compose rotate(30) -> scale(1.5, 0.8) -> shear(kx=0.3) on 8 circle points
def exercise_3():
    print("\n=== Exercise 3: Composed 3-Transform on Unit Circle ===")
    R = rotation_2d(math.radians(30))
    S = scaling_2d(1.5, 0.8)
    Sh = shearing_2d(0.3, 0.0)

    # Apply R first, then S, then Sh  =>  M = Sh @ S @ R
    M = mat_mul(Sh, mat_mul(S, R))

    print(f"Before -> After (8 points on unit circle):")
    for i in range(8):
        angle = i * (2 * math.pi / 8)
        pt = [math.cos(angle), math.sin(angle)]
        out = mat_vec_mul(M, pt)
        print(f"  {i * 45:3d} deg: {fmt(pt)} -> {fmt(out)}")

    det_r = det_2x2(R)
    det_s = det_2x2(S)
    det_sh = det_2x2(Sh)
    det_composed = det_2x2(M)
    det_product = det_sh * det_s * det_r

    print(f"\ndet(R) = {det_r:.6f}, det(S) = {det_s:.6f}, det(Sh) = {det_sh:.6f}")
    print(f"det(Sh @ S @ R)       = {det_composed:.6f}")
    print(f"det(Sh)*det(S)*det(R) = {det_product:.6f}")

    assert math.isclose(det_composed, 1.2, abs_tol=1e-9)
    assert math.isclose(det_composed, det_product, abs_tol=1e-9)
    print("Verified: det(composition) == product of determinants == 1.2.")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    print("\nAll 3 exercises passed!")
