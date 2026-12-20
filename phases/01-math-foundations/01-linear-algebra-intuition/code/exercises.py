"""Phase 1, Lesson 01 — Linear Algebra Intuition exercises.

Covers all 6 exercises from docs/en.md while keeping vectors.py untouched.
"""

import math
import random

from vectors import Matrix, Vector, gram_schmidt


# Exercise 1: Vector.angle_between(other) returning angle in degrees
class ExerciseVector(Vector):
    def angle_between(self, other):
        cos_theta = self.cosine_similarity(other)
        # Clamp for floating-point safety before acos (e.g., 1.0000000000000002)
        cos_theta = max(-1.0, min(1.0, cos_theta))
        return math.degrees(math.acos(cos_theta))


def exercise_1():
    print("=== Exercise 1: angle_between ===")
    v1 = ExerciseVector([1, 0])
    v2 = ExerciseVector([0, 1])
    v3 = ExerciseVector([1, 1])
    v4 = ExerciseVector([-1, 0])

    print(f"angle({v1}, {v2}) = {v1.angle_between(v2):.2f} deg")
    print(f"angle({v1}, {v1}) = {v1.angle_between(v1):.2f} deg")
    print(f"angle({v1}, {v3}) = {v1.angle_between(v3):.2f} deg")
    print(f"angle({v1}, {v4}) = {v1.angle_between(v4):.2f} deg")

    assert math.isclose(v1.angle_between(v2), 90.0, abs_tol=1e-9)
    assert math.isclose(v1.angle_between(v1), 0.0, abs_tol=1e-9)
    assert math.isclose(v1.angle_between(v3), 45.0, abs_tol=1e-9)
    assert math.isclose(v1.angle_between(v4), 180.0, abs_tol=1e-9)


# Exercise 2: 2D scaling matrix (2x in x, 3x in y) applied to [1, 1]
def exercise_2():
    print("\n=== Exercise 2: 2D Scaling Matrix ===")
    scale = Matrix([[2, 0], [0, 3]])
    point = Vector([1, 1])
    scaled = scale @ point

    print(f"Scaling matrix: {scale}")
    print(f"Original: {point} -> Scaled: {scaled}")
    assert scaled.components == [2, 3]


# Exercise 3: Most similar pair among 5 random 50D word-like vectors
def exercise_3():
    print("\n=== Exercise 3: Cosine Similarity Search (5 x 50D) ===")
    random.seed(42)
    vectors = [
        Vector([random.gauss(0, 1) for _ in range(50)])
        for _ in range(5)
    ]

    # Sanity check: a vector's cosine similarity with itself must be 1.0
    self_sim = vectors[0].cosine_similarity(vectors[0])
    print(f"Sanity check self-similarity(v0, v0) = {self_sim:.6f}")
    assert math.isclose(self_sim, 1.0, abs_tol=1e-9)

    best_pair = None
    best_sim = -float("inf")
    pair_count = 0

    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sim = vectors[i].cosine_similarity(vectors[j])
            pair_count += 1
            print(f"  cos(v{i}, v{j}) = {sim:+.4f}")
            if sim > best_sim:
                best_sim = sim
                best_pair = (i, j)

    print(f"Checked {pair_count} pairs. Most similar: v{best_pair[0]} & v{best_pair[1]} ({best_sim:+.4f})")
    assert pair_count == 10


# Exercise 4: Verify Gram-Schmidt output is orthonormal (tol = 1e-9)
def exercise_4():
    print("\n=== Exercise 4: Verify Gram-Schmidt Orthonormality ===")
    tol = 1e-9
    inputs = [Vector([1, 1, 0]), Vector([1, 0, 1]), Vector([0, 1, 1])]
    basis = gram_schmidt(inputs)

    assert len(basis) == 3
    for i, u in enumerate(basis):
        mag = u.magnitude()
        print(f"  |u{i+1}| = {mag:.12f}")
        assert abs(mag - 1.0) < tol

    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            dot = basis[i].dot(basis[j])
            print(f"  u{i+1} · u{j+1} = {dot:.12e}")
            assert abs(dot) < tol

    print("All basis vectors have unit length and are mutually orthogonal.")


# Exercise 5: 3x3 matrix with rank 2
def exercise_5():
    print("\n=== Exercise 5: 3x3 Matrix with Rank 2 ===")
    # Row 3 = Row 1 + Row 2 (and Col 3 = Col 1 + Col 2)
    m = Matrix([
        [1, 2, 3],
        [0, 1, 1],
        [1, 3, 4],
    ])
    r = m.rank()
    print(f"Matrix: {m}")
    print(f"Rank: {r}")
    print(
        "Geometric meaning: The 3 columns lie in 3D space, but since col3 = col1 + col2,\n"
        "they only have 2 independent directions — so they span a 2D plane through the origin."
    )
    assert r == 2


# Exercise 6: Project [1, 2, 3] onto [1, 1, 1]
def exercise_6():
    print("\n=== Exercise 6: Projection of [1, 2, 3] onto [1, 1, 1] ===")
    a = Vector([1, 2, 3])
    b = Vector([1, 1, 1])

    proj = a.project_onto(b)
    residual = a - proj
    ortho_check = residual.dot(b)

    print(f"a = {a}")
    print(f"b = {b}")
    print(f"proj_b(a) = {proj}")
    print(f"residual (a - proj) = {residual}")
    print(f"residual · b = {ortho_check:.12e}")
    print(
        "Geometric meaning: [2, 2, 2] is the closest point to [1, 2, 3] on the\n"
        "diagonal line spanned by [1, 1, 1] (every coordinate equals the mean, 2.0).\n"
        "The residual [-1, 0, 1] is perpendicular to [1, 1, 1] — i.e., mean-centered data!"
    )

    assert all(math.isclose(x, 2.0, abs_tol=1e-9) for x in proj.components)
    assert abs(ortho_check) < 1e-9


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()
    exercise_5()
    exercise_6()
    print("\nAll 6 exercises passed!")
