"""Phase 1, Lesson 06 — Probability & Distributions exercises.

Covers all 4 exercises from docs/en.md while keeping probability.py untouched.
Run with ../.venv/bin/python to include the PyTorch CrossEntropyLoss check in Exercise 3.
"""

import math
import random

from probability import (
    check_independence,
    cross_entropy_loss,
    joint_to_marginals,
    softmax,
)


# Exercise 1: Inverse transform sampling for Exponential(lambda)
def sample_exponential(lam, n=10000):
    # random.random() is in [0.0, 1.0), so (1.0 - u) is strictly > 0.0
    return [-math.log(1.0 - random.random()) / lam for _ in range(n)]


def exponential_pdf(x, lam):
    return lam * math.exp(-lam * x) if x >= 0 else 0.0


def exercise_1():
    print("=== Exercise 1: Exponential Inverse Transform Sampling ===")
    random.seed(42)
    lam = 2.0
    n = 10000
    samples = sample_exponential(lam, n)

    sample_mean = sum(samples) / n
    sample_var = sum((x - sample_mean) ** 2 for x in samples) / n
    true_mean = 1.0 / lam
    true_var = 1.0 / (lam ** 2)

    print(f"lambda = {lam}, n = {n}")
    print(f"Sample mean = {sample_mean:.4f} (true 1/lambda = {true_mean:.4f})")
    print(f"Sample var  = {sample_var:.4f} (true 1/lambda^2 = {true_var:.4f})")

    # Compare empirical bin density against true PDF
    bin_width = 0.25
    n_bins = 8
    print(f"\n{'Bin':<12} {'Empirical':>10} {'True PDF':>10}  Histogram")
    for b in range(n_bins):
        lo = b * bin_width
        hi = lo + bin_width
        count = sum(1 for x in samples if lo <= x < hi)
        emp_density = count / (n * bin_width)
        mid = (lo + hi) / 2
        true_density = exponential_pdf(mid, lam)
        bar = "#" * int(round(emp_density * 15))
        print(f"[{lo:.2f}, {hi:.2f}) {emp_density:10.4f} {true_density:10.4f}  {bar}")

    assert math.isclose(sample_mean, true_mean, abs_tol=0.05)
    assert math.isclose(sample_var, true_var, abs_tol=0.05)
    print("PASSED")


# Exercise 2: Joint distribution table for two loaded dice
def exercise_2():
    print("\n=== Exercise 2: Joint Distribution of Two Loaded Dice ===")
    # Marginals for two loaded dice (each sums to 1.0)
    die_x = [0.05, 0.10, 0.15, 0.20, 0.20, 0.30]
    die_y = [0.30, 0.20, 0.20, 0.15, 0.10, 0.05]

    # Case A: Independent loaded dice -> P(i, j) = P(X=i) * P(Y=j)
    joint_indep = [[px * py for py in die_y] for px in die_x]
    total_indep = sum(sum(row) for row in joint_indep)
    mx, my = joint_to_marginals(joint_indep)
    is_indep = check_independence(joint_indep, mx, my)

    print(f"Case A (outer product): sum={total_indep:.6f}, independent={is_indep}")
    print(f"  Marginal X: {[round(v, 3) for v in mx]}")
    print(f"  Marginal Y: {[round(v, 3) for v in my]}")
    assert math.isclose(total_indep, 1.0, abs_tol=1e-9)
    assert is_indep is True

    # Case B: Coupled (dependent) dice — preserve sum=1.0 and marginals
    joint_dep = [row[:] for row in joint_indep]
    delta = min(joint_dep[0][5], joint_dep[5][0]) / 2.0
    joint_dep[0][0] += delta
    joint_dep[5][5] += delta
    joint_dep[0][5] -= delta
    joint_dep[5][0] -= delta

    total_dep = sum(sum(row) for row in joint_dep)
    mx2, my2 = joint_to_marginals(joint_dep)
    is_indep_2 = check_independence(joint_dep, mx2, my2)

    print(f"Case B (coupled dice):  sum={total_dep:.6f}, independent={is_indep_2}")
    assert math.isclose(total_dep, 1.0, abs_tol=1e-9)
    assert is_indep_2 is False
    print("PASSED")


# Exercise 3: 5-class cross-entropy loss vs PyTorch nn.CrossEntropyLoss
def exercise_3():
    print("\n=== Exercise 3: 5-Class Cross-Entropy Loss ===")
    logits = [2.0, 0.5, -1.0, 3.0, 0.1]
    target = 3

    probs = softmax(logits)
    ce_from_softmax = -math.log(probs[target])
    ce_from_log_softmax = cross_entropy_loss(logits, target)

    print(f"Logits: {logits}, target={target}")
    print(f"Softmax probs: {[round(p, 4) for p in probs]}")
    print(f"CE via -log(softmax): {ce_from_softmax:.6f}")
    print(f"CE via log_softmax:   {ce_from_log_softmax:.6f}")
    assert math.isclose(ce_from_softmax, ce_from_log_softmax, abs_tol=1e-9)
    assert math.isclose(ce_from_log_softmax, 0.4209, abs_tol=1e-3)

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  (PyTorch not installed in this venv — run with ../.venv to compare.)")
        print("PASSED (without PyTorch)")
        return

    loss_fn = nn.CrossEntropyLoss()
    torch_ce = loss_fn(
        torch.tensor([logits], dtype=torch.float32),
        torch.tensor([target], dtype=torch.long),
    ).item()
    print(f"PyTorch nn.CrossEntropyLoss: {torch_ce:.6f}")
    assert math.isclose(ce_from_log_softmax, torch_ce, abs_tol=1e-6)
    print("PASSED (matches PyTorch!)")


# Exercise 4: Most likely sequence from log probabilities
def best_sequence(named_log_probs):
    """Given list of (name, [log_p, ...]), return (best_name, total_log_p, raw_prob)."""
    best_name = None
    best_log_p = -float("inf")
    for name, log_probs in named_log_probs:
        total = sum(log_probs)
        if total > best_log_p:
            best_log_p = total
            best_name = name
    raw_prob = math.exp(best_log_p) if best_log_p > -745 else 0.0
    return best_name, best_log_p, raw_prob


def exercise_4():
    print("\n=== Exercise 4: Log Probabilities for 50-Word Sequences ===")
    seq_50 = [math.log(0.01)] * 50
    candidates = [
        ("p=0.005 (50 words)", [math.log(0.005)] * 50),
        ("p=0.010 (50 words)", seq_50),
        ("p=0.020 (50 words)", [math.log(0.02)] * 50),
    ]

    # Single 50-word p=0.01 check
    name, total_lp, raw_p = best_sequence([("p=0.010 (50 words)", seq_50)])
    print(f"Single sequence ({name}):")
    print(f"  Total log prob = {total_lp:.4f} (expected {50 * math.log(0.01):.4f})")
    print(f"  Raw prob       = {raw_p:.2e} (expected 1.00e-100)")
    assert math.isclose(total_lp, 50 * math.log(0.01), abs_tol=1e-9)
    assert math.isclose(raw_p, 1e-100, rel_tol=1e-9)

    # Compare 3 candidate sequences
    winner, win_lp, win_raw = best_sequence(candidates)
    print(f"Most likely of 3 candidates: {winner} (log={win_lp:.4f}, raw={win_raw:.2e})")
    assert winner == "p=0.020 (50 words)"

    # Underflow demo at 200 words
    long_seq = [math.log(0.01)] * 200
    _, long_lp, long_raw = best_sequence([("p=0.010 (200 words)", long_seq)])
    print(f"At 200 words: log prob = {long_lp:.4f} (finite!), raw prob = {long_raw} (underflowed)")
    assert long_raw == 0.0
    print("PASSED")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()
    print("\nAll 4 exercises passed!")
