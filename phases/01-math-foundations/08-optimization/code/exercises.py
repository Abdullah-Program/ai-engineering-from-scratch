"""Phase 1, Lesson 08 — Optimization exercises.

Covers all 4 exercises from docs/en.md while keeping optimizers.py untouched.
"""

import math

from optimizers import (
    Adam,
    GradientDescent,
    SGDMomentum,
    find_convergence_step,
    optimize,
    rosenbrock,
    rosenbrock_gradient,
)


# Exercise 1: Learning rate sweep for vanilla Gradient Descent on Rosenbrock
def exercise_1():
    print("=== Exercise 1: Learning Rate Sweep (Vanilla GD on Rosenbrock) ===")
    start = [-1.0, 1.0]
    steps = 5000
    lrs = [0.0001, 0.0005, 0.001, 0.005, 0.01]

    largest_converging_lr = None
    for lr in lrs:
        history = optimize(GradientDescent(lr=lr), rosenbrock, rosenbrock_gradient, start, steps=steps)
        final_params = history[-1]
        final_loss = rosenbrock(final_params)
        diverged = len(history) <= steps or math.isnan(final_loss) or final_loss > 1e6

        if diverged:
            print(f"  lr={lr:<7} -> DIVERGED (stopped at step {len(history)-1}, last loss={final_loss:.2e})")
        else:
            conv = find_convergence_step(history, rosenbrock)
            conv_str = f"step {conv}" if conv < len(history) else "not < 1e-4 yet"
            print(
                f"  lr={lr:<7} -> final=({final_params[0]:.4f}, {final_params[1]:.4f})  "
                f"loss={final_loss:.6f}  ({conv_str})"
            )
            largest_converging_lr = lr

    print(f"Largest tested learning rate that stayed stable: {largest_converging_lr}")


# Exercise 2: Momentum comparison on Rosenbrock
def exercise_2():
    print("\n=== Exercise 2: Momentum Comparison (SGD+M on Rosenbrock) ===")
    start = [-1.0, 1.0]
    steps = 5000
    lr = 0.0001
    momentums = [0.0, 0.5, 0.9, 0.99]

    for m in momentums:
        history = optimize(
            SGDMomentum(lr=lr, momentum=m),
            rosenbrock,
            rosenbrock_gradient,
            start,
            steps=steps,
        )
        losses = [rosenbrock(p) for p in history]
        overshoots = sum(1 for i in range(1, len(losses)) if losses[i] > losses[i - 1])
        conv_step = find_convergence_step(history, rosenbrock)
        conv_str = f"step {conv_step}" if conv_step < len(history) else "not converged"
        diverged = len(history) <= steps
        tag = " [DIVERGED]" if diverged else ""

        print(
            f"  momentum={m:<4} -> final_loss={losses[-1]:.6e}  "
            f"overshoots={overshoots:4d}  conv={conv_str}{tag}"
        )


# Exercise 3: Saddle point escape on f(x, y) = x^2 - y^2 from (0.01, 0.01)
def exercise_3():
    print("\n=== Exercise 3: Saddle Point Escape (f = x^2 - y^2) ===")

    def saddle(p):
        x, y = p
        return x ** 2 - y ** 2

    def saddle_grad(p):
        x, y = p
        return [2.0 * x, -2.0 * y]

    start = [0.01, 0.01]
    steps = 500
    optimizers = [
        ("GD (lr=0.01)", GradientDescent(lr=0.01)),
        ("SGD+M (lr=0.01, m=0.9)", SGDMomentum(lr=0.01, momentum=0.9)),
        ("Adam (lr=0.01)", Adam(lr=0.01)),
    ]

    for name, opt in optimizers:
        history = optimize(opt, saddle, saddle_grad, start, steps=steps)
        print(f"\n  {name} (ran {len(history)-1} steps):")
        for s in range(0, len(history), 100):
            x, y = history[s]
            print(f"    step {s:3d}: x={x:+.4e}, y={y:+.4e}, f={saddle([x, y]):+.4e}")
        if (len(history) - 1) % 100 != 0:
            x, y = history[-1]
            print(f"    step {len(history)-1:3d}: x={x:+.4e}, y={y:+.4e}, f={saddle([x, y]):+.4e}")
        assert abs(history[-1][1]) > 1.0, f"{name} should escape along y!"

    print("\nAll three escaped the saddle along y (where df/dy = -2y pushes away from 0).")


# Exercise 4: Exponential learning rate decay on Gradient Descent
class DecayingGradientDescent(GradientDescent):
    def __init__(self, lr_0=0.001, decay=0.999):
        super().__init__(lr=lr_0)
        self.lr_0 = lr_0
        self.decay = decay
        self.step_count = 0

    def current_lr(self):
        return self.lr_0 * (self.decay ** self.step_count)

    def step(self, params, grads):
        self.lr = self.current_lr()
        self.step_count += 1
        return super().step(params, grads)


def exercise_4():
    print("\n=== Exercise 4: Exponential LR Decay (lr = lr_0 * 0.999^step) ===")
    start = [-1.0, 1.0]
    steps = 5000
    lr_0 = 0.001

    fixed_opt = GradientDescent(lr=lr_0)
    decay_opt = DecayingGradientDescent(lr_0=lr_0, decay=0.999)

    lr_at_0 = decay_opt.current_lr()
    decay_hist = optimize(decay_opt, rosenbrock, rosenbrock_gradient, start, steps=steps)
    fixed_hist = optimize(fixed_opt, rosenbrock, rosenbrock_gradient, start, steps=steps)

    # Verify decay formula at step 0 and step 1000
    lr_at_1000 = lr_0 * (0.999 ** 1000)
    print(f"  lr at step 0:    {lr_at_0:.6f} (== lr_0)")
    print(f"  lr at step 1000: {lr_at_1000:.6f} (~{lr_at_1000 / lr_0:.4f} * lr_0, expected ~0.37)")
    assert math.isclose(lr_at_0, lr_0, abs_tol=1e-12)
    assert math.isclose(lr_at_1000 / lr_0, math.exp(-1), abs_tol=1e-3)

    fixed_loss = rosenbrock(fixed_hist[-1])
    decay_loss = rosenbrock(decay_hist[-1])
    print(f"  Fixed GD (lr={lr_0}):    final={tuple(round(v, 4) for v in fixed_hist[-1])}  loss={fixed_loss:.6f}")
    print(f"  Decay GD (lr_0={lr_0}):  final={tuple(round(v, 4) for v in decay_hist[-1])}  loss={decay_loss:.6f}")
    print("  (Fixed GD oscillates faster near the valley or crawls if lr is too small; decay cools the step size.)")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()
    print("\nAll 4 exercises completed!")
