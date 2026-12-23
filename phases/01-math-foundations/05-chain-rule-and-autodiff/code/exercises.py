"""Phase 1, Lesson 05 — Chain Rule & Autodiff exercises.

Covers all 4 exercises from docs/en.md while keeping autodiff.py untouched.
Run with ../.venv/bin/python to include the PyTorch verification in Exercise 3.
"""

import math

from autodiff import Value


# Exercise 1: Verify __pow__ gradient d/dx (x^3) at x=2 == 12.0
def exercise_1():
    print("=== Exercise 1: Power Rule via Value.__pow__ ===")
    x = Value(2.0)
    y = x ** 3
    y.backward()

    print(f"x = {x.data}, y = x^3 = {y.data}, dy/dx = {x.grad}")
    assert math.isclose(y.data, 8.0, abs_tol=1e-9)
    assert math.isclose(x.grad, 12.0, abs_tol=1e-9)
    print("PASSED")


# Exercise 2: Verify tanh'(0) == 1 and tanh'(2) ~= 0.0707 against finite diff
def exercise_2():
    print("\n=== Exercise 2: tanh Derivative Verification ===")
    h = 1e-6
    for val, expected in [(0.0, 1.0), (2.0, 0.07065082485316443)]:
        x = Value(val)
        y = x.tanh()
        y.backward()

        num_grad = (math.tanh(val + h) - math.tanh(val - h)) / (2 * h)
        diff = abs(x.grad - num_grad)
        print(
            f"  x={val:3.1f}: autodiff={x.grad:.8f}, "
            f"finite_diff={num_grad:.8f}, diff={diff:.2e}"
        )
        assert math.isclose(x.grad, expected, abs_tol=1e-6)
        assert diff < 1e-6
    print("PASSED")


# Exercise 3: Single neuron y = relu(w1*x1 + w2*x2 + b) vs PyTorch
def _run_neuron(w1_v, x1_v, w2_v, x2_v, b_v, label):
    w1, x1 = Value(w1_v), Value(x1_v)
    w2, x2 = Value(w2_v), Value(x2_v)
    b = Value(b_v)
    y = (w1 * x1 + w2 * x2 + b).relu()
    y.backward()

    grads = {
        "w1": w1.grad,
        "x1": x1.grad,
        "w2": w2.grad,
        "x2": x2.grad,
        "b": b.grad,
    }
    print(f"  [{label}] y={y.data:.4f} | grads={grads}")

    # Hand-check
    pre_act = w1_v * x1_v + w2_v * x2_v + b_v
    if pre_act > 0:
        expected = {"w1": x1_v, "x1": w1_v, "w2": x2_v, "x2": w2_v, "b": 1.0}
    else:
        expected = {"w1": 0.0, "x1": 0.0, "w2": 0.0, "x2": 0.0, "b": 0.0}
    for k in expected:
        assert math.isclose(grads[k], expected[k], abs_tol=1e-9)

    try:
        import torch
    except ImportError:
        print("    (PyTorch not installed in this venv — run with ../.venv to compare.)")
        return

    tw1 = torch.tensor(w1_v, requires_grad=True)
    tx1 = torch.tensor(x1_v, requires_grad=True)
    tw2 = torch.tensor(w2_v, requires_grad=True)
    tx2 = torch.tensor(x2_v, requires_grad=True)
    tb = torch.tensor(b_v, requires_grad=True)
    ty = torch.relu(tw1 * tx1 + tw2 * tx2 + tb)
    ty.backward()

    torch_grads = {
        "w1": tw1.grad.item(),
        "x1": tx1.grad.item(),
        "w2": tw2.grad.item(),
        "x2": tx2.grad.item(),
        "b": tb.grad.item(),
    }
    print(f"    PyTorch match: {torch_grads}")
    for k in grads:
        assert math.isclose(grads[k], torch_grads[k], abs_tol=1e-6)


def exercise_3():
    print("\n=== Exercise 3: Single Neuron vs PyTorch ===")
    # Active neuron: 0.5*2 + (-1.5)*1 + 1.0 = +0.5 > 0
    _run_neuron(0.5, 2.0, -1.5, 1.0, 1.0, "active")
    # Dead neuron: 0.5*2 + (-1.5)*1 + (-2.0) = -2.5 < 0
    _run_neuron(0.5, 2.0, -1.5, 1.0, -2.0, "dead")
    print("PASSED")


# Exercise 4: Forward-mode autodiff using Dual numbers
class Dual:
    def __init__(self, val, deriv=0.0):
        self.val = float(val)
        self.deriv = float(deriv)

    def __repr__(self):
        return f"Dual(val={self.val:.4f}, deriv={self.deriv:.4f})"

    @staticmethod
    def _wrap(other):
        return other if isinstance(other, Dual) else Dual(other, 0.0)

    def __add__(self, other):
        o = self._wrap(other)
        return Dual(self.val + o.val, self.deriv + o.deriv)

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return Dual(-self.val, -self.deriv)

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __rsub__(self, other):
        return self._wrap(other) + (-self)

    def __mul__(self, other):
        o = self._wrap(other)
        return Dual(self.val * o.val, self.deriv * o.val + self.val * o.deriv)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __pow__(self, n):
        return Dual(self.val ** n, n * (self.val ** (n - 1)) * self.deriv)

    def relu(self):
        return Dual(self.val, self.deriv) if self.val > 0 else Dual(0.0, 0.0)

    def tanh(self):
        t = math.tanh(self.val)
        return Dual(t, (1.0 - t ** 2) * self.deriv)

    def exp(self):
        e = math.exp(self.val)
        return Dual(e, e * self.deriv)

    def log(self):
        return Dual(math.log(self.val), (1.0 / self.val) * self.deriv)


def exercise_4():
    print("\n=== Exercise 4: Forward-Mode (Dual) vs Reverse-Mode (Value) ===")

    def expr(x):
        return (x ** 3 + 2 * x + 1).tanh()

    x_val = 0.5

    # Forward mode: seed derivative = 1.0
    d_out = expr(Dual(x_val, 1.0))

    # Reverse mode: call backward()
    v_in = Value(x_val)
    v_out = expr(v_in)
    v_out.backward()

    # Finite difference sanity check
    h = 1e-6
    num = (expr(x_val + h).val if False else math.tanh((x_val + h) ** 3 + 2 * (x_val + h) + 1)
           - math.tanh((x_val - h) ** 3 + 2 * (x_val - h) + 1)) / (2 * h)

    print(f"  f(0.5)   -> Dual: {d_out.val:.8f} | Value: {v_out.data:.8f}")
    print(f"  f'(0.5)  -> Dual: {d_out.deriv:.8f} | Value: {v_in.grad:.8f} | Num: {num:.8f}")

    assert math.isclose(d_out.val, v_out.data, abs_tol=1e-9)
    assert math.isclose(d_out.deriv, v_in.grad, abs_tol=1e-9)
    assert math.isclose(d_out.deriv, num, abs_tol=1e-6)
    print("PASSED")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    exercise_4()
    print("\nAll 4 exercises passed!")
