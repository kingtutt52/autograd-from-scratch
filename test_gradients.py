"""Gradient check: compare backprop against brute-force numerical slopes.

If the engine's chain-rule math is right, both methods agree to ~1e-6.
Run: python test_gradients.py
"""
import numpy as np
from autograd import Tensor
from autograd.nn import cross_entropy


def numerical_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; up = f()
        x[i] = old - eps; down = f()
        x[i] = old
        g[i] = (up - down) / (2 * eps)
    return g


def check(name, build):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4, 3)), rng.normal(size=(3, 5))
    A, B = Tensor(a), Tensor(b)
    build(A, B).backward()
    for label, T, raw in (("A", A, a), ("B", B, b)):
        num = numerical_grad(lambda: build(Tensor(a), Tensor(b)).data.item(), raw)
        err = np.abs(num - T.grad).max()
        assert err < 1e-5, f"{name} d/d{label} off by {err}"
    print(f"  ok  {name:<28} max error {err:.1e}")


if __name__ == "__main__":
    print("Gradient checks (backprop vs. numerical):")
    check("matmul + sum", lambda A, B: (A @ B).sum())
    check("relu", lambda A, B: (A @ B).relu().sum())
    check("tanh * broadcast add", lambda A, B: ((A @ B).tanh() + Tensor(np.ones((1, 5)))).sum())
    check("pow + mean", lambda A, B: ((A @ B) ** 2).mean())
    check("exp / log", lambda A, B: ((A @ B).exp() + 1).log().sum())
    check("cross-entropy", lambda A, B: cross_entropy(A @ B, np.array([0, 2, 4, 1])))
    print("All gradients match.")
