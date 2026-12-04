"""Neural-network building blocks built only on autograd.Tensor."""
import numpy as np
from .engine import Tensor


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def __call__(self, x):
        return self.forward(x)


class Linear(Module):
    def __init__(self, n_in, n_out, rng):
        # He initialisation keeps activations well-scaled through ReLU layers.
        self.W = Tensor(rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out)))
        self.b = Tensor(np.zeros((1, n_out)))

    def forward(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def cross_entropy(logits, targets):
    """Mean negative log-likelihood of integer class targets."""
    n, k = logits.shape
    one_hot = np.zeros((n, k))
    one_hot[np.arange(n), targets] = 1.0
    return -(logits.log_softmax() * Tensor(one_hot, requires_grad=False)).sum() * (1.0 / n)
