# Learn it from the ground up

This guide walks through the code in the order you'd invent it. Read one section, then open the file it points to.

## 1. A neural network is just a function with knobs

Take an 8×8 image, which is 64 numbers. The network multiplies those numbers by a grid of weights, adds a bias, and does that a few times. Out come 10 numbers, one score per digit. The highest score is the guess.

At the start, the weights are random, so the guesses are random. **Training means finding weight values that make the guesses right.** Our network has about 17,000 weights. You can't tune them by hand, and you don't need to.

## 2. Turn "how wrong" into one number

Cross-entropy loss (`nn.cross_entropy`) does this:

1. Softmax turns the 10 scores into probabilities that add up to 1.
2. Look up the probability the network gave the **correct** digit.
3. The loss is −log of that probability.

If the network says the right answer is 99% likely, the loss is about 0.01. If it says 1%, the loss is about 4.6. So a confident wrong answer costs a lot.

Now the whole problem is: **make one number smaller by changing 17,000 knobs.**

## 3. The derivative tells you which way is downhill

For each weight, you'd like to know: if I nudge this weight up a tiny bit, does the loss go up or down, and by how much? That's the partial derivative. Put all 17,000 of them together and you get the **gradient**, an arrow pointing uphill.

Step the other way and the loss drops:

```
weight = weight - learning_rate * gradient
```

That's gradient descent. Picture standing on a foggy hillside: feel the slope under your feet, take a small step downhill, and repeat.

You can see this in `test_gradients.py` → `numerical_grad`. It finds the slope the brute-force way: wiggle one weight, rerun everything, and see how the loss changed. That's correct but needs 17,000 full runs per step. Way too slow.

## 4. Backprop gets every slope in one backward pass

The trick is the chain rule. The network is a chain of simple steps:

```
x → matmul → add bias → relu → matmul → ... → loss
```

Each step knows its own local derivative:

| Op | Forward | Local backward rule |
|---|---|---|
| `a + b` | add | gradient passes through unchanged to both |
| `a * b` | multiply | a gets `b × grad`, b gets `a × grad` |
| `relu(a)` | max(a, 0) | grad passes if a > 0, else 0 |
| `A @ B` | matrix multiply | A gets `grad @ Bᵀ`, B gets `Aᵀ @ grad` |

The chain rule says the slope through a chain is the product of the local slopes along it. So start at the loss with gradient 1, walk backward through the chain, and at each step multiply by the local rule. One backward pass gives every weight's gradient, at about the cost of one forward pass.

**Open `autograd/engine.py`.** Every op does two things:

1. It computes its output (the forward pass).
2. It attaches a small `_backward` function holding its local rule.

Then `Tensor.backward()`:

1. Sorts the graph so every node comes after its inputs (topological sort).
2. Sets the loss's gradient to 1.
3. Calls each node's `_backward` in reverse order.

That's backpropagation. PyTorch does the same thing, plus GPUs and many more ops.

**Why `+=` and not `=`?** If a value is used in two places, its gradient is the sum of both paths. Accumulating is how the chain rule handles branches.

## 5. Proving the math is right

`test_gradients.py` compares backprop's answer with the brute-force slope for every op. They agree to about 0.000000001. That's how you know the engine is correct and not just plausible. Real framework developers check gradients this way.

## 6. The layers

**Open `autograd/nn.py`.**

- `Linear` computes `x @ W + b`. Each output is a weighted vote over all inputs.
- `ReLU` does `max(0, x)`. Without it, stacked linear layers collapse into one linear layer, which can only draw straight lines. ReLU adds the bends that let the network draw complex shapes.
- `Sequential` chains layers together.

**He initialization.** Random weights are scaled by √(2 / inputs). Too large and the signals blow up layer by layer. Too small and they fade to zero. This scale keeps them steady.

## 7. Smarter steps: momentum and Adam

**Open `autograd/optim.py`.**

- **Momentum** acts like a ball rolling downhill. It builds speed in directions that stay consistent and smooths out zig-zags.
- **Adam** also tracks how noisy each weight's gradient has been, and gives every weight its own step size. That's why it trains fast with little tuning.

## 8. The training loop

**Open `train.py`.** Everything comes together in five lines:

```python
logits = model(x)                      # 1. guess
loss = cross_entropy(logits, y)        # 2. measure how wrong
model.zero_grad()                      # 3. clear the old slopes
loss.backward()                        # 4. backprop: every slope at once
opt.step()                             # 5. step downhill
```

Run that on batches of 64 images, 40 times through the data, and accuracy goes from random (10%) to 97.8%.

**Train vs. test.** Training accuracy reaches 100%, but the test score is the one that counts, because it's measured on images the network never trained on. The gap between the two is overfitting: the network partly memorized. Shrinking that gap is a big part of real ML work.

## 9. How this scales to GPT

A large language model uses the same five-line loop. The differences:

- **Input:** pieces of text (tokens) instead of pixels.
- **Layers:** attention and much bigger matrices instead of three `Linear` layers.
- **Output:** a probability for every possible next token instead of 10 digit scores.
- **Scale:** billions of weights and thousands of GPUs.

Backprop, cross-entropy, Adam, and gradient descent are all the same. If you understand this repo, you understand the core of how GPT is trained.

## Exercises

1. In `train.py`, swap Adam for `optim.SGD(model.parameters(), lr=0.05)`. What happens to speed?
2. Delete the `ReLU` layers. Accuracy only drops to about 96.7%, because 8×8 digits are nearly separable with straight lines. The network has turned into one linear model. On harder data like photos, that gap gets huge.
3. Set the learning rate to 1.0 and watch the loss blow up. That's stepping too far and overshooting the valley.
4. Add a `sigmoid` op to `engine.py` with its backward rule (σ′ = σ(1 − σ)), then add a gradient check for it.
