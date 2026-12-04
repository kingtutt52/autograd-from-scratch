# autograd-from-scratch

[![Train & test](https://github.com/kingtutt52/autograd-from-scratch/actions/workflows/train.yml/badge.svg)](https://github.com/kingtutt52/autograd-from-scratch/actions/workflows/train.yml)

A deep-learning engine written from first principles in ~250 lines of NumPy. No PyTorch, no TensorFlow, no autograd libraries. It implements reverse-mode automatic differentiation (backpropagation), neural-network layers, and the SGD and Adam optimizers, then uses them to train a network that reads handwritten digits.

**Result: 97.8% accuracy on 360 digits the network never saw during training. Training takes about 4 seconds on a laptop CPU.**

![Training curves](training_curves.png)
![Predictions](predictions.png)

## Why build this

Every modern AI system, from digit classifiers to GPT-scale language models, rests on one loop: make a prediction, measure the error, use the chain rule to find how much each parameter caused that error, and nudge every parameter downhill. Frameworks hide that loop. This repo puts it in plain view.

## What's inside

| File | What it does |
|---|---|
| `autograd/engine.py` | The `Tensor` class. Each op records its inputs and a local derivative rule, and `.backward()` runs the chain rule in reverse topological order. |
| `autograd/nn.py` | `Linear`, `ReLU`, `Sequential`, and a numerically stable cross-entropy loss. |
| `autograd/optim.py` | SGD with momentum, and Adam. |
| `test_gradients.py` | Checks every op's backprop against brute-force numerical derivatives. All agree to about 1e-9. |
| `train.py` | Trains a 64→128→64→10 MLP on the scikit-learn digits dataset and saves the charts. |
| `LEARN.md` | A ground-up walkthrough of how and why all of this works. |

## Run it

```bash
pip install numpy scikit-learn matplotlib
python test_gradients.py   # verify the calculus
python train.py            # train the network and save the charts
```

## Engineering details

- **Broadcast-aware gradients.** When NumPy broadcasts a bias across a batch, the backward pass sums the gradient back to the original shape (`_unbroadcast`).
- **Numerically stable log-softmax.** It subtracts the row max before exponentiating, so large logits never overflow.
- **He initialization.** Weights are scaled by √(2/fan_in), so signals keep a healthy size through the ReLU layers.
- **Verified math.** Every gradient is tested against central finite differences rather than trusted.

## Roadmap

- [ ] Conv2D layer, to reach about 99% on MNIST
- [ ] A character-level transformer built on the same engine
- [ ] A computation-graph visualizer

Inspired by Andrej Karpathy's *micrograd* and 3Blue1Brown's neural-network series. This version generalizes micrograd from scalars to tensors.
