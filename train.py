"""Train a neural network to read handwritten digits using only our engine.

Run: python train.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from autograd import Tensor, nn, optim

rng = np.random.default_rng(42)

# 1. Data: 1,797 8x8 grayscale digits, flattened to 64 numbers each.
digits = load_digits()
X = digits.data / 16.0
y = digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)

# 2. Model: 64 pixels -> 128 -> 64 -> 10 class scores.
model = nn.Sequential(
    nn.Linear(64, 128, rng), nn.ReLU(),
    nn.Linear(128, 64, rng), nn.ReLU(),
    nn.Linear(64, 10, rng),
)
opt = optim.Adam(model.parameters(), lr=2e-3)


def accuracy(X, y):
    return (model(Tensor(X, requires_grad=False)).data.argmax(axis=1) == y).mean()


# 3. Training loop: predict, measure loss, backprop, step downhill.
EPOCHS, BATCH = 40, 64
history = {"loss": [], "train_acc": [], "test_acc": []}
for epoch in range(1, EPOCHS + 1):
    order = rng.permutation(len(X_train))
    losses = []
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]
        logits = model(Tensor(X_train[idx], requires_grad=False))
        loss = nn.cross_entropy(logits, y_train[idx])
        model.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.data.item())
    history["loss"].append(np.mean(losses))
    history["train_acc"].append(accuracy(X_train, y_train))
    history["test_acc"].append(accuracy(X_test, y_test))
    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:2d}  loss {history['loss'][-1]:.4f}  "
              f"train {history['train_acc'][-1]:.1%}  test {history['test_acc'][-1]:.1%}")

print(f"\nFinal test accuracy: {history['test_acc'][-1]:.1%} on {len(X_test)} unseen digits")

# 4. Charts: the loss rolling downhill, and sample predictions.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(history["loss"], color="#2563eb", lw=2)
ax1.set(title="Loss rolling downhill", xlabel="epoch", ylabel="cross-entropy loss")
ax1.grid(alpha=0.3)
ax2.plot(history["train_acc"], label="train", color="#2563eb", lw=2)
ax2.plot(history["test_acc"], label="test (unseen)", color="#ea580c", lw=2)
ax2.set(title="Accuracy", xlabel="epoch", ylim=(0.5, 1.0))
ax2.legend(); ax2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("training_curves.png", dpi=150)

preds = model(Tensor(X_test[:16], requires_grad=False)).data.argmax(axis=1)
fig, axes = plt.subplots(2, 8, figsize=(11, 3.2))
for ax, img, p, t in zip(axes.flat, X_test[:16], preds, y_test[:16]):
    ax.imshow(img.reshape(8, 8), cmap="gray_r")
    ax.set_title(f"guess {p}", color="green" if p == t else "red", fontsize=10)
    ax.axis("off")
fig.suptitle("Predictions on digits the network never saw")
fig.tight_layout(); fig.savefig("predictions.png", dpi=150)
print("Saved training_curves.png and predictions.png")
