import numpy as np
import torch
import matplotlib.pyplot as plt



def relu(x):
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(0.0, x)


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred, eps=1e-12):
    
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)

    if y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1):
        return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))


softmax_test = softmax([2.0, 1.0, 0.1])
print("softmax([2.0, 1.0, 0.1]):", np.round(softmax_test, 6))
print("sum(softmax):", np.sum(softmax_test))


w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
x = torch.tensor(2.0)
t = torch.tensor(10.0)

loss_pt = (w * x + b - t) ** 2
loss_pt.backward()
print(f"PyTorch autograd -> dL/dw: {w.grad.item():.1f}, dL/db: {b.grad.item():.1f}")


X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)


def train_xor_numpy(lr=0.5, epochs=5000, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(2, 4))
    b1 = np.zeros((1, 4), dtype=np.float64)
    W2 = rng.normal(0.0, np.sqrt(1.0 / 4.0), size=(4, 1))
    b2 = np.zeros((1, 1), dtype=np.float64)

    losses = []
    n = X.shape[0]

    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        loss = cross_entropy(y, y_hat)
        losses.append(loss)

        dz2 = (y_hat - y) / n
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    z1 = X @ W1 + b1
    a1 = relu(z1)
    y_hat = sigmoid(a1 @ W2 + b2)
    return losses, y_hat


losses_05, preds_05 = train_xor_numpy(lr=0.5, epochs=5000, seed=42)
print("\nXOR (lr=0.5, 5000 epochs) final loss:", losses_05[-1])
for inp, target, pred in zip(X, y, preds_05):
    print(f" input={inp.astype(int).tolist()} target={int(target[0])} pred={pred[0]:.4f}")

losses_001, _ = train_xor_numpy(lr=0.01, epochs=5000, seed=42)
losses_50, _ = train_xor_numpy(lr=5.0, epochs=5000, seed=42)

plt.figure(figsize=(8, 5))
plt.plot(losses_001, label="lr = 0.01 (slow learning)")
plt.plot(losses_05, label="lr = 0.5 (converges)")
plt.plot(losses_50, label="lr = 5.0 (divergence / oscillation)")
plt.title("XOR 2-4-1 Training Loss (BCE) Across Learning Rates")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.ylim(0, max(2.0, np.nanmax(losses_50[:200])))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("xor_loss_curves.png", dpi=150)
plt.show()