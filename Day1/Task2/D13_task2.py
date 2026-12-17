import matplotlib.pyplot as plt
import numpy as np


def softmax(logits):
  logits = np.asarray(logits, dtype=float)
  shifted = logits - np.max(logits)
  exp_vals = np.exp(shifted)
  return exp_vals / np.sum(exp_vals)


def relu(x):
  return np.maximum(0.0, x)


def leaky_relu(x, alpha=0.01):
  return np.where(x > 0, x, alpha * x)


def sigmoid(x):
  return 1.0 / (1.0 + np.exp(-x))


def tanh_fn(x):
  return np.tanh(x)


def mse(y_true, y_pred):
  y_true = np.asarray(y_true, dtype=float)
  y_pred = np.asarray(y_pred, dtype=float)
  return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_prob, eps=1e-15):
  
  y_true = np.asarray(y_true, dtype=float)
  y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)

  if y_true.ndim == 1 and np.isclose(np.sum(y_true), 1.0) and np.all(y_true >= 0):
    return -np.sum(y_true * np.log(y_prob))

  return -np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))


logits = [2.0, 1.0, 0.1]
probs = softmax(logits)
print(
    f"softmax({logits}) = [{probs[0]:.3f} {probs[1]:.3f} {probs[2]:.3f}]"
    f" (sum {np.sum(probs):.1f})"
)

y_true_reg = np.array([10.0, 20.0, 30.0])
y_pred_reg = np.array([12.0, 19.0, 28.0])
print(f"MSE on 3 predictions: {mse(y_true_reg, y_pred_reg):.4f}")

y_true_bin = np.array([1, 0, 1])
y_prob_bin = np.array([0.85, 0.20, 0.70])
print(
    f"Cross-Entropy on 3 binary predictions: {cross_entropy(y_true_bin, y_prob_bin):.4f}"
)

ce_confident_wrong = cross_entropy(np.array([1.0]), np.array([0.001]))
ce_uncertain = cross_entropy(np.array([1.0]), np.array([0.5]))
print(
    f"Confident wrong (y=1, p=0.001) CE: {ce_confident_wrong:.4f}"
    f" | Uncertain (y=1, p=0.5) CE: {ce_uncertain:.4f}"
)

x = np.linspace(-6, 6, 400)

plt.figure(figsize=(8, 5))
plt.plot(x, relu(x), label="ReLU", linewidth=2)
plt.plot(x, sigmoid(x), label="Sigmoid", linewidth=2)
plt.plot(x, tanh_fn(x), label="Tanh", linewidth=2)
plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
plt.axvline(0, color="gray", linewidth=0.8, linestyle="--")
plt.title("Activation Functions (-6 to 6)")
plt.xlabel("x")
plt.ylabel("Output")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(x, relu(x), label="ReLU", linewidth=2)
plt.plot(
    x, leaky_relu(x, alpha=0.1), label="Leaky ReLU (alpha=0.1)", linestyle="--", linewidth=2
)
plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
plt.axvline(0, color="gray", linewidth=0.8, linestyle="--")
plt.title("ReLU vs. Leaky ReLU (-6 to 6)")
plt.xlabel("x")
plt.ylabel("Output")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()