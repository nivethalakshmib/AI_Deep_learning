import copy
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

data = load_breast_cancer()
X, y = data.data, data.target.astype(np.float32)

X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=y
)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp_raw, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_val_scaled = scaler.transform(X_val_raw)
X_test_scaled = scaler.transform(X_test_raw)

X_train = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

X_val = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

X_test = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)


class BinaryClassifier(nn.Module):

    def __init__(self, in_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


model = BinaryClassifier(in_features=X_train.shape[1])
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 50
patience = 10
best_val_loss = float("inf")
best_val_acc = 0.0
best_weights = copy.deepcopy(model.state_dict())
epochs_without_improvement = 0

train_losses = []
val_accuracies = []

for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad() # 1. zero_grad()
    logits = model(X_train) # 2. forward
    loss = criterion(logits, y_train_t) # 3. loss
    loss.backward() # 4. backward()
    optimizer.step() # 5. step()

    train_loss_val = loss.item()
    train_losses.append(train_loss_val)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = criterion(val_logits, y_val_t).item()
        val_probs = torch.sigmoid(val_logits)
        val_preds = (val_probs >= 0.5).float()
        val_acc = (val_preds == y_val_t).float().mean().item()
        val_accuracies.append(val_acc)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_acc = val_acc
        best_weights = copy.deepcopy(model.state_dict())
        torch.save(best_weights, "best_model_weights.pt")
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    print(
        f"Epoch {epoch:2d}: train loss {train_loss_val:.2f}, val accuracy {val_acc:.2f}"
    )

    if epochs_without_improvement >= patience:
        print(
            f"\nEarly stopping triggered at epoch {epoch} (no val loss improvement for {patience} epochs)."
        )
        break

model.load_state_dict(best_weights)
print(
    f"\nBest Validation Loss: {best_val_loss:.4f} | Best Validation Accuracy: {best_val_acc:.4f}"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(
    range(1, len(train_losses) + 1), train_losses, marker="o", markersize=3
)
ax1.set_title("Training Loss per Epoch")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("BCEWithLogitsLoss")
ax1.grid(True)

ax2.plot(
    range(1, len(val_accuracies) + 1),
    val_accuracies,
    marker="o",
    markersize=3,
    color="orange",
)
ax2.set_title("Validation Accuracy per Epoch")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_ylim(0, 1.05)
ax2.grid(True)

plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= 0.5).float()
    pytorch_test_acc = (test_preds == y_test_t).float().mean().item()

print(f"\nPyTorch Test Accuracy: {pytorch_test_acc:.4f}")

sklearn_clf = LogisticRegression(max_iter=1000, random_state=SEED)
sklearn_clf.fit(X_train_scaled, y_train)
sklearn_test_preds = sklearn_clf.predict(X_test_scaled)
sklearn_test_acc = accuracy_score(y_test, sklearn_test_preds)

print(f"scikit-learn LogisticRegression Test Accuracy: {sklearn_test_acc:.4f}")
print(
    f"Difference (PyTorch - sklearn): {pytorch_test_acc - sklearn_test_acc:+.4f}"
)