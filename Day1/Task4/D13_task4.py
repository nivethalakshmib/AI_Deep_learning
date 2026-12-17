import copy
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)

X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
)
val_X = torch.tensor(X_val, dtype=torch.float32)
val_y = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

criterion = nn.BCEWithLogitsLoss()


class BaseNet(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(2, 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )

  def forward(self, x):
    return self.net(x)


class RegNet(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(2, 16),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(16, 16),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(16, 1),
    )

  def forward(self, x):
    return self.net(x)


def train_epochs(
    model,
    optimizer,
    epochs=100,
    patience=None,
    scheduler=None,
    use_loader=False,
):
  train_losses = []
  val_losses = []
  lrs = []

  best_val_loss = float("inf")
  best_weights = copy.deepcopy(model.state_dict())
  epochs_no_improve = 0

  for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    total_samples = 0

    if use_loader:
      for bx, by in train_loader:
        optimizer.zero_grad()
        out = model(bx)
        loss = criterion(out, by)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * bx.size(0)
        total_samples += bx.size(0)
      epoch_train_loss = running_loss / total_samples
    else:
      x_t = torch.tensor(X_train, dtype=torch.float32)
      y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
      optimizer.zero_grad()
      out = model(x_t)
      loss = criterion(out, y_t)
      loss.backward()
      optimizer.step()
      epoch_train_loss = loss.item()

    if scheduler is not None:
      lrs.append(scheduler.get_last_lr()[0])
      scheduler.step()

    model.eval()
    with torch.no_grad():
      val_out = model(val_X)
      val_loss = criterion(val_out, val_y).item()

    train_losses.append(epoch_train_loss)
    val_losses.append(val_loss)

    if patience is not None:
      if val_loss < best_val_loss - 1e-6:
        best_val_loss = val_loss
        best_weights = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
      else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
          print(
              f"Early stopping triggered at epoch {epoch + 1} "
              f"(best val loss: {best_val_loss:.4f})"
          )
          model.load_state_dict(best_weights)
          break

  return train_losses, val_losses, lrs


torch.manual_seed(42)
model_sgd = BaseNet()
opt_sgd = torch.optim.SGD(model_sgd.parameters(), lr=0.05)
sgd_train, sgd_val, _ = train_epochs(model_sgd, opt_sgd, epochs=100)

torch.manual_seed(42)
model_mom = BaseNet()
opt_mom = torch.optim.SGD(model_mom.parameters(), lr=0.05, momentum=0.9)
mom_train, mom_val, _ = train_epochs(model_mom, opt_mom, epochs=100)

torch.manual_seed(42)
model_adam = BaseNet()
opt_adam = torch.optim.Adam(model_adam.parameters(), lr=0.02)
adam_train, adam_val, _ = train_epochs(model_adam, opt_adam, epochs=100)

plt.figure(figsize=(8, 5))
plt.plot(sgd_train, label="SGD (train)", linewidth=2)
plt.plot(mom_train, label="SGD + Momentum (train)", linewidth=2)
plt.plot(adam_train, label="Adam (train)", linewidth=2)
plt.title("Training Loss Across Optimisers (100 Epochs)")
plt.xlabel("Epoch")
plt.ylabel("BCE Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

torch.manual_seed(42)
model_base_es = BaseNet()
opt_base_es = torch.optim.Adam(model_base_es.parameters(), lr=0.01)
_, base_es_val, _ = train_epochs(
    model_base_es, opt_base_es, epochs=150, patience=10, use_loader=True
)

torch.manual_seed(42)
model_reg_es = RegNet()
opt_reg_es = torch.optim.AdamW(
    model_reg_es.parameters(), lr=0.01, weight_decay=1e-4
)
_, reg_es_val, _ = train_epochs(
    model_reg_es, opt_reg_es, epochs=150, patience=10, use_loader=True
)

print(f"Final BaseNet val loss: {base_es_val[-1]:.4f}")
print(f"Final RegNet (BN+DO) val: {reg_es_val[-1]:.4f}")

torch.manual_seed(42)
model_sched = BaseNet()
opt_sched = torch.optim.Adam(model_sched.parameters(), lr=0.05)
scheduler = torch.optim.lr_scheduler.StepLR(opt_sched, step_size=25, gamma=0.5)
_, _, lr_history = train_epochs(
    model_sched, opt_sched, epochs=100, scheduler=scheduler
)

plt.figure(figsize=(8, 5))
plt.plot(lr_history, linewidth=2)
plt.title("Learning Rate Over Time with StepLR (step_size=25, gamma=0.5)")
plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()