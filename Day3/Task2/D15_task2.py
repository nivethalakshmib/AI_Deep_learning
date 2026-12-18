import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

torch.manual_seed(42)

np.random.seed(42)

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
csv_path = "dataset.csv"
df.to_csv(csv_path, index=False)


class CsvDataset(Dataset):
    def __init__(self, csv_file, label_col="target", scaler=None, fit_scaler=False):
        raw_df = pd.read_csv(csv_file)
        features = raw_df.drop(columns=[label_col]).values.astype(np.float32)
        labels = raw_df[label_col].values.astype(np.float32)
        self.raw_features = features.copy()
        if scaler is not None:
            features = scaler.transform(features).astype(np.float32)
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


raw_df = pd.read_csv(csv_path)
n_total = len(raw_df)
perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(42)).tolist()
train_size = int(0.8 * n_total)
train_idx, val_idx = perm[:train_size], perm[train_size:]

scaler = StandardScaler()
all_features = raw_df.drop(columns=["target"]).values.astype(np.float32)
scaler.fit(all_features[train_idx])

full_dataset = CsvDataset(csv_path, label_col="target", scaler=scaler)
train_dataset = Subset(full_dataset, train_idx)
val_dataset = Subset(full_dataset, val_idx)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


class MLP(nn.Module):
    def __init__(self, input_dim=30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


device = torch.device("cpu")
model = MLP(input_dim=30).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 30
for epoch in range(1, epochs + 1):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
    if epoch in (1, 10, 20, 30):
        val_acc = evaluate(model, val_loader)
        print(f"Epoch {epoch:02d}/{epochs} | val_acc: {val_acc:.4f}")

pre_save_acc = evaluate(model, val_loader)
print(f"Validation accuracy before saving: {pre_save_acc:.4f}")

torch.save(model.state_dict(), "model.pt")

loaded_model = MLP(input_dim=30).to(device)
loaded_model.load_state_dict(torch.load("model.pt", map_location=device))
loaded_model.eval()

post_load_acc = evaluate(loaded_model, val_loader)
print(f"Validation accuracy after loading:  {post_load_acc:.4f}")
assert pre_save_acc == post_load_acc, "Accuracies do not match!"


def predict(features, model=loaded_model, scaler=scaler):
    model.eval()
    arr = np.asarray(features, dtype=np.float32).reshape(1, -1)
    if scaler is not None:
        arr = scaler.transform(arr).astype(np.float32)
    x = torch.from_numpy(arr)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    label = int(prob >= 0.5)
    return label, prob


sample_row = full_dataset.raw_features[val_idx[0]]
pred_label, pred_prob = predict(sample_row)
print(f"Single-row prediction -> label: {pred_label}, probability: {pred_prob:.4f}")

checkpoint_path = "checkpoint.pt"
torch.save(
    {
        "epoch": epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    },
    checkpoint_path,
)

resume_model = MLP(input_dim=30).to(device)
resume_optimizer = torch.optim.Adam(resume_model.parameters(), lr=1e-3)
ckpt = torch.load(checkpoint_path, map_location=device)
resume_model.load_state_dict(ckpt["model_state_dict"])
resume_optimizer.load_state_dict(ckpt["optimizer_state_dict"])
start_epoch = ckpt["epoch"]

for epoch in range(start_epoch + 1, start_epoch + 6):
    resume_model.train()
    for x, y in train_loader:
        resume_optimizer.zero_grad()
        loss = criterion(resume_model(x), y)
        loss.backward()
        resume_optimizer.step()

print(
    f"Resumed from epoch {start_epoch} -> epoch {start_epoch + 5} "
    f"| val_acc: {evaluate(resume_model, val_loader):.4f}"
)