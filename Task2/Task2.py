import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



class CsvDataset(Dataset):

    def __init__(self, csv_path: str, target_col: str = "target"):
        df = pd.read_csv(csv_path)
        feature_cols = [c for c in df.columns if c != target_col]
        self.X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        self.y = torch.tensor(df[target_col].values, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 64, hidden2: int = 28, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            preds.extend((probs >= 0.5).astype(int))
            targets.extend(y_batch.numpy().ravel().astype(int))
    return accuracy_score(targets, preds)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_breast_cancer()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        stratify=data.target,
        random_state=42,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    feature_names = [f"f_{i}" for i in range(X_train_scaled.shape[1])]
    train_df = pd.DataFrame(X_train_scaled, columns=feature_names)
    train_df["target"] = y_train
    val_df = pd.DataFrame(X_val_scaled, columns=feature_names)
    val_df["target"] = y_val

    train_csv = "breast_cancer_train.csv"
    val_csv = "breast_cancer_val.csv"
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    train_dataset = CsvDataset(train_csv, target_col="target")
    val_dataset = CsvDataset(val_csv, target_col="target")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    input_dim = X_train_scaled.shape[1]
    model = MLP(input_dim=input_dim, hidden1=64, hidden2=28, dropout=0.2).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 40
    patience = 10
    best_val_acc = -1.0
    best_epoch = 0
    best_state_dict = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)

        train_loss = running_loss / len(train_dataset)
        val_acc = evaluate_accuracy(model, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss: {train_loss:.4f} | val_acc: {val_acc:.4f}"
        )

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    checkpoint_path = "mlp_breast_cancer.pt"
    torch.save(best_state_dict, checkpoint_path)

    reloaded_model = MLP(input_dim=input_dim, hidden1=64, hidden2=28, dropout=0.2).to(device)
    reloaded_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    reloaded_model.eval()

    reloaded_acc = evaluate_accuracy(reloaded_model, val_loader, device)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_scaled, y_train)
    logreg_acc = accuracy_score(y_val, clf.predict(X_val_scaled))

    print("-" * 65)
    print(f"Params: {param_count:,} | Best val accuracy {best_val_acc:.2f} at epoch {best_epoch}")
    print(
        f"Reloaded model accuracy: {reloaded_acc:.2f} "
        f"({'identical' if np.isclose(reloaded_acc, best_val_acc) else 'different'})"
    )
    print(f"LogisticRegression val accuracy: {logreg_acc:.4f}")


if __name__ == "__main__":
    main()