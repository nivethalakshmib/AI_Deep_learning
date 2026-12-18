import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
import torch
from torch.utils.data import Dataset, DataLoader, random_split

class CsvDataset(Dataset):
    def __init__(self, csv_file, label_col="target"):
        df = pd.read_csv(csv_file)
        features = df.drop(columns=[label_col]).values.astype(np.float32)
        labels = df[label_col].values.astype(np.int64)
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def main():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    csv_path = "dataset.csv"
    df.to_csv(csv_path, index=False)

    dataset = CsvDataset(csv_path, label_col="target")

    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)
    batch_features, batch_labels = next(iter(loader))

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    batches = 0
    for x_batch, y_batch in loader:
        batches += 1

    print(
        f"Dataset size: {len(dataset)} | "
        f"batch features: {batch_features.shape} | "
        f"batches: {batches}"
    )

    for workers in (0, 2):
        test_loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=True,
            num_workers=workers,
            persistent_workers=False,
        )
        count = sum(1 for _ in test_loader)

        print(f"num_workers={workers} -> batches: {count}")


if __name__ == "__main__":
    main()