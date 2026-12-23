# Task 2: PyTorch Training Pipeline

A binary classification pipeline for the **Breast Cancer Wisconsin dataset**, implemented in `Task2.py`. This task covers feature scaling, a custom PyTorch Dataset, mini-batch training, validation, early stopping, saving and reloading model weights, and comparison with logistic regression.

> **Output status:** This README documents the attached implementation. Model accuracy and epoch logs are **not reported as measured results** because the script has not been successfully executed in the available environment (PyTorch is not installed). Run it locally to add your actual metrics before submitting.

## Project files

| File | Purpose |
|---|---|
| `Task2.py` | Complete PyTorch and scikit-learn training pipeline |
| `breast_cancer_train.csv` | Generated scaled training dataset |
| `breast_cancer_val.csv` | Generated scaled validation dataset |
| `mlp_breast_cancer.pt` | Generated best model `state_dict` checkpoint |

The CSV and checkpoint are **created by the script**, not supplied as confirmed artifacts.

## Installation and usage

Requires Python, NumPy, pandas, PyTorch, and scikit-learn.

```bash
python -m pip install numpy pandas torch scikit-learn
python Task2.py
```

Run from the folder where you want the CSVs and checkpoint saved. The script selects CUDA if available, otherwise CPU.

## Data preparation

- Dataset source: `sklearn.datasets.load_breast_cancer()`.
- Stratified train/validation split: **80% / 20%** (`test_size=0.2`, `random_state=42`).
- Standardization: `StandardScaler` fitted **only on training features**, then applied to validation features.
- Features are saved as columns `f_0` through `f_29`, with binary label column `target`.
- `CsvDataset(Dataset)` loads CSV data into `float32` tensors and defines both `__len__` and `__getitem__`.
- Train DataLoader: **batch size 32**, `shuffle=True`; validation DataLoader: **batch size 32**, `shuffle=False`.

## Network architecture

| Layer | Configuration |
|---|---|
| Input | 30 features |
| Fully connected 1 | `Linear(30, 64)` |
| Normalization / activation | `BatchNorm1d(64)` → `ReLU` → `Dropout(0.2)` |
| Fully connected 2 | `Linear(64, 28)` |
| Normalization / activation | `BatchNorm1d(28)` → `ReLU` → `Dropout(0.2)` |
| Output | `Linear(28, 1)` to produce a binary logit |

**Trainable parameter count:** **4,017** (derived from the layer dimensions, including batch-norm affine parameters; the script also prints this count when executed).

## Training configuration

| Setting | Script value |
|---|---|
| Random seed | 42 for NumPy and PyTorch |
| Loss function | `BCEWithLogitsLoss` |
| Optimizer | Adam |
| Learning rate | `0.001` |
| Weight decay | `0.0001` |
| Maximum epochs | 40 |
| Early-stopping patience | 10 epochs with no validation-accuracy improvement |
| Predictions | Sigmoid of logits; positive if probability ≥ 0.5 |
| Checkpoint selection | Highest validation accuracy |

Each training batch follows `zero_grad → forward → loss → backward → step`. Each epoch prints average training loss and validation accuracy. The best model weights are deep-copied, saved, loaded into a new MLP instance, and evaluated in `eval()` mode. The same scaled train/validation split is also used for a `LogisticRegression(max_iter=1000, random_state=42)` baseline.

## Output report

### Console format

The following is an **output-format illustration**, not a captured execution log:

```text
Epoch 01/40 | train_loss: ... | val_acc: ...
...
Early stopping triggered at epoch ... .  # printed only if patience is reached
-----------------------------------------------------------------
Params: 4,017 | Best val accuracy ... at epoch ...
Reloaded model accuracy: ... (identical/different)
LogisticRegression val accuracy: ...
```

### Results to fill after running

| Metric | Value |
|---|---|
| Train samples | Record from run / split |
| Validation samples | Record from run / split |
| Epoch selected as best | Not yet measured |
| Best validation accuracy | Not yet measured |
| Reloaded-model validation accuracy | Not yet measured |
| Reload succeeds with identical accuracy? | Not yet verified via execution |
| Logistic regression validation accuracy | Not yet measured |
| Early stopping epoch (if triggered) | Not yet measured |

**Assessment reference, not a verified outcome:** The Week 3 brief illustrates roughly **4,000 parameters**, **0.97** best validation accuracy at **epoch 28**, and **0.97** reloaded accuracy. Actual metrics from this particular script can differ, and its exact model has **4,017** trainable parameters.

## Observations and interpretation

1. Standardizing features before training helps both the MLP and logistic regression optimization.
2. Batch normalization, dropout, and weight decay are included to support more stable training and regularization.
3. Early stopping is based on **validation accuracy**, not training loss; it keeps the checkpoint from the best epoch.
4. Reload accuracy should equal the best recorded validation accuracy if the checkpoint and evaluation conditions match.
5. The logistic regression baseline provides a simple comparison against the deeper network.

## Suggested evidence for GitHub

- [ ] Include the complete console output showing per-epoch training loss and validation accuracy.
- [ ] Replace the unmeasured entries in the result table with actual run values.
- [ ] Confirm the saved checkpoint reloads and gives identical validation accuracy.
- [ ] Include the logistic regression baseline result.
- [ ] Add any training figures or screenshots you actually generate.
- [ ] Avoid uploading private datasets, credentials, `.env` files, or unnecessary binary files.

## Reproducibility

The script generates its own training and validation CSV files from the built-in dataset. The random seed is fixed at 42, but exact metrics can still vary with hardware, PyTorch version, GPU behavior, and other runtime conditions. Record your library versions and execution environment alongside your final results.
