# Week 3 - Day 2 | PyTorch Fundamentals and Model Training

This repository contains the **Week 3, Day 2** Deep Learning + NLP assignment, covering PyTorch tensors, automatic differentiation, neural network modules, and a complete binary-classification training workflow.

> **Output note:** The results below are **expected or example outputs from the assignment PDFs**, not verified outputs from an executed notebook. Add your actual screenshots, plots, metrics, and notebook files before submission.

## Learning Objectives

- Create, inspect, reshape, slice, and multiply PyTorch tensors.
- Understand devices (CPU/GPU), NumPy interoperability, and autograd.
- Build neural networks with `torch.nn.Module`.
- Use `nn.Linear`, `nn.ReLU`, `nn.Dropout`, `nn.Embedding`, and `nn.BatchNorm1d`.
- Train and evaluate a classifier with Adam and `BCEWithLogitsLoss`.
- Track training loss, validation accuracy, and compare with classical machine learning.

## First Half: PyTorch Fundamentals

### Task 1: Tensors

- Create tensors with `torch.tensor`, `torch.zeros`, `torch.ones`, `torch.arange`, and `torch.randn`.
- Print each tensor's **shape**, **dtype**, and **device**.
- Slice rows and columns, reshape using `.view()` and `.reshape()`, and transpose tensors.
- Compute matrix multiplication using `@` and `torch.matmul` for `(3, 4)` and `(4, 2)` tensors.
- Convert between NumPy arrays and tensors using `torch.from_numpy` and `.numpy()`.
- Move a tensor to GPU if `torch.cuda.is_available()`; otherwise report CPU.

**Expected output:**

```text
(3x4) @ (4x2) -> torch.Size([3, 2])
Device: cpu  # example; GPU device may appear if available
```

### Task 2: Autograd

- Create `w = torch.tensor(1.0, requires_grad=True)` and `b = torch.tensor(0.0, requires_grad=True)`.
- Calculate the loss `loss = (w * 2 + b - 10) ** 2`.
- Call `loss.backward()` to calculate gradients.
- Implement manual gradient descent with autograd for **30 steps**, using `torch.no_grad()` for parameter updates and `grad.zero_()` to clear gradients.
- Demonstrate gradient accumulation when gradients are not reset.
- Explain `requires_grad` and `detach()` in three lines.

**Expected initial output:**

```text
w.grad = -32.0
b.grad = -16.0
```

**Bonus:** Benchmark large matrix multiplication on CPU versus GPU or Colab.

## Second Half: Building and Training Neural Networks

### Task 1: Your First `nn.Module`

- Define `class MLP(nn.Module)` with `__init__` and `forward()`.
- Use the architecture `Linear -> ReLU -> Dropout -> Linear`.
- Print the model architecture.
- Count trainable and non-trainable model parameters with `sum(p.numel() for p in model.parameters())`.
- Apply `nn.Embedding(10, 4)` to indices and inspect the output shape.
- Apply `nn.BatchNorm1d` to a batch of shape `(8, 16)` and inspect the per-feature mean and standard deviation.
- Explain `model.train()` versus `model.eval()`.

**Submission output:** source code and printed model summary. The exact parameter count and embedding output shape depend on your implementation and input indices.

### Task 2: The Training Loop

- Load the scikit-learn `breast_cancer` dataset, scale the features, and convert data to PyTorch tensors.
- Run the training loop for **50 epochs** using:
  1. `optimizer.zero_grad()`
  2. Forward pass
  3. Calculate loss with `BCEWithLogitsLoss`
  4. `loss.backward()`
  5. `optimizer.step()` using **Adam**
- Track and plot **training loss** and **validation accuracy** every epoch.
- Evaluate on a test set using `model.eval()` and `with torch.no_grad()`.
- Compare results with the scikit-learn logistic-regression model from Week 2.

**Illustrative assignment output, not a measured result:**

```text
Epoch 50: train loss 0.06, val accuracy 0.97
```

**Bonus:** Implement early stopping and save the model weights from the best validation epoch.

## Results to Include

| Experiment | Output to upload |
| --- | --- |
| Tensor operations | Printed shapes, dtypes, devices, slicing, reshaping, matrix multiplication |
| Autograd | Initial gradients, gradient-descent updates, accumulation demonstration |
| MLP | Printed architecture and parameter count |
| Embedding and BatchNorm | Embedding shape and BatchNorm per-feature statistics |
| Classification training | Training-loss chart across 50 epochs |
| Validation | Per-epoch validation accuracy chart |
| Model evaluation | Test-set results and comparison with Week 2 logistic regression |
| Bonus (optional) | CPU/GPU timing and early-stopping results |

## Dependencies

- Python 3
- PyTorch
- NumPy
- scikit-learn
- Matplotlib
- Jupyter Notebook (if using `.ipynb` submissions)

## Running the Project

1. Install the packages above in your Python environment.
2. Open the completed notebook(s) in Jupyter Notebook or Google Colab.
3. Execute the cells in order.
4. Check that output, charts, and metrics are displayed correctly.
5. Upload the notebook(s), any exported charts, and `README.md` to GitHub.

## Submission Checklist

- [ ] Tensor creation, manipulation, matrix multiplication, NumPy conversion, and device output
- [ ] Autograd gradient results and 30-step gradient descent
- [ ] Printed MLP summary and parameter count
- [ ] Embedding output shape and BatchNorm statistics
- [ ] Explanation of training versus evaluation mode
- [ ] 50-epoch training code with loss and validation-accuracy plots
- [ ] Test evaluation and Week 2 logistic-regression comparison
- [ ] Optional CPU/GPU benchmark, early stopping, and saved best weights

## Source Assignment

Prepared from the supplied **Week3_Day2_FirstHalf** and **Week3_Day2_SecondHalf** PDF instructions. Replace illustrative results with outputs generated by your own notebook.
