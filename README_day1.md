# Week 3 - Day 1: Deep Learning Fundamentals

This repository documents the **Week 3, Day 1** deep learning exercises across two sessions: neural network forward passes and activation/loss functions, followed by backpropagation, optimization, and regularization.

> **Note:** This README describes the assignment and its expected outputs. Actual implementation results, plots, and screenshots should be added from the completed notebooks before submission.

## Topics Covered

- Neural network layers, neurons, weights, biases, and forward propagation
- ReLU, Sigmoid, Tanh, Softmax, and Leaky ReLU
- Mean Squared Error (MSE) and cross-entropy loss
- Chain rule, gradients, and gradient descent
- SGD, SGD with momentum, Adam, and AdamW
- Dropout, batch normalization, early stopping, and learning-rate scheduling

## First Half: Neural Network Basics

### Task 1: Forward Pass with NumPy

Build a basic neural network with **3 inputs**, **4 hidden neurons with ReLU**, and **1 output neuron with Sigmoid**.

- Initialize weights using `np.random.seed(1)` and `np.random.randn`; initialize biases to zero.
- Implement `relu(x)`, `sigmoid(x)`, and `forward(x)` using matrix multiplication.
- Test input: `[0.5, -1.2, 3.0]`.
- Print the hidden-layer values and final output probability.
- Include a labeled network diagram and these parameter shapes:

| Parameter | Shape |
| --- | --- |
| W1 | (3, 4) |
| b1 | (4,) |
| W2 | (4, 1) |
| b2 | (1,) |

### Task 2: Activation and Loss Functions

- Implement `softmax(logits)` and test `[2.0, 1.0, 0.1]`.
- Plot ReLU, Sigmoid, and Tanh over the range **-6 to 6**.
- Implement `mse(y_true, y_pred)` and `cross_entropy(y_true, y_prob)` and test on three predictions.
- Compare cross-entropy for a confident incorrect prediction and an uncertain prediction.
- Explain appropriate output activations and loss functions for house-price prediction, binary spam detection, and five-class image classification.

**Expected Softmax output:** approximately `[0.659, 0.242, 0.099]`, summing to `1.0`.

**Bonus:** Implement Leaky ReLU and plot it alongside ReLU.

## Second Half: Backpropagation and Optimization

### Task 1: Backpropagation and Gradient Descent

For the loss function:

`L = (w*x + b - t)^2`

Given `x = 2`, `t = 10`, `w = 1`, and `b = 0`:

- Derive the gradients with respect to `w` and `b` using the chain rule.
- Implement gradient descent in plain Python for **50 steps** at learning rate `0.05`.
- Print the loss every **10 steps** and plot the loss curve.
- Compare learning rates `0.001`, `0.05`, and `0.5` (the last is expected to diverge).
- Explain gradients and why gradient descent subtracts them in four lines.
- Explain the meanings of batch size and epochs.

**Expected initial gradients:** `dL/dw = -32`, `dL/db = -16`.

**Expected initial loss:** `64.0`, decreasing toward `0.0` for a suitable learning rate.

### Task 2: Optimizers and Regularization

- Train a small PyTorch network on `make_moons` for **100 epochs** using:
  - SGD
  - SGD with momentum
  - Adam
- Compare three loss curves.
- Add `Dropout(0.3)` and `BatchNorm1d`, and compare validation loss.
- Implement early stopping when the validation loss fails to improve for **10 epochs**.
- Explain the Adam versus AdamW weight-decay distinction in three lines.
- Include a hyperparameter table describing the impact of values that are too high or too low:

| Hyperparameter | If too low | If too high |
| --- | --- | --- |
| Learning rate | Slow convergence | Unstable updates or divergence |
| Batch size | Noisy gradients; slower throughput | Higher memory use; fewer updates per epoch |
| Epochs | Underfitting | More risk of overfitting |
| Weight decay | Weak regularization | Excessive regularization; underfitting |

**Bonus:** Use `StepLR` and plot changes in learning rate over time.

## Submission Checklist

- [ ] NumPy forward-pass code and printed tensor/parameter shapes
- [ ] Labeled neural network diagram
- [ ] Activation-function plot and Softmax output
- [ ] MSE and cross-entropy demonstrations
- [ ] Hand-calculated gradients and gradient-descent implementation
- [ ] Gradient-descent loss curves for all three learning rates
- [ ] Training-loss comparison for SGD, SGD with momentum, and Adam
- [ ] Validation-loss comparison showing Dropout, BatchNorm, and early stopping
- [ ] Hyperparameter comparison table
- [ ] Short written explanations requested in each task
- [ ] Bonus Leaky ReLU and StepLR plots, if completed

## Suggested Requirements

- Python 3
- NumPy
- Matplotlib
- PyTorch
- scikit-learn
- Jupyter Notebook (if submitting notebooks)

## Running the Work

Open the completed notebook(s) in Jupyter and run all cells from top to bottom. Confirm the printed outputs and figures are visible before pushing the notebook(s), graphs, and this `README.md` to GitHub.
