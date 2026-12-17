import numpy as np

np.random.seed(1)

W1 = np.random.randn(3, 4)
b1 = np.zeros(4) 
W2 = np.random.randn(4, 1)
b2 = np.zeros(1)


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward(x):
    z1 = x @ W1 + b1 
    h = relu(z1) 
    z2 = h @ W2 + b2
    output_prob = sigmoid(z2)
    return h, output_prob


x = np.array([0.5, -1.2, 3.0])
hidden_values, output_probability = forward(x)

print("Shapes -> W1:", W1.shape, "| b1:", b1.shape, "| W2:", W2.shape, "| b2:", b2.shape)
print("Hidden values (ReLU):", hidden_values)
print("Output probability (Sigmoid):", output_probability)