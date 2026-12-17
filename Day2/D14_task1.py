import numpy as np
import torch

t_from_list = torch.tensor([[1, 2, 3], [4, 5, 6]])
t_zeros = torch.zeros((2, 3))
t_ones = torch.ones((3, 2))
t_arange = torch.arange(0, 12)
t_randn = torch.randn((3, 4))

for name, tensor in [
    ("t_from_list", t_from_list),
    ("t_zeros", t_zeros),
    ("t_ones", t_ones),
    ("t_arange", t_arange),
    ("t_randn", t_randn),
]:
  print(
      f"{name:12s} | shape: {str(tensor.shape):16s} | dtype:"
      f" {str(tensor.dtype):14s} | device: {tensor.device}"
  )

print("-" * 60)

matrix = torch.arange(1, 13).reshape(3, 4)  
print("Original (3x4) matrix:\n", matrix)

row_slice = matrix[0:2, :]  
col_slice = matrix[:, 1:3]  
single_sub = matrix[1:, 2:]  

print("Rows 0..1:\n", row_slice)
print("Cols 1..2:\n", col_slice)
print("Sub-slice [1:, 2:]:\n", single_sub)

viewed = matrix.view(2, 6)
reshaped = matrix.reshape(4, 3)
print("view(2, 6) shape:", viewed.shape)
print("reshape(4, 3) shape:", reshaped.shape)

transposed = matrix.T  # or torch.transpose(matrix, 0, 1)
print("Transposed shape:", transposed.shape)

print("-" * 60)

a = torch.randn(3, 4)
b = torch.randn(4, 2)

out_at = a @ b
out_matmul = torch.matmul(a, b)

print(f"(3x4) @ (4x2) -> {out_at.shape}")
print(f"torch.matmul result shape: {out_matmul.shape}")

print("-" * 60)

np_array = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
tensor_from_np = torch.from_numpy(np_array) 
back_to_np = tensor_from_np.numpy()

print("NumPy array:\n", np_array, "| dtype:", np_array.dtype)
print(
    "Tensor from NumPy:\n",
    tensor_from_np,
    "| dtype:",
    tensor_from_np.dtype,
)
print("Converted back to NumPy:\n", back_to_np, "| type:", type(back_to_np))

print("-" * 60)

if torch.cuda.is_available():
  device = torch.device("cuda")
  gpu_tensor = out_at.to(device)
  print("Device:", gpu_tensor.device)
else:
  device = torch.device("cpu")
  cpu_tensor = out_at.to(device)
  print("Device:", cpu_tensor.device)