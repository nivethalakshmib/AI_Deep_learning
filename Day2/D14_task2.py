import time
import torch

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)


loss = (w * 2 + b - 10) ** 2
loss.backward()

print(f"w.grad = {w.grad}, b.grad = {b.grad}")
print("-" * 60)

w_gd = torch.tensor(1.0, requires_grad=True)
b_gd = torch.tensor(0.0, requires_grad=True)
lr = 0.01

for step in range(1, 31):
  if w_gd.grad is not None:
    w_gd.grad.zero_()
  if b_gd.grad is not None:
    b_gd.grad.zero_()

  loss_gd = (w_gd * 2 + b_gd - 10) ** 2
  loss_gd.backward()

  with torch.no_grad():
    w_gd -= lr * w_gd.grad
    b_gd -= lr * b_gd.grad

  if step in (1, 10, 20, 30):
    print(
        f"Step {step:2d} | loss: {loss_gd.item():.6f} | w: {w_gd.item():.4f} |"
        f" b: {b_gd.item():.4f}"
    )

print("-" * 60)

w_acc = torch.tensor(1.0, requires_grad=True)
b_acc = torch.tensor(0.0, requires_grad=True)

for i in range(1, 4):
  loss_acc = (w_acc * 2 + b_acc - 10) ** 2
  loss_acc.backward() # gradients accumulate (+=), not reset!
  print(
      f"Without zeroing - Call {i}: w.grad = {w_acc.grad.item()}, b.grad ="
      f" {b_acc.grad.item()}"
  )

print("-" * 60)

N = 4096
A_cpu = torch.randn(N, N, device="cpu")
B_cpu = torch.randn(N, N, device="cpu")

_ = A_cpu @ B_cpu
start_cpu = time.perf_counter()
C_cpu = A_cpu @ B_cpu
cpu_time = time.perf_counter() - start_cpu
print(f"CPU ({N}x{N}) matmul time: {cpu_time * 1000:.2f} ms")

if torch.cuda.is_available():
  A_gpu = A_cpu.to("cuda")
  B_gpu = B_cpu.to("cuda")

  for _ in range(3):
    _ = A_gpu @ B_gpu
  torch.cuda.synchronize()

  start_event = torch.cuda.Event(enable_timing=True)
  end_event = torch.cuda.Event(enable_timing=True)

  start_event.record()
  C_gpu = A_gpu @ B_gpu
  end_event.record()
  torch.cuda.synchronize()

  gpu_time_ms = start_event.elapsed_time(end_event)
  speedup = (cpu_time * 1000) / gpu_time_ms
  print(f"GPU ({torch.cuda.get_device_name(0)}) matmul time: {gpu_time_ms:.2f} ms")
  print(f"GPU Speedup vs CPU: {speedup:.2f}x")
else:
  
  print("GPU not available (CUDA is False) — run on a GPU runtime (e.g., Colab T4) to compare.")