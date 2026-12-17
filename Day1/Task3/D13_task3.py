import matplotlib.pyplot as plt


def loss_and_grads(w, b, x=2.0, t=10.0):
  err = w * x + b - t
  loss = err**2
  grad_w = 2.0 * err * x
  grad_b = 2.0 * err
  return loss, grad_w, grad_b


def run_gradient_descent(steps=50, lr=0.05, w_init=1.0, b_init=0.0, x=2.0, t=10.0):
  w, b = w_init, b_init
  losses = []
  for step in range(steps):
    loss, grad_w, grad_b = loss_and_grads(w, b, x, t)
    losses.append(loss)
    if step % 10 == 0:
      print(
          f"Step {step:2d} | loss: {loss:.6f} | w: {w:.6f} | b: {b:.6f}"
          f" | dL/dw: {grad_w:.4f} | dL/db: {grad_b:.4f}"
      )
    w = w - lr * grad_w
    b = b - lr * grad_b

  final_loss, _, _ = loss_and_grads(w, b, x, t)
  losses.append(final_loss)
  print(
      f"Step {steps:2d} | loss: {final_loss:.6f} | w: {w:.6f} | b: {b:.6f}"
  )
  return losses


init_loss, dL_dw_0, dL_db_0 = loss_and_grads(w=1.0, b=0.0, x=2.0, t=10.0)
print(
    f"Hand gradient at start: dL/dw = 2*(2-10)*2 = {int(dL_dw_0)}, dL/db ="
    f" {int(dL_db_0)}"
)

print(f"Initial loss: {init_loss:.1f}\n")

print("--- Training with lr = 0.05 (50 steps) ---")
losses_005 = run_gradient_descent(steps=50, lr=0.05)

print("\n--- Comparing learning rates over 50 steps ---")
losses_0001 = run_gradient_descent(steps=50, lr=0.001)
losses_05 = run_gradient_descent(steps=50, lr=0.5)

plt.figure(figsize=(8, 5))
plt.plot(losses_0001, label="lr = 0.001 (slow convergence)", linewidth=2)
plt.plot(losses_005, label="lr = 0.05 (steady convergence)", linewidth=2)
plt.plot(losses_05, label="lr = 0.5 (diverges)", linewidth=2, linestyle="--")
plt.title("Loss Curve Across Learning Rates (50 Steps)")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.ylim(0, 500)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()