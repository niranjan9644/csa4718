# Experiment 15: BPTT Flow and Gradient Analysis
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

np.random.seed(0); tf.random.set_seed(0)

# ---------- Part A: manual BPTT in NumPy, verified against TensorFlow autodiff ----------
T, F, H = 6, 3, 4
x = np.random.randn(T, F); target = np.random.randn(H)
U = np.random.randn(F, H) * 0.5; W = np.random.randn(H, H) * 0.5; b = np.zeros(H)

# forward pass, loss L = 0.5*||h_T - target||^2
hs = [np.zeros(H)]
for t in range(T):
    hs.append(np.tanh(x[t] @ U + hs[-1] @ W + b))
loss = 0.5 * np.sum((hs[-1] - target) ** 2)

# backward pass through time
dU, dW, db = np.zeros_like(U), np.zeros_like(W), np.zeros_like(b)
dh = hs[-1] - target                       # dL/dh_T
grad_flow = []
for t in reversed(range(T)):
    dz = dh * (1 - hs[t + 1] ** 2)         # through tanh
    dU += np.outer(x[t], dz); dW += np.outer(hs[t], dz); db += dz
    dh = dz @ W.T                          # pass gradient to h_{t-1}
    grad_flow.append((t + 1, np.linalg.norm(dz)))
print("Manual BPTT: gradient norm flowing backward through time")
for step, g in grad_flow:
    print(f"  dL/dz at time step {step}: {g:.6f}")

Ut, Wt, bt = tf.Variable(U), tf.Variable(W), tf.Variable(b)
with tf.GradientTape() as tape:
    h = tf.zeros(H, dtype=tf.float64)
    for t in range(T):
        h = tf.tanh(tf.linalg.matvec(Ut, x[t], transpose_a=True) + tf.linalg.matvec(Wt, h, transpose_a=True) + bt)
    L = 0.5 * tf.reduce_sum((h - target) ** 2)
gU, gW, gb = tape.gradient(L, [Ut, Wt, bt])
print("\nLoss: manual = %.6f, TensorFlow = %.6f" % (loss, L.numpy()))
print("dL/dU matches autodiff:", np.allclose(dU, gU.numpy()))
print("dL/dW matches autodiff:", np.allclose(dW, gW.numpy()))
print("dL/db matches autodiff:", np.allclose(db, gb.numpy()))

# ---------- Part B: vanishing / exploding gradients vs sequence length ----------
T = 50
x = tf.constant(np.random.randn(T, F))
Ub = tf.constant(np.random.randn(F, H) * 0.05)   # small inputs keep tanh in its linear regime
results = {}
for scale in [0.5, 1.0, 1.6]:
    Q, _ = np.linalg.qr(np.random.randn(H, H))
    Wb = tf.constant(Q * scale)                  # orthogonal matrix scaled -> spectral radius = scale
    h = tf.zeros(H, dtype=tf.float64); hs = []
    with tf.GradientTape(persistent=True) as tape:
        for t in range(T):
            tape.watch(h)
            h = tf.tanh(tf.linalg.matvec(Ub, x[t], transpose_a=True) + tf.linalg.matvec(Wb, h, transpose_a=True))
            hs.append(h)
        L = tf.reduce_sum(h)
    norms = [np.linalg.norm(tape.gradient(L, hh).numpy()) for hh in hs]
    results[scale] = norms
    print(f"\nrecurrent scale {scale}: |dL/dh_t| at t=50: {norms[-1]:.3e}, t=25: {norms[24]:.3e}, t=1: {norms[0]:.3e}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
ax[0].plot([g for _, g in grad_flow][::-1], "o-"); ax[0].set_xticks(range(T if False else 6)); 
ax[0].set_xticklabels(range(1, 7)); ax[0].set_title("BPTT: |dL/dz_t| (T=6)"); ax[0].set_xlabel("time step"); ax[0].grid(True)
for scale, norms in results.items():
    ax[1].semilogy(range(1, T + 1), norms, label=f"||W|| scale = {scale}")
ax[1].set_title("Gradient norm dL/dh_t for each earlier step (T=50)"); ax[1].set_xlabel("time step t (loss computed at t=50)")
ax[1].set_ylabel("gradient norm"); ax[1].legend(); ax[1].grid(True, which="both")
plt.tight_layout(); plt.show()
