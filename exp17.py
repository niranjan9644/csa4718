# Experiment 17: RNN Gradient Analysis and Gradient Clipping
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

np.random.seed(0)

# long-sequence forecasting data
t = np.arange(2500)
sig = np.sin(0.15 * t) + 0.3 * np.sin(0.5 * t)
sig = (sig - sig.mean()) / sig.std()
L = 60
X = np.array([sig[i:i + L] for i in range(len(sig) - L)])[..., None].astype("float32")
y = sig[L:].astype("float32")
Xtr, ytr = X[:2000], y[:2000]

def build():
    # ReLU RNN with a large orthogonal recurrent matrix (gain>1) is prone to exploding gradients
    return keras.Sequential([
        keras.layers.Input((L, 1)),
        keras.layers.SimpleRNN(32, activation="relu",
                               recurrent_initializer=keras.initializers.Orthogonal(gain=1.8)),
        keras.layers.Dense(1)])

def train(clip, epochs=6, lr=0.05, batch=64):
    tf.random.set_seed(0)
    model = build(); opt = keras.optimizers.SGD(lr)
    gnorms, losses = [], []
    ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr)).shuffle(2000, seed=0).batch(batch)
    for ep in range(epochs):
        for xb, yb in ds:
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((model(xb, training=True)[:, 0] - yb) ** 2)
            grads = tape.gradient(loss, model.trainable_variables)
            gn = float(tf.linalg.global_norm(grads))
            gnorms.append(gn); losses.append(float(loss))
            if clip is not None:
                grads, _ = tf.clip_by_global_norm(grads, clip)
            opt.apply_gradients(zip(grads, model.trainable_variables))
    return np.array(gnorms), np.array(losses), model

print(f"{'Setting':22s} {'steps':>6s} {'first NaN step':>15s} {'median grad norm':>17s} {'max grad norm':>14s} {'final loss':>11s}")
runs = {}
for name, clip in [("No clipping", None), ("Clip global norm = 1", 1.0)]:
    g, l, m = train(clip)
    runs[name] = (g, l)
    ok = np.isfinite(g) & np.isfinite(l)
    nan_at = int(np.argmax(~ok)) if (~ok).any() else None
    fin = g[ok] if ok.any() else np.array([np.nan])
    print(f"{name:22s} {len(g):6d} {str(nan_at):>15s} {np.median(fin):17.3e} {np.max(fin):14.3e} {l[-1]:11.4f}")
print("(Gradient norms for the clipped run are measured BEFORE clipping; the update uses norm <= 1.)")
print("Steps with raw gradient norm > 100: no clip = %d, clipped = %d" %
      (np.sum(runs['No clipping'][0] > 100), np.sum(runs['Clip global norm = 1'][0] > 100)))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name, (g, l) in runs.items():
    ax[0].semilogy(np.clip(np.nan_to_num(g, nan=1e12), 1e-6, 1e12), label=name)
    ax[1].semilogy(np.clip(np.nan_to_num(l, nan=1e12), 1e-6, 1e12), label=name)
ax[0].set_title("Global gradient norm per training step"); ax[0].set_xlabel("Step"); ax[0].legend(); ax[0].grid(True, which="both")
ax[1].set_title("Training loss per step"); ax[1].set_xlabel("Step"); ax[1].legend(); ax[1].grid(True, which="both")
plt.tight_layout(); plt.show()

# ---- clipnorm via the Keras optimiser argument (same idea, built in) ----
tf.random.set_seed(0)
m = build()
m.compile(optimizer=keras.optimizers.SGD(0.05, global_clipnorm=1.0), loss="mse")
h = m.fit(Xtr, ytr, epochs=6, batch_size=64, verbose=0)
print("\nBuilt-in SGD(global_clipnorm=1.0): loss per epoch =", np.round(h.history["loss"], 4))
