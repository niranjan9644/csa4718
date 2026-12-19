# Experiment 16: LSTM and RNN Performance Comparison
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

np.random.seed(0)

# ================= Task A: one-step forecasting of a two-frequency signal =================
t = np.arange(1500)
sig = np.sin(0.07 * t) + 0.5 * np.sin(0.31 * t) + 0.05 * np.random.randn(len(t))
sig = (sig - sig.mean()) / sig.std()
L = 30
X = np.array([sig[i:i + L] for i in range(len(sig) - L)])[..., None]; y = sig[L:]
cut = int(0.8 * len(X)); Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]

def build(cell, units=32):
    m = keras.Sequential([keras.layers.Input((L, 1)), cell(units), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(5e-3), loss="mse"); return m

rows, preds, hists = [], {}, {}
for name, cell in [("SimpleRNN", keras.layers.SimpleRNN), ("LSTM", keras.layers.LSTM)]:
    tf.random.set_seed(0); m = build(cell); t0 = time.time()
    h = m.fit(Xtr, ytr, epochs=30, batch_size=32, validation_split=0.1, verbose=0)
    dt = time.time() - t0; p = m.predict(Xte, verbose=0).ravel()
    rows.append((name, m.count_params(), dt, np.sqrt(np.mean((p - yte) ** 2)), np.mean(np.abs(p - yte))))
    preds[name] = p; hists[name] = h.history
res = pd.DataFrame(rows, columns=["Model", "Params", "Train time (s)", "Test RMSE", "Test MAE"])
print("Task A - signal forecasting\n", res.round(4).to_string(index=False))

# ================= Task B: the "adding problem" (selective long-term memory) =================
# Each step has (value in [0,1], marker). Exactly two steps are marked; target = sum of the two marked values.
# A model must remember the marked values over 50 steps. Predicting the mean gives MSE ~ 0.16.
T = 50; N = 6000
vals = np.random.rand(N, T); mark = np.zeros((N, T))
for i in range(N):
    mark[i, np.random.choice(T, 2, replace=False)] = 1
XB = np.stack([vals, mark], -1).astype("float32"); yB = (vals * mark).sum(1).astype("float32")
XBtr, yBtr, XBte, yBte = XB[:5000], yB[:5000], XB[5000:], yB[5000:]
print("\nTask B - adding problem, baseline MSE (always predict mean) = %.4f" % np.var(yB))
rowsB, histsB = [], {}
for name, cell in [("SimpleRNN", keras.layers.SimpleRNN), ("LSTM", keras.layers.LSTM)]:
    tf.random.set_seed(0)
    m = keras.Sequential([keras.layers.Input((T, 2)), cell(48), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(5e-3, clipnorm=1.0), loss="mse")
    h = m.fit(XBtr, yBtr, epochs=30, batch_size=64, validation_split=0.1, verbose=0)
    histsB[name] = h.history
    rowsB.append((name, m.count_params(), h.history["val_loss"][-1], m.evaluate(XBte, yBte, verbose=0)))
print(pd.DataFrame(rowsB, columns=["Model", "Params", "Final val MSE", "Test MSE"]).round(5).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
ax[0].plot(yte[:150], "k", label="actual")
for n, p in preds.items(): ax[0].plot(p[:150], "--", label=n)
ax[0].legend(); ax[0].set_title("Task A: first 150 test predictions")
for n, h in hists.items(): ax[1].plot(h["val_loss"], label=n)
ax[1].set_yscale("log"); ax[1].set_title("Task A: validation loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
for n, h in histsB.items(): ax[2].plot(h["val_loss"], label=n)
ax[2].axhline(np.var(yB), color="gray", ls=":", label="predict-mean baseline")
ax[2].set_yscale("log"); ax[2].set_title("Task B: adding problem, validation MSE"); ax[2].set_xlabel("Epoch"); ax[2].legend()
plt.tight_layout(); plt.show()
