# Experiment 13: Sequential Dataset Preparation and RNN Prediction
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

np.random.seed(0); tf.random.set_seed(0)

# ---- 1. Build a sequential dataset (noisy sine + trend) as a pandas time series ----
t = np.arange(0, 600)
series = np.sin(0.2 * t) + 0.002 * t + 0.05 * np.random.randn(len(t))
df = pd.DataFrame({"t": t, "value": series}).set_index("t")
print(df.head())
print(df.describe().round(3))

# ---- 2. Scale and create sliding windows ----
split = int(0.8 * len(df))
mean, std = df.value[:split].mean(), df.value[:split].std()
scaled = ((df.value - mean) / std).values

def make_windows(arr, look_back):
    X, y = [], []
    for i in range(len(arr) - look_back):
        X.append(arr[i:i + look_back]); y.append(arr[i + look_back])
    return np.array(X)[..., None], np.array(y)

look_back = 20
X, y = make_windows(scaled, look_back)
split_w = split - look_back
Xtr, ytr, Xte, yte = X[:split_w], y[:split_w], X[split_w:], y[split_w:]
print("\nWindowed shapes  X:", X.shape, " (samples, time steps, features)")
print("Train:", Xtr.shape, ytr.shape, " Test:", Xte.shape, yte.shape)

# ---- 3. Simple RNN ----
model = keras.Sequential([
    keras.layers.Input((look_back, 1)),
    keras.layers.SimpleRNN(32, activation="tanh"),
    keras.layers.Dense(1),
])
model.summary()
model.compile(optimizer=keras.optimizers.Adam(1e-2), loss="mse")
hist = model.fit(Xtr, ytr, epochs=40, batch_size=32, validation_split=0.1, verbose=0)
for ep in [0, 9, 19, 29, 39]:
    print(f"Epoch {ep+1:2d}: loss={hist.history['loss'][ep]:.4f}  val_loss={hist.history['val_loss'][ep]:.4f}")

pred = model.predict(Xte, verbose=0).ravel()
rmse = np.sqrt(np.mean(((pred - yte) * std) ** 2))
mae = np.mean(np.abs((pred - yte) * std))
naive = np.sqrt(np.mean(((Xte[:, -1, 0] - yte) * std) ** 2))
print("\nTest RMSE = %.4f | Test MAE = %.4f (original units)" % (rmse, mae))
print("Naive 'repeat last value' RMSE = %.4f" % naive)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.3))
ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val")
ax[0].set_title("RNN training loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(df.index[:split], df.value[:split], label="train series", alpha=0.6)
ax[1].plot(df.index[split:], df.value[split:], label="actual test", alpha=0.8)
ax[1].plot(df.index[split:], pred * std + mean, "r--", label="RNN prediction")
ax[1].legend(); ax[1].set_title("One-step-ahead prediction")
plt.tight_layout(); plt.show()
