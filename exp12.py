# Experiment 12: CNN Architecture and Hyperparameter Comparison
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

np.random.seed(0)
d = load_digits()
X = (d.images / 16.0).reshape(-1, 8, 8, 1); y = d.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

def build(filters=(16, 32), kernel=3, dense=64, dropout=0.3, lr=1e-3, pool=True):
    layers = [keras.layers.Input((8, 8, 1))]
    for f in filters:
        layers.append(keras.layers.Conv2D(f, kernel, padding="same", activation="relu"))
        if pool: layers.append(keras.layers.MaxPooling2D(2))
    layers += [keras.layers.Flatten(), keras.layers.Dense(dense, activation="relu"),
               keras.layers.Dropout(dropout), keras.layers.Dense(10, activation="softmax")]
    m = keras.Sequential(layers)
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

experiments = {
    "Baseline (16-32, k3)":      dict(),
    "1 conv layer (16)":         dict(filters=(16,)),
    "3 conv layers (8-16-32)":   dict(filters=(8, 16, 32), pool=False),
    "Wide (32-64)":              dict(filters=(32, 64)),
    "Kernel 5":                  dict(kernel=5),
    "No dropout":                dict(dropout=0.0),
    "Dropout 0.5":               dict(dropout=0.5),
    "LR 1e-2":                   dict(lr=1e-2),
    "LR 1e-4":                   dict(lr=1e-4),
}
rows, curves = [], {}
print(f"{'Configuration':26s} {'Params':>8s} {'ValAcc':>8s} {'TestAcc':>8s}")
for name, kw in experiments.items():
    tf.random.set_seed(0)
    m = build(**kw)
    h = m.fit(Xtr, ytr, epochs=20, batch_size=32, validation_split=0.15, verbose=0)
    te = m.evaluate(Xte, yte, verbose=0)[1]
    rows.append((name, m.count_params(), h.history["val_accuracy"][-1], te)); curves[name] = h.history["val_accuracy"]
    print(f"{name:26s} {m.count_params():8d} {h.history['val_accuracy'][-1]:8.4f} {te:8.4f}")

best = max(rows, key=lambda r: r[3])
print("\nBest configuration:", best[0], "with test accuracy %.4f" % best[3])

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
for name, c in curves.items(): ax[0].plot(c, label=name)
ax[0].set_title("Validation accuracy per epoch"); ax[0].set_xlabel("Epoch"); ax[0].legend(fontsize=7); ax[0].grid(True)
names = [r[0] for r in rows]
ax[1].barh(names, [r[3] for r in rows], color="tab:blue"); ax[1].set_xlim(0.8, 1.0)
ax[1].set_title("Test accuracy by configuration"); ax[1].invert_yaxis()
plt.tight_layout(); plt.show()
