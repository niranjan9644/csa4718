# Experiment 11: CNN for Image Classification (8x8 handwritten digits)
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

tf.random.set_seed(0); np.random.seed(0)
d = load_digits()
X = (d.images / 16.0).reshape(-1, 8, 8, 1)
y = d.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
print("Train:", Xtr.shape, "Test:", Xte.shape)

model = keras.Sequential([
    keras.layers.Input((8, 8, 1)),
    keras.layers.Conv2D(16, 3, padding="same", activation="relu", name="conv1"),
    keras.layers.MaxPooling2D(2),
    keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="conv2"),
    keras.layers.MaxPooling2D(2),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation="softmax"),
])
model.summary()
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
hist = model.fit(Xtr, ytr, epochs=25, batch_size=32, validation_split=0.15, verbose=0)
for ep in [0, 4, 9, 14, 19, 24]:
    print(f"Epoch {ep+1:2d}: loss={hist.history['loss'][ep]:.4f} acc={hist.history['accuracy'][ep]:.4f} "
          f"val_acc={hist.history['val_accuracy'][ep]:.4f}")
loss, acc = model.evaluate(Xte, yte, verbose=0)
print("\nTest loss = %.4f | Test accuracy = %.4f" % (loss, acc))
pred = model.predict(Xte, verbose=0).argmax(1)
print(classification_report(yte, pred, digits=3))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val"); ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.show()

# ---- feature maps of the first conv layer ----
fm_model = keras.Model(model.inputs, model.get_layer("conv1").output)
sample = Xte[:1]
fmaps = fm_model.predict(sample, verbose=0)[0]
fig, axs = plt.subplots(2, 9, figsize=(15, 3.8))
axs[0, 0].imshow(sample[0, :, :, 0], cmap="gray_r"); axs[0, 0].set_title("Input"); 
for a in axs.ravel(): a.axis("off")
for i in range(16):
    a = axs.ravel()[i + 1]; a.imshow(fmaps[:, :, i], cmap="viridis"); a.set_title(f"f{i}", fontsize=8)
plt.suptitle("Conv1 feature maps for one test digit"); plt.show()
