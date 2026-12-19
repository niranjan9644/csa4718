# Experiment 18: RNN, LSTM and GRU Hyperparameter Experimentation with KerasTuner
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
import keras_tuner as kt

np.random.seed(0); tf.random.set_seed(0)
t = np.arange(1800)
sig = np.sin(0.07 * t) + 0.5 * np.sin(0.31 * t) + 0.05 * np.random.randn(len(t))
sig = (sig - sig.mean()) / sig.std()
L = 30
X = np.array([sig[i:i + L] for i in range(len(sig) - L)])[..., None]; y = sig[L:]
cut = int(0.7 * len(X)); cut2 = int(0.85 * len(X))
Xtr, ytr = X[:cut], y[:cut]; Xva, yva = X[cut:cut2], y[cut:cut2]; Xte, yte = X[cut2:], y[cut2:]

def build_model(hp):
    cell = {"RNN": keras.layers.SimpleRNN, "LSTM": keras.layers.LSTM, "GRU": keras.layers.GRU}[
        hp.Choice("cell_type", ["RNN", "LSTM", "GRU"])]
    units = hp.Choice("units", [16, 32, 64])
    drop = hp.Choice("dropout", [0.0, 0.1, 0.2])
    lr = hp.Choice("learning_rate", [1e-2, 3e-3, 1e-3])
    model = keras.Sequential([keras.layers.Input((L, 1)), cell(units, dropout=drop), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model

tuner = kt.RandomSearch(build_model, objective="val_loss", max_trials=12, seed=0, overwrite=True,
                        directory="kt_runs", project_name="rnn_lstm_gru")
tuner.search_space_summary()
tuner.search(Xtr, ytr, validation_data=(Xva, yva), epochs=12, batch_size=32, verbose=0)

rows = []
for tr in tuner.oracle.get_best_trials(num_trials=12):
    d = dict(tr.hyperparameters.values); d["val_loss"] = tr.score; rows.append(d)
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\nAll trials (sorted by validation MSE):")
print(res.round(5).to_string(index=False))

best_hp = tuner.get_best_hyperparameters(1)[0]
print("\nBest hyperparameters:", best_hp.values)
best = tuner.hypermodel.build(best_hp)
best.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), epochs=20, batch_size=32, verbose=0)
rmse = np.sqrt(np.mean((best.predict(Xte, verbose=0).ravel() - yte) ** 2))
print("Best model retrained on train+val -> test RMSE = %.4f" % rmse)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
by = res.groupby("cell_type")["val_loss"].min().sort_values()
ax[0].bar(by.index, by.values, color=["tab:green", "tab:blue", "tab:orange"][:len(by)])
ax[0].set_yscale("log"); ax[0].set_title("Best validation MSE per cell type"); ax[0].set_ylabel("val MSE")
for ct, g in res.groupby("cell_type"):
    ax[1].scatter(g["units"] + np.random.randn(len(g)) * 0.8, g["val_loss"], label=ct, s=60)
ax[1].set_yscale("log"); ax[1].set_xlabel("units"); ax[1].set_title("All trials: val MSE vs units"); ax[1].legend()
plt.tight_layout(); plt.show()
