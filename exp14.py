# Experiment 14: Unfolded RNN Architecture Visualization
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

# ---- Folded vs unfolded computational graph with NetworkX ----
fig, ax = plt.subplots(2, 1, figsize=(13, 8))
G = nx.DiGraph()
G.add_edges_from([("x", "h"), ("h", "h"), ("h", "y")])
pos = {"x": (0, 0), "h": (0, 1), "y": (0, 2)}
nx.draw(G, pos, ax=ax[0], with_labels=True, node_size=1800, node_color="lightblue", font_size=13,
        arrows=True, arrowsize=20, connectionstyle="arc3,rad=0.0")
ax[0].set_title("Folded RNN (recurrent self-loop on h)"); ax[0].set_xlim(-1, 1)

T = 4
U = nx.DiGraph(); pos = {}
for t in range(1, T + 1):
    U.add_edge(f"x{t}", f"h{t}"); U.add_edge(f"h{t}", f"y{t}")
    pos.update({f"x{t}": (t * 2, 0), f"h{t}": (t * 2, 1), f"y{t}": (t * 2, 2)})
    if t > 1: U.add_edge(f"h{t-1}", f"h{t}")
U.add_edge("h0", "h1"); pos["h0"] = (0, 1)
colors = ["lightgreen" if n.startswith("x") else "lightblue" if n.startswith("h") else "salmon" for n in U.nodes]
nx.draw(U, pos, ax=ax[1], with_labels=True, node_size=1500, node_color=colors, font_size=11, arrowsize=18)
ax[1].set_title(f"RNN unfolded through time ({T} steps): shared weights U (x->h), W (h->h), V (h->y)")
plt.tight_layout(); plt.show()

# ---- Keras SimpleRNN: sequence of hidden states ----
tf.random.set_seed(0); np.random.seed(0)
T, F, H = 5, 3, 4
inp = keras.layers.Input((T, F))
rnn = keras.layers.SimpleRNN(H, activation="tanh", return_sequences=True, name="rnn")
model = keras.Model(inp, rnn(inp))
model.summary()
x = np.random.randn(1, T, F).astype("float32")
H_keras = model.predict(x, verbose=0)[0]

# ---- Manual unrolling: h_t = tanh(x_t U + h_{t-1} W + b) ----
U_, W_, b_ = rnn.get_weights()
print("\nShapes -> U (input kernel):", U_.shape, " W (recurrent kernel):", W_.shape, " b:", b_.shape)
print("Parameter count = F*H + H*H + H =", F * H + H * H + H)
h = np.zeros(H); H_manual = []
for t in range(T):
    h = np.tanh(x[0, t] @ U_ + h @ W_ + b_); H_manual.append(h)
H_manual = np.array(H_manual)
print("\nHidden states from Keras:\n", np.round(H_keras, 4))
print("Hidden states from manual unrolling:\n", np.round(H_manual, 4))
print("Identical:", np.allclose(H_keras, H_manual, atol=1e-5))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
im = ax[0].imshow(x[0].T, cmap="coolwarm", aspect="auto"); ax[0].set_title("Input sequence x (features x time)")
ax[0].set_xlabel("time step"); plt.colorbar(im, ax=ax[0])
im = ax[1].imshow(H_keras.T, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1); ax[1].set_title("Hidden states h_t (units x time)")
ax[1].set_xlabel("time step"); plt.colorbar(im, ax=ax[1])
plt.tight_layout(); plt.show()
