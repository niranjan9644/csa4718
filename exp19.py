# Experiment 19: PCA and Explained Variance Analysis
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

digits = load_digits()
X, y = digits.data, digits.target
Xs = StandardScaler().fit_transform(X)
print("Data shape:", X.shape)

pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
print("\nFirst 10 explained-variance ratios:", np.round(evr[:10], 4))
for target in [0.80, 0.90, 0.95, 0.99]:
    print(f"Components needed for {int(target*100)}% variance: {np.searchsorted(cum, target) + 1}")

# ---- verify with manual eigen-decomposition of the covariance matrix ----
C = np.cov(Xs, rowvar=False)
vals = np.sort(np.linalg.eigvalsh(C))[::-1]
print("\nManual eigenvalues match sklearn explained_variance_:", np.allclose(vals[:20], pca.explained_variance_[:20]))

# ---- reconstruction error vs number of components ----
ks = [2, 5, 10, 20, 30, 40, 50, 64]
errs = []
for k in ks:
    p = PCA(n_components=k).fit(Xs)
    rec = p.inverse_transform(p.transform(Xs))
    errs.append(np.mean((Xs - rec) ** 2))
print("\nComponents | Reconstruction MSE")
for k, e in zip(ks, errs): print(f"{k:10d} | {e:.4f}")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].bar(range(1, 21), evr[:20]); ax[0].set_title("Scree plot (first 20 components)")
ax[0].set_xlabel("Component"); ax[0].set_ylabel("Explained variance ratio")
ax[1].plot(range(1, 65), cum, "o-", ms=3); ax[1].axhline(0.95, color="r", ls="--", label="95%")
ax[1].set_title("Cumulative explained variance"); ax[1].set_xlabel("Number of components"); ax[1].legend(); ax[1].grid(True)
Z = PCA(n_components=2).fit_transform(Xs)
sc = ax[2].scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=8); plt.colorbar(sc, ax=ax[2])
ax[2].set_title("Digits projected onto first 2 principal components")
plt.tight_layout(); plt.show()

fig, axs = plt.subplots(2, 6, figsize=(13, 4.5))
for i in range(6):
    axs[0, i].imshow(pca.components_[i].reshape(8, 8), cmap="coolwarm"); axs[0, i].set_title(f"PC{i+1}"); axs[0, i].axis("off")
sample = Xs[0]
for i, k in enumerate([2, 5, 10, 20, 40, 64]):
    p = PCA(n_components=k).fit(Xs)
    axs[1, i].imshow(p.inverse_transform(p.transform(sample.reshape(1, -1))).reshape(8, 8), cmap="gray_r")
    axs[1, i].set_title(f"{k} comps"); axs[1, i].axis("off")
plt.suptitle("Top: principal axes. Bottom: reconstruction of one digit"); plt.show()
