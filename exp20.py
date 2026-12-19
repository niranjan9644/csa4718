# Experiment 20: Probabilistic PCA and Reconstruction Analysis
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits

rng = np.random.RandomState(0)

# ---- synthetic data: 3 latent factors in 10 dimensions + isotropic noise ----
N, D, q_true, sigma_true = 1000, 10, 3, 0.5
W_true = rng.randn(D, q_true) * 2.0
Z = rng.randn(N, q_true)
mu_true = rng.randn(D)
X = Z @ W_true.T + mu_true + sigma_true * rng.randn(N, D)

def ppca_fit(X, q):
    """Closed-form maximum-likelihood PPCA (Tipping & Bishop, 1999)."""
    mu = X.mean(0); S = np.cov(X, rowvar=False, bias=True)
    vals, vecs = np.linalg.eigh(S); idx = np.argsort(vals)[::-1]; vals, vecs = vals[idx], vecs[:, idx]
    sigma2 = vals[q:].mean()                                   # average of discarded eigenvalues
    W = vecs[:, :q] @ np.diag(np.sqrt(np.maximum(vals[:q] - sigma2, 0)))
    return mu, W, sigma2

def ppca_loglik(X, mu, W, sigma2):
    D = X.shape[1]; C = W @ W.T + sigma2 * np.eye(D)
    _, logdet = np.linalg.slogdet(C); Xc = X - mu
    return -0.5 * (D * np.log(2 * np.pi) + logdet + np.einsum("ij,jk,ik->i", Xc, np.linalg.inv(C), Xc)).mean()

mu, W, s2 = ppca_fit(X, 3)
print("True noise variance     :", sigma_true ** 2)
print("Estimated noise variance: %.4f" % s2)

# posterior mean of latent variable and reconstruction
M = W.T @ W + s2 * np.eye(3)
Ez = (X - mu) @ W @ np.linalg.inv(M)            # E[z|x] = M^-1 W^T (x-mu)
X_rec = Ez @ W.T + mu
print("Reconstruction MSE (q=3): %.4f" % np.mean((X - X_rec) ** 2))

# ---- model selection by log-likelihood ----
print("\n q | avg log-likelihood | est. noise var | recon MSE | sklearn PCA.score")
lls, mses = [], []
for q in range(1, 9):
    m_, W_, s_ = ppca_fit(X, q); M_ = W_.T @ W_ + s_ * np.eye(q)
    rec = (X - m_) @ W_ @ np.linalg.inv(M_) @ W_.T + m_
    ll = ppca_loglik(X, m_, W_, s_); mse = np.mean((X - rec) ** 2)
    lls.append(ll); mses.append(mse)
    print(f"{q:2d} | {ll:18.4f} | {s_:14.4f} | {mse:9.4f} | {PCA(q).fit(X).score(X):10.4f}")
print("sklearn PCA(n_components='mle') selects:", PCA(n_components="mle", svd_solver="full").fit(X).n_components_, "(true = 3)")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
ax[0].plot(range(1, 9), lls, "o-"); ax[0].axvline(3, color="r", ls="--", label="true q=3"); ax[0].legend()
ax[0].set_title("PPCA average log-likelihood"); ax[0].set_xlabel("latent dim q"); ax[0].grid(True)
ax[1].plot(range(1, 9), mses, "o-"); ax[1].axhline(sigma_true ** 2, color="gray", ls=":", label="noise var floor")
ax[1].legend(); ax[1].set_title("Reconstruction MSE"); ax[1].set_xlabel("latent dim q"); ax[1].grid(True)
ax[2].scatter(X[:, 0], X_rec[:, 0], s=6, alpha=0.5); lim = [X[:, 0].min(), X[:, 0].max()]
ax[2].plot(lim, lim, "r--"); ax[2].set_xlabel("original feature 0"); ax[2].set_ylabel("reconstructed"); ax[2].set_title("Reconstruction (q=3)")
plt.tight_layout(); plt.show()

# ---- PPCA on digits: reconstruction and denoising ----
d = load_digits(); Xd = d.data / 16.0
noisy = Xd + 0.25 * rng.randn(*Xd.shape)
mu_d, W_d, s_d = ppca_fit(noisy, 15)
M_d = W_d.T @ W_d + s_d * np.eye(15)
den = (noisy - mu_d) @ W_d @ np.linalg.inv(M_d) @ W_d.T + mu_d
print("\nDigits: noisy-input MSE vs clean = %.4f, PPCA-reconstruction MSE vs clean = %.4f, estimated noise var = %.4f"
      % (np.mean((noisy - Xd) ** 2), np.mean((den - Xd) ** 2), s_d))
fig, axs = plt.subplots(3, 8, figsize=(13, 5.2))
for i in range(8):
    for r, (img, name) in enumerate([(Xd[i], "clean"), (noisy[i], "noisy"), (den[i], "PPCA recon")]):
        axs[r, i].imshow(img.reshape(8, 8), cmap="gray_r"); axs[r, i].axis("off")
        if i == 0: axs[r, i].set_title(name, loc="left", fontsize=9)
plt.show()
