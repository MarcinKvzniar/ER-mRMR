import numpy as np
from sklearn.linear_model import lars_path
from sklearn.preprocessing import scale


def centred(K):
    "Centre every block Gram K[b] (axes 1, 2), scale it to unit Frobenius norm, stack the blocks"
    K = K - K.mean(1, keepdims=True) - K.mean(2, keepdims=True) + K.mean((1, 2), keepdims=True)
    K = K / (np.linalg.norm(K, axis=(1, 2), keepdims=True) + 1e-12)

    return K.reshape(-1, *K.shape[3:])


def hsic_lasso(X, y, k, B=20, M=3, random_state=0):
    "Block HSIC Lasso (Climente-Gonzalez et al. 2019): order of entry on the nonnegative LARS path"
    rng = np.random.default_rng(random_state)
    n = len(X)
    idx = np.concatenate([rng.permutation(n)[:n // B * B] for _ in range(M)]).reshape(-1, B)
    
    Xb, yb = scale(X)[idx], y[idx]
    Kx = centred(np.exp(-0.5 * (Xb[:, :, None] - Xb[:, None]) ** 2))
    same = yb[:, :, None] == yb[:, None]
    L = centred(same / same.sum(2, keepdims=True))
    active = list(lars_path(Kx, L, method="lasso", positive=True, max_iter=k)[1])
    rest = [j for j in np.argsort(-(Kx.T @ L)) if j not in active]

    return np.array(active + rest)[:k]
