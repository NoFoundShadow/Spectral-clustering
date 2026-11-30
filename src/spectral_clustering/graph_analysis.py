"""Đại lượng giải thích vì sao đồ thị m-NN tốt hơn đồ thị đầy đủ.

Ký hiệu khớp báo cáo: W đối xứng, ``d_i = sum_l w_il``, ``vol(A) = sum_{i in A} d_i``,
phân hoạch theo nhãn ``C = {A_1, ..., A_k}``, ``S = D^{-1/2} W D^{-1/2}``,
``L_sym = I - S``. W có thể là ma trận đặc hoặc thưa (scipy.sparse).
"""

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray


def _labels(y: ArrayLike, n_samples: int) -> tuple[NDArray[np.intp], int]:
    y = np.asarray(y)
    if y.shape != (n_samples,):
        raise ValueError("y must have one label per node")
    _, codes = np.unique(y, return_inverse=True)
    return codes.ravel(), int(codes.max()) + 1


def _indicator(codes: NDArray[np.intp], k: int) -> sp.csr_matrix:
    n_samples = len(codes)
    return sp.csr_matrix(
        (np.ones(n_samples), (np.arange(n_samples), codes)), shape=(n_samples, k)
    )


def _block_weights(W, y: ArrayLike) -> NDArray[np.float64]:
    """Return the k x k matrix ``M[a, b] = sum_{i in A_a, l in A_b} w_il``."""
    codes, k = _labels(y, W.shape[0])
    H = _indicator(codes, k)
    if sp.issparse(W):
        M = H.T @ (W.astype(np.float64) @ H)
        return np.asarray(M.todense())
    Hd = H.toarray()
    return Hd.T @ np.asarray(W, dtype=np.float64) @ Hd


def degrees(W) -> NDArray[np.float64]:
    """Return ``d_i = sum_l w_il``."""
    if sp.issparse(W):
        return np.asarray(W.sum(axis=1, dtype=np.float64)).ravel()
    return np.asarray(W, dtype=np.float64).sum(axis=1)


def cross_weight_ratio(W, y: ArrayLike) -> float:
    """Return ``rho = sum_{y_i != y_l} w_il / sum_{i,l} w_il``."""
    M = _block_weights(W, y)
    total = M.sum()
    if total <= 0:
        raise ValueError("W has no positive weight")
    return float((total - np.trace(M)) / total)


def ncut_of_partition(W, y: ArrayLike) -> dict:
    """Return ``Ncut(C) = sum_j cut(A_j, Ā_j) / vol(A_j)`` with vol(V), min/max vol(A_j)."""
    M = _block_weights(W, y)
    vol = M.sum(axis=1)
    if np.any(vol <= 0):
        raise ValueError("every class must have positive volume")
    cut = vol - np.diag(M)
    return {
        "ncut": float(np.sum(cut / vol)),
        "vol_V": float(vol.sum()),
        "vol_min": float(vol.min()),
        "vol_max": float(vol.max()),
    }


def indicator_gap(U: ArrayLike, W, y: ArrayLike) -> float:
    """Return ``s = k - ||U^T Z_C||_F^2``.

    ``Z_C[i, y_i] = sqrt(d_i / vol(A_{y_i}))`` has orthonormal columns; U holds
    k orthonormal eigenvectors (of S or L_sym). ``s = 0`` when span(U)
    contains span(Z_C) and ``s = k`` when the two subspaces are orthogonal.
    """
    U = np.asarray(U, dtype=np.float64)
    d = degrees(W)
    codes, k = _labels(y, len(d))
    if U.shape != (len(d), k):
        raise ValueError("U must have shape (n_samples, number of classes)")
    vol = np.bincount(codes, weights=d, minlength=k)
    Z = np.zeros((len(d), k))
    Z[np.arange(len(d)), codes] = np.sqrt(d / vol[codes])
    return float(k - np.linalg.norm(U.T @ Z) ** 2)


def neighbor_purity(nb: ArrayLike, y: ArrayLike) -> float:
    """Return the fraction of (i, l in nb[i]) with ``y_l = y_i``."""
    nb = np.asarray(nb)
    y = np.asarray(y)
    return float(np.mean(y[nb] == y[:, None]))


def first_neighbor_disagreement(nb: ArrayLike, y: ArrayLike) -> float:
    """Return the fraction of points whose nearest neighbor ``nb[i, 0]`` has another label."""
    nb = np.asarray(nb)
    y = np.asarray(y)
    return float(np.mean(y[nb[:, 0]] != y))


def lambda2_lower_bound(W: ArrayLike) -> dict:
    """Return ``n * w_min / d_max`` (w_min over i != l) for a dense W.

    Bound for λ2(L_sym): with ``w_il >= w_min`` and ``d_i <= d_max``,
    ``L_sym ⪰ (n w_min / d_max)(I - D^{1/2} 1 1^T D^{1/2} / vol(V))``.
    """
    W = np.asarray(W, dtype=np.float64)
    n_samples = W.shape[0]
    off = ~np.eye(n_samples, dtype=bool)
    w_min = float(W[off].min())
    d_max = float(W.sum(axis=1).max())
    return {"bound": n_samples * w_min / d_max, "w_min": w_min, "d_max": d_max}


def rbf_graph_chunked(
    points: ArrayLike, neighbors: NDArray[np.intp], gamma: float, chunk: int = 500_000
) -> sp.csr_matrix:
    """Same graph as ``sparse_spectral.rbf_graph_from_neighbors``, weights computed in chunks.

    Avoids the ``(n m) x p`` float64 temporary when m is large.
    """
    points = np.asarray(points)
    n_samples, n_neighbors = neighbors.shape
    rows = np.repeat(np.arange(n_samples), n_neighbors)
    cols = neighbors.ravel()
    weights = np.empty(len(rows), dtype=np.float64)
    for start in range(0, len(rows), chunk):
        stop = start + chunk
        diff = points[rows[start:stop]].astype(np.float64) - points[cols[start:stop]].astype(np.float64)
        weights[start:stop] = np.exp(-gamma * np.einsum("ij,ij->i", diff, diff))
    A = sp.csr_matrix((weights, (rows, cols)), shape=(n_samples, n_samples))
    W = A.maximum(A.T).astype(np.float32).tocsr()
    W.eliminate_zeros()
    return W
