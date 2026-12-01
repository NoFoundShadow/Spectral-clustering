"""NJW với đồ thị m-NN thưa cho dữ liệu lớn (không tạo ma trận n x n đặc).

Cùng thuật toán với ``spectral_clustering(..., graph="knn")``: đồ thị m-NN
đối xứng theo quy tắc OR, trọng số RBF, ``L_sym = I - D^{-1/2} W D^{-1/2}``.
Vì ``λ(L_sym) = 1 - ν(S)`` với ``S = D^{-1/2} W D^{-1/2}``, k trị riêng nhỏ
nhất của ``L_sym`` ứng với k trị riêng lớn nhất của ``S`` (``eigsh``,
``which="LA"``).
"""

import time

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def _check_gamma(gamma: float) -> float:
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    return gamma


def knn_rbf_affinity_sparse(
    Z: ArrayLike, gamma: float, n_neighbors: int
) -> sp.csr_matrix:
    """Return a symmetric CSR float32 m-NN graph (OR rule) with RBF weights.

    Neighbors come from ``NearestNeighbors`` (the point itself is excluded);
    squared distances of kept edges are recomputed in float64 so the weights
    match ``graphs.knn_rbf_affinity``. The diagonal is zero.
    """
    points, gamma = _validate_graph_inputs(Z, gamma, n_neighbors)
    neighbors = knn_indices(points, n_neighbors)
    return rbf_graph_from_neighbors(points, neighbors, gamma)


def _validate_graph_inputs(
    Z: ArrayLike, gamma: float, n_neighbors: int
) -> tuple[NDArray, float]:
    gamma = _check_gamma(gamma)
    points = np.asarray(Z)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError("Z must have shape (n_samples, n_features)")
    if not np.all(np.isfinite(points)):
        raise ValueError("Z must contain only finite values")
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
        raise ValueError("n_neighbors must be an integer")
    if not 1 <= n_neighbors <= points.shape[0] - 1:
        raise ValueError("n_neighbors must be between 1 and n_samples - 1")
    return points, gamma


def knn_indices(points: NDArray, n_neighbors: int) -> NDArray[np.intp]:
    """Return the ``n_neighbors`` nearest neighbors of each point (itself excluded)."""
    nn = NearestNeighbors(n_neighbors=n_neighbors).fit(points)
    return nn.kneighbors(return_distance=False)


def rbf_graph_from_neighbors(
    points: NDArray, neighbors: NDArray[np.intp], gamma: float
) -> sp.csr_matrix:
    """Build the OR-symmetrized RBF graph from a neighbor index table."""
    n_samples, n_neighbors = neighbors.shape
    rows = np.repeat(np.arange(n_samples), n_neighbors)
    cols = neighbors.ravel()
    diff = points[rows].astype(np.float64) - points[cols].astype(np.float64)
    weights = np.exp(-gamma * np.einsum("ij,ij->i", diff, diff))

    A = sp.csr_matrix((weights, (rows, cols)), shape=(n_samples, n_samples))
    # kneighbors() without X excludes each query point, so the diagonal stays 0
    W = A.maximum(A.T).astype(np.float32).tocsr()
    W.eliminate_zeros()
    return W


def estimate_gamma(Z: ArrayLike, n_pairs: int = 1_000_000, seed: int = 42) -> float:
    """Return ``1 / median ||z_i - z_j||^2`` over random pairs with ``i < j``."""
    points = np.asarray(Z)
    n_samples = points.shape[0]
    if n_samples < 2:
        raise ValueError("Z must contain at least two samples")
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n_samples, size=n_pairs)
    j = rng.integers(0, n_samples, size=n_pairs)
    keep = i != j
    i, j = np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])

    squared = np.empty(len(i), dtype=np.float64)
    chunk = 200_000
    for start in range(0, len(i), chunk):
        stop = start + chunk
        diff = points[i[start:stop]].astype(np.float64) - points[j[start:stop]].astype(np.float64)
        squared[start:stop] = np.einsum("ij,ij->i", diff, diff)
    median = float(np.median(squared))
    if median <= 0:
        raise ValueError("median squared distance is zero")
    return 1.0 / median


def sparse_njw(
    Z: ArrayLike,
    k: int,
    gamma: float,
    n_neighbors: int = 10,
    seed: int = 42,
) -> tuple[NDArray[np.int64], dict]:
    """Cluster with NJW on a sparse m-NN RBF graph.

    Returns the labels and diagnostics: the k smallest eigenvalues of
    ``L_sym`` (ascending), number of connected components, nnz, degree
    statistics, per-step wall times (seconds) and the row-normalized
    embedding ``T``.
    """
    points, gamma = _validate_graph_inputs(Z, gamma, n_neighbors)
    timings = {}
    start = time.perf_counter()
    neighbors = knn_indices(points, n_neighbors)
    timings["neighbors"] = time.perf_counter() - start
    start = time.perf_counter()
    W = rbf_graph_from_neighbors(points, neighbors, gamma)
    timings["build_W"] = time.perf_counter() - start
    n_samples = W.shape[0]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    if not 1 <= k < n_samples:
        raise ValueError("k must be between 1 and n_samples - 1")

    degrees = np.asarray(W.sum(axis=1, dtype=np.float64)).ravel()
    if np.any(degrees == 0):
        raise ValueError("Cannot normalize a graph with a zero-degree node")

    inv_sqrt = sp.diags(1.0 / np.sqrt(degrees))
    S = (inv_sqrt @ W.astype(np.float64) @ inv_sqrt).tocsr()

    start = time.perf_counter()
    v0 = np.random.default_rng(seed).uniform(-1.0, 1.0, size=n_samples)
    nu, vectors = eigsh(S, k=k, which="LA", v0=v0)
    order = np.argsort(1.0 - nu, kind="stable")
    eigenvalues = (1.0 - nu)[order]
    U = vectors[:, order]
    timings["eigsh"] = time.perf_counter() - start

    start = time.perf_counter()
    row_norms = np.linalg.norm(U, axis=1, keepdims=True)
    if np.any(row_norms == 0):
        raise ValueError("Cannot normalize a zero row in the spectral embedding")
    T = U / row_norms
    timings["row_normalize"] = time.perf_counter() - start

    start = time.perf_counter()
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(T)
    timings["kmeans_T"] = time.perf_counter() - start
    n_components, _ = connected_components(W, directed=False)
    diagnostics = {
        "eigenvalues": eigenvalues,
        "n_components": int(n_components),
        "nnz": int(W.nnz),
        "degree_min": float(degrees.min()),
        "degree_mean": float(degrees.mean()),
        "degree_max": float(degrees.max()),
        "timings": timings,
        "embedding": T,
    }
    return labels.astype(np.int64), diagnostics
