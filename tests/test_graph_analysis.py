import numpy as np
import scipy.sparse as sp
from sklearn.datasets import make_blobs

from spectral_clustering.graph_analysis import (
    cross_weight_ratio,
    first_neighbor_disagreement,
    indicator_gap,
    lambda2_lower_bound,
    ncut_of_partition,
    neighbor_purity,
    rbf_graph_chunked,
)
from spectral_clustering.graphs import normalized_laplacian
from spectral_clustering.sparse_spectral import knn_indices, rbf_graph_from_neighbors


def two_blocks():
    """Two disconnected complete blocks of sizes 4 and 6 with unit weights."""
    sizes = (4, 6)
    W = np.zeros((10, 10))
    W[:4, :4] = 1.0
    W[4:, 4:] = 1.0
    np.fill_diagonal(W, 0.0)
    y = np.repeat([0, 1], sizes)
    return W, y


def test_disconnected_blocks_dense_and_sparse():
    W, y = two_blocks()
    for graph in (W, sp.csr_matrix(W)):
        assert cross_weight_ratio(graph, y) == 0.0
        result = ncut_of_partition(graph, y)
        assert result["ncut"] == 0.0
        assert result["vol_V"] == 12 + 30
        assert (result["vol_min"], result["vol_max"]) == (12, 30)

    _, vectors = np.linalg.eigh(normalized_laplacian(W))
    assert abs(indicator_gap(vectors[:, :2], W, y)) < 1e-10


def test_cross_weight_ratio_and_ncut_small_example():
    # path 0-1-2 with weights 1 and 3, partition {0,1} | {2}
    W = np.array([[0, 1, 0], [1, 0, 3], [0, 3, 0]], dtype=float)
    y = np.array([0, 0, 1])
    assert np.isclose(cross_weight_ratio(W, y), 6 / 8)
    # cut = 3, vol({0,1}) = 5, vol({2}) = 3
    assert np.isclose(ncut_of_partition(W, y)["ncut"], 3 / 5 + 3 / 3)


def test_complete_graph_lambda2_equals_bound():
    n = 7
    W = np.ones((n, n)) - np.eye(n)
    eigenvalues = np.linalg.eigvalsh(normalized_laplacian(W))
    assert np.isclose(eigenvalues[1], n / (n - 1))
    assert np.isclose(lambda2_lower_bound(W)["bound"], n / (n - 1))


def test_lambda2_bound_holds_on_rbf_graph():
    X, _ = make_blobs(n_samples=60, centers=3, random_state=0)
    sq = ((X[:, None] - X[None]) ** 2).sum(-1)
    W = np.exp(-0.05 * sq)
    np.fill_diagonal(W, 0.0)
    lambda2 = np.linalg.eigvalsh(normalized_laplacian(W))[1]
    assert lambda2 >= lambda2_lower_bound(W)["bound"] - 1e-12


def test_neighbor_purity_and_first_disagreement():
    y = np.array([0, 0, 1, 1])
    nb = np.array([[1, 2], [0, 3], [0, 3], [2, 1]])
    assert neighbor_purity(nb, y) == 0.5
    assert first_neighbor_disagreement(nb, y) == 0.25


def test_rbf_graph_chunked_matches_unchunked():
    X, _ = make_blobs(n_samples=120, centers=3, random_state=1)
    nb = knn_indices(X, 9)
    expected = rbf_graph_from_neighbors(X, nb, 0.3)
    actual = rbf_graph_chunked(X, nb, 0.3, chunk=37)
    assert (expected != actual).nnz == 0
