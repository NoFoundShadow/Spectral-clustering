import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from spectral_clustering.graphs import knn_rbf_affinity, normalized_laplacian
from spectral_clustering.sparse_spectral import (
    estimate_gamma,
    knn_rbf_affinity_sparse,
    sparse_njw,
)
from spectral_clustering.spectral import spectral_clustering


@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.6, random_state=0)
    return X, y


def test_sparse_affinity_matches_dense(blobs):
    X, _ = blobs
    W_sparse = knn_rbf_affinity_sparse(X, gamma=0.5, n_neighbors=8)
    W_dense = knn_rbf_affinity(X, gamma=0.5, n_neighbors=8)

    assert W_sparse.format == "csr" and W_sparse.dtype == np.float32
    assert np.all(W_sparse.diagonal() == 0)
    assert abs(W_sparse - W_sparse.T).max() == 0
    np.testing.assert_allclose(W_sparse.toarray(), W_dense, atol=1e-6)
    np.testing.assert_array_equal(W_sparse.toarray() > 0, W_dense > 0)


def test_eigsh_eigenvalues_match_dense_eigh(blobs):
    X, _ = blobs
    _, diagnostics = sparse_njw(X, k=3, gamma=0.5, n_neighbors=8)
    W_dense = knn_rbf_affinity_sparse(X, gamma=0.5, n_neighbors=8).toarray().astype(np.float64)
    expected = np.linalg.eigvalsh(normalized_laplacian(W_dense))[:3]

    np.testing.assert_allclose(diagnostics["eigenvalues"], expected, atol=1e-6)
    assert np.all(np.diff(diagnostics["eigenvalues"]) >= 0)


def test_sparse_njw_matches_dense_knn(blobs):
    X, y = blobs
    labels, diagnostics = sparse_njw(X, k=3, gamma=0.5, n_neighbors=8, seed=42)
    dense = spectral_clustering(X, 3, gamma=0.5, seed=42, graph="knn", n_neighbors=8)

    assert adjusted_rand_score(dense, labels) == 1.0
    assert adjusted_rand_score(y, labels) == 1.0
    assert diagnostics["n_components"] >= 1
    assert diagnostics["nnz"] == knn_rbf_affinity_sparse(X, 0.5, 8).nnz


def test_sparse_njw_rejects_zero_degree():
    # Two far-apart pairs: with a huge gamma every weight underflows to 0
    X = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    with pytest.raises(ValueError, match="zero-degree"):
        sparse_njw(X, k=2, gamma=1e6, n_neighbors=1)


def test_estimate_gamma_is_inverse_median():
    X = np.array([[0.0], [1.0], [3.0]])
    # squared distances of the three pairs: 1, 9, 4 -> median 4
    assert estimate_gamma(X, n_pairs=20_000, seed=0) == pytest.approx(0.25)
