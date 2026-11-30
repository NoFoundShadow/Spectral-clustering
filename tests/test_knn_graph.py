import numpy as np
import pytest

from spectral_clustering.datasets import make_synthetic
from spectral_clustering.graphs import knn_rbf_affinity
from spectral_clustering.preprocessing import standardize_features
from spectral_clustering.spectral import spectral_clustering


def test_knn_graph_matches_hand_calculation() -> None:
    # Láng giềng gần nhất (m=1): 0->1, 1->0, 2->1, 3->2.
    # Quy tắc OR giữ {0,1}, {1,2}, {2,3}; cạnh {2,3} chỉ có vì 3 chọn 2.
    X = np.array([[0.0], [1.0], [3.0], [6.0]])
    gamma = 0.1

    W = knn_rbf_affinity(X, gamma=gamma, n_neighbors=1)

    a, b, c = np.exp(-0.1 * 1), np.exp(-0.1 * 4), np.exp(-0.1 * 9)
    expected = np.array(
        [
            [0, a, 0, 0],
            [a, 0, b, 0],
            [0, b, 0, c],
            [0, 0, c, 0],
        ]
    )
    np.testing.assert_allclose(W, expected)


def test_knn_graph_properties() -> None:
    X, _ = make_synthetic("moons", n_samples=60, seed=0)
    m = 5

    W = knn_rbf_affinity(X, gamma=2.0, n_neighbors=m)

    np.testing.assert_array_equal(W, W.T)
    assert np.all(W >= 0)
    np.testing.assert_array_equal(np.diag(W), 0.0)
    assert np.all((W > 0).sum(axis=1) >= m)


@pytest.mark.parametrize("n_neighbors", [0, 4, 2.5, True, "2"])
def test_knn_graph_rejects_invalid_n_neighbors(n_neighbors) -> None:
    X = np.array([[0.0], [1.0], [3.0], [6.0]])
    with pytest.raises(ValueError, match="n_neighbors"):
        knn_rbf_affinity(X, gamma=1.0, n_neighbors=n_neighbors)


@pytest.mark.parametrize("gamma", [0.0, -1.0, np.inf, np.nan])
def test_knn_graph_rejects_invalid_gamma(gamma) -> None:
    X = np.array([[0.0], [1.0], [3.0], [6.0]])
    with pytest.raises(ValueError, match="gamma"):
        knn_rbf_affinity(X, gamma=gamma, n_neighbors=1)


def test_spectral_knn_separates_two_pairs() -> None:
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    labels = spectral_clustering(
        X, n_clusters=2, gamma=0.5, seed=42, graph="knn", n_neighbors=1
    )

    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_spectral_default_full_graph_keeps_previous_labels() -> None:
    # Nhãn kỳ vọng lấy từ spectral_clustering trước khi thêm tham số graph.
    X = np.array(
        [
            [0.0, 0.0], [0.2, 0.1], [0.1, 0.3],
            [3.0, 3.0], [3.2, 2.9], [2.9, 3.1],
            [0.0, 3.0], [0.2, 3.1],
        ]
    )
    expected = [1, 1, 1, 0, 0, 0, 2, 2]

    default = spectral_clustering(X, n_clusters=3, gamma=1.0, seed=0)
    explicit = spectral_clustering(X, n_clusters=3, gamma=1.0, seed=0, graph="full")

    assert default.tolist() == expected
    assert explicit.tolist() == expected


def test_spectral_rejects_unknown_graph() -> None:
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    with pytest.raises(ValueError, match="graph"):
        spectral_clustering(X, n_clusters=2, graph="epsilon")


def test_standardized_knn_graph_has_positive_degrees() -> None:
    X, _ = make_synthetic("circles", seed=42)
    W = knn_rbf_affinity(standardize_features(X), gamma=5.0, n_neighbors=10)
    assert np.all(W.sum(axis=1) > 0)
