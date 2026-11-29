from spectral_clustering.evaluation import calculate_ari, calculate_nmi


def test_metrics_are_invariant_to_permuted_cluster_ids() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [1, 1, 0, 0]

    assert calculate_ari(y_true, y_pred) == 1.0
    assert calculate_nmi(y_true, y_pred) == 1.0
