"""Run the pre-registered m-NN graph experiment (m = 10, no parameter search).

Run this file from the repository root. It reuses the synthetic data of
``run_experiments.py`` and adds the full 1797-sample Digits dataset. The main
15-row table and its arrays are only read, never rewritten.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.datasets import load_digits

from run_experiments import (
    SEED,
    SPECTRAL_GAMMA,
    SYNTHETIC_CONFIGS,
    SYNTHETIC_SAMPLES,
    _json_params,
    _k_distance_eps,
    _median_gamma,
    _result_row,
)
from spectral_clustering.baselines import run_dbscan, run_kmeans
from spectral_clustering.datasets import make_synthetic
from spectral_clustering.graphs import knn_rbf_affinity, rbf_affinity
from spectral_clustering.preprocessing import standardize_features
from spectral_clustering.spectral import spectral_clustering

N_NEIGHBORS = 10
DBSCAN_MIN_SAMPLES = 5

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_ARRAY_PATH = REPO_ROOT / "results" / "data" / "experiment_outputs.npz"
TABLE_PATH = REPO_ROOT / "results" / "tables" / "results_knn.csv"
DIAGNOSTICS_PATH = REPO_ROOT / "results" / "tables" / "knn_graph_diagnostics.csv"
ARRAY_PATH = REPO_ROOT / "results" / "data" / "knn_outputs.npz"


def _spectral_params(
    *,
    graph: str,
    gamma: float,
    gamma_method: str,
    n_clusters: int,
) -> str:
    params: dict[str, Any] = {
        "affinity": "rbf",
        "gamma": gamma,
        "gamma_method": gamma_method,
        "graph": graph,
        "laplacian": "symmetric_normalized",
        "n_clusters": n_clusters,
        "n_init": 10,
        "seed": SEED,
    }
    if graph == "knn":
        params["graph_rule"] = "symmetric OR"
        params["n_neighbors"] = N_NEIGHBORS
    return _json_params(**params)


def _cross_class_weight_ratio(W: NDArray[np.float64], y: NDArray[np.int64]) -> float:
    """Share of the total weight of W lying on edges between different classes."""
    different = y[:, None] != y[None, :]
    return float(W[different].sum() / W.sum())


def main() -> None:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, NDArray[Any]] = {}

    with np.load(MAIN_ARRAY_PATH) as main_arrays:
        for dataset, config in SYNTHETIC_CONFIGS.items():
            n_clusters = int(config["n_clusters"])
            X, y = make_synthetic(dataset, n_samples=SYNTHETIC_SAMPLES, seed=SEED)
            X_scaled = standardize_features(X)
            if not np.array_equal(X_scaled, main_arrays[f"{dataset}_X_scaled"]):
                raise RuntimeError(f"{dataset}: X_scaled differs from the main run")
            if not np.array_equal(y, main_arrays[f"{dataset}_y"]):
                raise RuntimeError(f"{dataset}: y differs from the main run")

            knn_labels = spectral_clustering(
                X_scaled,
                n_clusters=n_clusters,
                gamma=SPECTRAL_GAMMA,
                seed=SEED,
                graph="knn",
                n_neighbors=N_NEIGHBORS,
            )
            rows.append(
                _result_row(
                    dataset=dataset,
                    model="Spectral-RBF-10NN",
                    params=_spectral_params(
                        graph="knn",
                        gamma=SPECTRAL_GAMMA,
                        gamma_method="fixed common synthetic value",
                        n_clusters=n_clusters,
                    ),
                    y=y,
                    labels=knn_labels,
                )
            )
            arrays[f"{dataset}_X_scaled"] = X_scaled
            arrays[f"{dataset}_y"] = y
            arrays[f"{dataset}_spectral_knn_labels"] = knn_labels
            arrays[f"{dataset}_gamma"] = np.float64(SPECTRAL_GAMMA)

    X_digits, y_digits = load_digits(return_X_y=True)
    X_digits = np.asarray(X_digits, dtype=np.float64)
    y_digits = np.asarray(y_digits, dtype=np.int64)
    X_scaled = standardize_features(X_digits)
    gamma = _median_gamma(X_scaled)
    eps = _k_distance_eps(X_scaled, min_samples=DBSCAN_MIN_SAMPLES, quantile=0.90)
    gamma_method = "1 / median non-diagonal squared distance"

    kmeans_labels = run_kmeans(X_scaled, n_clusters=10, random_state=SEED)
    dbscan_labels = run_dbscan(X_scaled, eps=eps, min_samples=DBSCAN_MIN_SAMPLES)
    full_labels = spectral_clustering(
        X_scaled, n_clusters=10, gamma=gamma, seed=SEED, graph="full"
    )
    knn_labels = spectral_clustering(
        X_scaled,
        n_clusters=10,
        gamma=gamma,
        seed=SEED,
        graph="knn",
        n_neighbors=N_NEIGHBORS,
    )

    dataset = "digits_full"
    rows.extend(
        [
            _result_row(
                dataset=dataset,
                model="K-Means",
                params=_json_params(n_clusters=10, n_init=10, random_state=SEED),
                y=y_digits,
                labels=kmeans_labels,
            ),
            _result_row(
                dataset=dataset,
                model="DBSCAN",
                params=_json_params(
                    eps=eps,
                    eps_method="90th percentile of 5-neighbor distance",
                    metric="euclidean",
                    min_samples=DBSCAN_MIN_SAMPLES,
                ),
                y=y_digits,
                labels=dbscan_labels,
            ),
            _result_row(
                dataset=dataset,
                model="Spectral-RBF",
                params=_spectral_params(
                    graph="full", gamma=gamma, gamma_method=gamma_method, n_clusters=10
                ),
                y=y_digits,
                labels=full_labels,
            ),
            _result_row(
                dataset=dataset,
                model="Spectral-RBF-10NN",
                params=_spectral_params(
                    graph="knn", gamma=gamma, gamma_method=gamma_method, n_clusters=10
                ),
                y=y_digits,
                labels=knn_labels,
            ),
        ]
    )
    arrays[f"{dataset}_X_scaled"] = X_scaled
    arrays[f"{dataset}_y"] = y_digits
    arrays[f"{dataset}_kmeans_labels"] = kmeans_labels
    arrays[f"{dataset}_dbscan_labels"] = dbscan_labels
    arrays[f"{dataset}_spectral_rbf_labels"] = full_labels
    arrays[f"{dataset}_spectral_knn_labels"] = knn_labels
    arrays[f"{dataset}_gamma"] = np.float64(gamma)
    arrays[f"{dataset}_eps"] = np.float64(eps)

    # Chẩn đoán đồ thị: nhãn thật chỉ dùng sau khi phân cụm để phân tích W.
    W_full = rbf_affinity(X_scaled, gamma=gamma)
    W_knn = knn_rbf_affinity(X_scaled, gamma=gamma, n_neighbors=N_NEIGHBORS)
    off_diagonal = ~np.eye(len(y_digits), dtype=bool)
    diagnostics = pd.DataFrame(
        [
            {
                "dataset": dataset,
                "n_samples": len(y_digits),
                "gamma": gamma,
                "n_neighbors": N_NEIGHBORS,
                "full_cross_class_weight_ratio": _cross_class_weight_ratio(
                    W_full, y_digits
                ),
                "knn_cross_class_weight_ratio": _cross_class_weight_ratio(
                    W_knn, y_digits
                ),
                "full_median_offdiag_weight": float(np.median(W_full[off_diagonal])),
                "knn_n_edges": int(np.count_nonzero(np.triu(W_knn, k=1))),
            }
        ]
    )

    results = pd.DataFrame(rows)
    if len(results) != 8:
        raise RuntimeError(f"Expected 8 m-NN result rows, got {len(results)}")
    if results[["ARI", "NMI"]].isna().any().any():
        raise RuntimeError("ARI/NMI results must not contain missing values")

    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARRAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLE_PATH, index=False, float_format="%.10f")
    diagnostics.to_csv(DIAGNOSTICS_PATH, index=False, float_format="%.10f")
    np.savez_compressed(ARRAY_PATH, **arrays)

    print(results.drop(columns="params").to_string(index=False))
    print()
    print(diagnostics.T.to_string(header=False))
    print(f"\nSaved table: {TABLE_PATH.relative_to(REPO_ROOT)}")
    print(f"Saved diagnostics: {DIAGNOSTICS_PATH.relative_to(REPO_ROOT)}")
    print(f"Saved arrays: {ARRAY_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
