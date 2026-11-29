"""Run the final synthetic and Digits clustering experiments.

Run this file from the repository root. It writes the main 15-row table and
the arrays needed to reproduce figures without fitting the models again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors

from spectral_clustering.baselines import run_dbscan, run_kmeans
from spectral_clustering.datasets import make_synthetic
from spectral_clustering.evaluation import calculate_ari, calculate_nmi
from spectral_clustering.graphs import pairwise_distance
from spectral_clustering.preprocessing import standardize_features
from spectral_clustering.spectral import spectral_clustering

SEED = 42
SYNTHETIC_SAMPLES = 300
DIGITS_SAMPLES = 500
SPECTRAL_GAMMA = 5.0

SYNTHETIC_CONFIGS = {
    "blobs": {"n_clusters": 3, "dbscan_eps": 0.25},
    "moons": {"n_clusters": 2, "dbscan_eps": 0.25},
    "circles": {"n_clusters": 2, "dbscan_eps": 0.40},
    "anisotropic": {"n_clusters": 3, "dbscan_eps": 0.25},
}

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = REPO_ROOT / "results" / "tables" / "results_final.csv"
ARRAY_PATH = REPO_ROOT / "results" / "data" / "experiment_outputs.npz"


def _json_params(**params: Any) -> str:
    """Serialize model settings in a stable, human-readable form."""
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def _cluster_count(labels: NDArray[np.int64]) -> int:
    """Count discovered clusters while excluding DBSCAN noise label -1."""
    return len(set(labels.tolist()) - {-1})


def _result_row(
    *,
    dataset: str,
    model: str,
    params: str,
    y: NDArray[np.int64],
    labels: NDArray[np.int64],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "model": model,
        "params": params,
        "seed": SEED,
        "n_samples": len(y),
        "n_clusters_found": _cluster_count(labels),
        "noise_ratio": float(np.mean(labels == -1)),
        "ARI": calculate_ari(y, labels),
        "NMI": calculate_nmi(y, labels),
    }


def _fit_three_models(
    X_scaled: NDArray[np.float64],
    y: NDArray[np.int64],
    *,
    dataset: str,
    n_clusters: int,
    dbscan_eps: float,
    dbscan_min_samples: int,
    spectral_gamma: float,
    dbscan_eps_method: str | None = None,
    spectral_gamma_method: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, NDArray[np.int64]]]:
    """Fit the three compared methods once on the same ordered samples."""
    kmeans_labels = run_kmeans(X_scaled, n_clusters=n_clusters, random_state=SEED)
    dbscan_labels = run_dbscan(
        X_scaled,
        eps=dbscan_eps,
        min_samples=dbscan_min_samples,
    )
    spectral_labels = spectral_clustering(
        X_scaled,
        n_clusters=n_clusters,
        gamma=spectral_gamma,
        seed=SEED,
    )

    label_sets = {
        "kmeans": kmeans_labels,
        "dbscan": dbscan_labels,
        "spectral_rbf": spectral_labels,
    }
    rows = [
        _result_row(
            dataset=dataset,
            model="K-Means",
            params=_json_params(
                n_clusters=n_clusters,
                n_init=10,
                random_state=SEED,
            ),
            y=y,
            labels=kmeans_labels,
        ),
        _result_row(
            dataset=dataset,
            model="DBSCAN",
            params=_json_params(
                eps=dbscan_eps,
                eps_method=dbscan_eps_method or "fixed illustrative configuration",
                metric="euclidean",
                min_samples=dbscan_min_samples,
            ),
            y=y,
            labels=dbscan_labels,
        ),
        _result_row(
            dataset=dataset,
            model="Spectral-RBF",
            params=_json_params(
                affinity="rbf",
                gamma=spectral_gamma,
                gamma_method=spectral_gamma_method or "fixed common synthetic value",
                laplacian="symmetric_normalized",
                n_clusters=n_clusters,
                n_init=10,
                seed=SEED,
            ),
            y=y,
            labels=spectral_labels,
        ),
    ]
    return rows, label_sets


def _digits_data() -> tuple[
    NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]
]:
    """Select a fixed, label-independent 500-sample subset of Digits."""
    X_all, y_all = load_digits(return_X_y=True)
    rng = np.random.default_rng(SEED)
    indices = np.sort(rng.choice(len(X_all), size=DIGITS_SAMPLES, replace=False))
    X = np.asarray(X_all[indices], dtype=np.float64)
    y = np.asarray(y_all[indices], dtype=np.int64)
    return X, y, np.asarray(indices, dtype=np.int64)


def _median_gamma(X_scaled: NDArray[np.float64]) -> float:
    """Estimate RBF gamma as 1 / median non-diagonal squared distance."""
    distances = pairwise_distance(X_scaled)
    upper = distances[np.triu_indices_from(distances, k=1)]
    median_squared_distance = float(np.median(upper**2))
    if median_squared_distance <= 0:
        raise ValueError("Median non-diagonal squared distance must be positive")
    return 1.0 / median_squared_distance


def _k_distance_eps(
    X_scaled: NDArray[np.float64],
    *,
    min_samples: int,
    quantile: float = 0.90,
) -> float:
    """Estimate DBSCAN eps from a fixed quantile of k-neighbor distances."""
    distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled).kneighbors()
    return float(np.quantile(distances[:, -1], quantile))


def main() -> None:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, NDArray[Any]] = {}

    for dataset, config in SYNTHETIC_CONFIGS.items():
        X, y = make_synthetic(dataset, n_samples=SYNTHETIC_SAMPLES, seed=SEED)
        X_scaled = standardize_features(X)
        dataset_rows, labels = _fit_three_models(
            X_scaled,
            y,
            dataset=dataset,
            n_clusters=int(config["n_clusters"]),
            dbscan_eps=float(config["dbscan_eps"]),
            dbscan_min_samples=5,
            spectral_gamma=SPECTRAL_GAMMA,
        )
        rows.extend(dataset_rows)
        arrays[f"{dataset}_X_scaled"] = X_scaled
        arrays[f"{dataset}_y"] = y
        for model, model_labels in labels.items():
            arrays[f"{dataset}_{model}_labels"] = model_labels

    digits_X, digits_y, digits_indices = _digits_data()
    digits_X_scaled = standardize_features(digits_X)
    digits_gamma = _median_gamma(digits_X_scaled)
    digits_eps = _k_distance_eps(digits_X_scaled, min_samples=5, quantile=0.90)
    digits_rows, digits_labels = _fit_three_models(
        digits_X_scaled,
        digits_y,
        dataset="digits",
        n_clusters=10,
        dbscan_eps=digits_eps,
        dbscan_min_samples=5,
        spectral_gamma=digits_gamma,
        dbscan_eps_method="90th percentile of 5-neighbor distance",
        spectral_gamma_method="1 / median non-diagonal squared distance",
    )
    rows.extend(digits_rows)
    arrays["digits_X_scaled"] = digits_X_scaled
    arrays["digits_y"] = digits_y
    arrays["digits_indices"] = digits_indices
    for model, model_labels in digits_labels.items():
        arrays[f"digits_{model}_labels"] = model_labels

    results = pd.DataFrame(rows)
    if len(results) != 15:
        raise RuntimeError(f"Expected 15 main result rows, got {len(results)}")
    if results[["ARI", "NMI"]].isna().any().any():
        raise RuntimeError("ARI/NMI results must not contain missing values")

    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARRAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(TABLE_PATH, index=False, float_format="%.10f")
    np.savez_compressed(ARRAY_PATH, **arrays)

    print(results.to_string(index=False))
    print(f"\nSaved table: {TABLE_PATH.relative_to(REPO_ROOT)}")
    print(f"Saved arrays: {ARRAY_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
