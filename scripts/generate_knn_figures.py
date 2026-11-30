"""Generate the m-NN experiment figures from saved outputs, without refitting."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from spectral_clustering.visualization import plot_clusters

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_ARRAY_PATH = REPO_ROOT / "results" / "data" / "experiment_outputs.npz"
KNN_ARRAY_PATH = REPO_ROOT / "results" / "data" / "knn_outputs.npz"
KNN_TABLE_PATH = REPO_ROOT / "results" / "tables" / "results_knn.csv"
OUTPUT_DIR = REPO_ROOT / "results" / "figures" / "experiments"

DATASETS = ["blobs", "moons", "circles", "anisotropic"]
DIGITS_MODELS = ["K-Means", "DBSCAN", "Spectral-RBF", "Spectral-RBF-10NN"]


def _synthetic_knn_comparison(
    main_arrays: np.lib.npyio.NpzFile,
    knn_arrays: np.lib.npyio.NpzFile,
) -> Path:
    figure, axes = plt.subplots(
        len(DATASETS),
        3,
        figsize=(11, 13),
        sharex="row",
        sharey="row",
        layout="constrained",
    )
    has_noise = False
    for row, dataset in enumerate(DATASETS):
        X_scaled = knn_arrays[f"{dataset}_X_scaled"]
        if not np.array_equal(X_scaled, main_arrays[f"{dataset}_X_scaled"]):
            raise ValueError(f"{dataset}: X_scaled differs between NPZ files")
        panels = [
            (main_arrays[f"{dataset}_y"], "Ground Truth"),
            (main_arrays[f"{dataset}_spectral_rbf_labels"], "Spectral-RBF (đầy đủ)"),
            (knn_arrays[f"{dataset}_spectral_knn_labels"], "Spectral-RBF-10NN"),
        ]
        for column, (labels, panel_name) in enumerate(panels):
            axis = axes[row, column]
            plot_clusters(
                X_scaled,
                labels,
                ax=axis,
                title=panel_name if row == 0 else None,
            )
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()
            if column == 0:
                axis.set_ylabel(dataset.capitalize())
            if row == len(DATASETS) - 1:
                axis.set_xlabel("Đặc trưng 1 đã chuẩn hóa")
            else:
                axis.set_xlabel("")
            if np.any(labels == -1):
                has_noise = True

    figure.suptitle(
        "NJW: đồ thị RBF đầy đủ và đồ thị 10-NN (n=300, seed=42, gamma=5.0)\n"
        "Màu và ID cụm chỉ có ý nghĩa trong từng ô, không đối chiếu trực tiếp giữa các mô hình",
        fontsize=14,
    )
    if has_noise:
        noise_handle = Line2D(
            [],
            [],
            color="#777777",
            marker="x",
            linestyle="None",
            markersize=8,
            label="Noise (-1)",
        )
        figure.legend(
            handles=[noise_handle],
            loc="outside lower center",
            frameon=False,
        )

    output_path = OUTPUT_DIR / "synthetic_knn_comparison.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _digits_full_metrics(results: pd.DataFrame) -> Path:
    digits = results[results["dataset"] == "digits_full"].set_index("model")
    if sorted(digits.index) != sorted(DIGITS_MODELS):
        raise ValueError("Expected exactly four Digits 1797 result rows")
    digits = digits.loc[DIGITS_MODELS]

    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    positions = np.arange(len(digits))
    width = 0.34
    ari_bars = axis.bar(positions - width / 2, digits["ARI"], width, label="ARI")
    nmi_bars = axis.bar(positions + width / 2, digits["NMI"], width, label="NMI")
    axis.bar_label(ari_bars, fmt="%.3f", padding=3)
    axis.bar_label(nmi_bars, fmt="%.3f", padding=3)
    axis.set_xticks(positions, digits.index)
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("Điểm so với nhãn thật")
    axis.set_title(
        "Digits: ARI/NMI trên đủ 1797 mẫu\n"
        "k=10 cho K-Means và Spectral; Spectral-RBF-10NN dùng m=10; "
        "DBSCAN dùng k-distance"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()

    output_path = OUTPUT_DIR / "digits_full_metrics.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    for path in (MAIN_ARRAY_PATH, KNN_ARRAY_PATH, KNN_TABLE_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                "Run scripts/run_experiments.py and scripts/run_knn_experiments.py "
                "before generating figures"
            )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(MAIN_ARRAY_PATH) as main_arrays, np.load(KNN_ARRAY_PATH) as knn_arrays:
        synthetic_path = _synthetic_knn_comparison(main_arrays, knn_arrays)
    digits_path = _digits_full_metrics(pd.read_csv(KNN_TABLE_PATH))
    print(f"Saved: {synthetic_path.relative_to(REPO_ROOT)}")
    print(f"Saved: {digits_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
