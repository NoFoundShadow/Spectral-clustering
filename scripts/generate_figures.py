"""Generate final comparison figures from saved experiment outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from spectral_clustering.visualization import plot_clusters

REPO_ROOT = Path(__file__).resolve().parents[1]
ARRAY_PATH = REPO_ROOT / "results" / "data" / "experiment_outputs.npz"
TABLE_PATH = REPO_ROOT / "results" / "tables" / "results_final.csv"
OUTPUT_DIR = REPO_ROOT / "results" / "figures" / "experiments"

DATASETS = ["blobs", "moons", "circles", "anisotropic"]
PANELS = [
    ("y", "Ground Truth"),
    ("kmeans_labels", "K-Means"),
    ("dbscan_labels", "DBSCAN"),
    ("spectral_rbf_labels", "Spectral-RBF"),
]


def _synthetic_comparison(arrays: np.lib.npyio.NpzFile) -> Path:
    figure, axes = plt.subplots(
        len(DATASETS),
        len(PANELS),
        figsize=(14, 13),
        sharex="row",
        sharey="row",
        layout="constrained",
    )
    has_noise = False
    for row, dataset in enumerate(DATASETS):
        X_scaled = arrays[f"{dataset}_X_scaled"]
        for column, (label_suffix, panel_name) in enumerate(PANELS):
            labels = arrays[f"{dataset}_{label_suffix}"]
            plot_clusters(
                X_scaled,
                labels,
                ax=axes[row, column],
                title=panel_name if row == 0 else None,
            )
            legend = axes[row, column].get_legend()
            if legend is not None:
                legend.remove()
            if column == 0:
                axes[row, column].set_ylabel(dataset.capitalize())
            if row == len(DATASETS) - 1:
                axes[row, column].set_xlabel("Đặc trưng 1 đã chuẩn hóa")
            else:
                axes[row, column].set_xlabel("")
            if panel_name == "DBSCAN" and np.any(labels == -1):
                has_noise = True

    figure.suptitle(
        "So sánh phân cụm synthetic (n=300, seed=42)\n"
        "Màu và ID cụm chỉ có ý nghĩa trong từng ô, không đối chiếu trực tiếp giữa các mô hình",
        fontsize=15,
    )
    if has_noise:
        noise_handle = Line2D(
            [],
            [],
            color="#777777",
            marker="x",
            linestyle="None",
            markersize=8,
            label="DBSCAN noise (-1)",
        )
        figure.legend(
            handles=[noise_handle],
            loc="outside lower center",
            frameon=False,
        )

    output_path = OUTPUT_DIR / "synthetic_comparison.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _digits_comparison(results: pd.DataFrame) -> Path:
    digits = results[results["dataset"] == "digits"]
    if len(digits) != 3:
        raise ValueError("Expected exactly three Digits result rows")

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    positions = np.arange(len(digits))
    width = 0.34
    ari_bars = axis.bar(positions - width / 2, digits["ARI"], width, label="ARI")
    nmi_bars = axis.bar(positions + width / 2, digits["NMI"], width, label="NMI")
    axis.bar_label(ari_bars, fmt="%.3f", padding=3)
    axis.bar_label(nmi_bars, fmt="%.3f", padding=3)
    axis.set_xticks(positions, digits["model"])
    axis.set_ylim(0, 0.8)
    axis.set_ylabel("Điểm so với nhãn thật")
    axis.set_title(
        "Digits: ARI/NMI trên 500 mẫu cố định\n"
        "k=10 cho K-Means và Spectral; DBSCAN dùng k-distance"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()

    output_path = OUTPUT_DIR / "digits_metrics.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    if not ARRAY_PATH.is_file() or not TABLE_PATH.is_file():
        raise FileNotFoundError(
            "Run scripts/run_experiments.py before generating figures"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(ARRAY_PATH) as arrays:
        synthetic_path = _synthetic_comparison(arrays)
    digits_path = _digits_comparison(pd.read_csv(TABLE_PATH))
    print(f"Saved: {synthetic_path.relative_to(REPO_ROOT)}")
    print(f"Saved: {digits_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
