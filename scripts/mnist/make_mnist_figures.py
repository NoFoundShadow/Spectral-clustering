"""Vẽ hình kết quả MNIST từ CSV/NPZ của run_mnist_experiments.py (không fit lại).

Hình: metrics.png, contingency.png (K-means vs NJW-10NN, 70 000 ảnh),
eigenvalues.png, embedding.png (PCA 2D của T cho tập con, nhãn thật chỉ để
minh họa).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
MODEL_NAMES = {
    "kmeans": "K-means",
    "njw_knn_sparse": "NJW-10NN thưa",
    "njw_full_rbf_dense": "NJW-RBF đầy đủ",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"đã ghi {(out / name).relative_to(REPO_ROOT)}")


def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def row_label(row: dict) -> str:
    rep = row["representation"]
    if "[" in rep:
        rep = "Z_pca, tập con"
    return f"{MODEL_NAMES[row['model']]} · {rep} (n = {fmt_int(int(row['n']))})"


def plot_metrics(results: list[dict], out: Path) -> None:
    labels = [row_label(r) for r in results][::-1]
    ari = np.array([float(r["ARI"]) for r in results])[::-1]
    nmi = np.array([float(r["NMI"]) for r in results])[::-1]
    y = np.arange(len(results))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 0.62 * len(results) + 1.2))
    for offset, values, color, name in ((h / 2, ari, BLUE, "ARI"), (-h / 2, nmi, ORANGE, "NMI")):
        ax.barh(y + offset, values, height=h - 0.04, color=color, label=name)
        for yi, v in zip(y + offset, values):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color="#0b0b0b")
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Giá trị chỉ số (cao hơn là tốt hơn)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("MNIST, k = 10: ARI và NMI so với nhãn thật")
    fig.tight_layout()
    save(fig, out, "metrics.png")


def plot_contingency(outputs, out: Path) -> None:
    a, b = outputs["labels_kmeans_pca"], outputs["labels_njw_knn"]
    table = np.zeros((10, 10), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    _, cols = linear_sum_assignment(-table)
    table = table[:, cols]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(table, cmap="Blues")
    vmax = table.max()
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{table[i, j]}", ha="center", va="center", fontsize=6.5,
                    color="white" if table[i, j] > 0.55 * vmax else "#0b0b0b")
    ax.set_xticks(range(10), [str(c) for c in cols])
    ax.set_yticks(range(10))
    ax.set_xlabel("Cụm NJW-10NN thưa (cột sắp để khớp đường chéo)")
    ax.set_ylabel("Cụm K-means")
    agree = np.trace(table) / table.sum()
    ax.set_title(f"Bảng chéo K-means và NJW-10NN trên Z_pca (70 000 ảnh)\n"
                 f"tỉ lệ nằm trên đường chéo sau ghép cặp: {agree:.1%}", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Số ảnh")
    fig.tight_layout()
    save(fig, out, "contingency.png")


def plot_eigenvalues(diagnostics: list[dict], out: Path) -> None:
    names = {
        "knn10_full_70000": "Đồ thị 10-NN, 70 000 ảnh",
        "full_rbf_subset_5000": "RBF đầy đủ, tập con 5 000",
        "knn10_subset_5000": "Đồ thị 10-NN, tập con 5 000",
    }
    colors = [BLUE, ORANGE, AQUA]
    fig, axes = plt.subplots(1, len(diagnostics), figsize=(4.2 * len(diagnostics), 3.6))
    for ax, row, color in zip(np.atleast_1d(axes), diagnostics, colors):
        values = np.array([float(v) for v in row["eigenvalues_12"].split()])
        idx = np.arange(1, len(values) + 1)
        gap = int(row["largest_eigengap_after"])
        ax.plot(idx, values, "-o", color=color, lw=2, ms=6)
        ax.axvspan(gap + 0.1, gap + 0.9, color=GRID, zorder=0)
        ax.annotate(f"khe lớn nhất\nsau λ{gap}", (gap + 0.5, values[gap - 1]),
                    xytext=(0.55, 0.08), textcoords="axes fraction", fontsize=8,
                    color=TEXT_SECONDARY)
        ax.set_xticks(idx)
        ax.set_xlabel("Chỉ số i")
        ax.set_title(names.get(row["graph"], row["graph"]), fontsize=10)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("λ_i của L_sym (tăng dần)")
    fig.suptitle("12 trị riêng nhỏ nhất của L_sym (mỗi ô một thang riêng)", fontsize=12)
    fig.tight_layout()
    save(fig, out, "eigenvalues.png")


def plot_embedding(outputs, out: Path) -> None:
    E = outputs["embedding_2d_subset"]
    y = outputs["y"][outputs["subset_idx"]]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4), sharex=True, sharey=True)
    for d, ax in enumerate(axes.ravel()):
        other = y != d
        ax.scatter(E[other, 0], E[other, 1], s=2, color="#cfcdc6", linewidths=0)
        ax.scatter(E[~other, 0], E[~other, 1], s=3, color=BLUE, linewidths=0)
        ax.set_title(f"Chữ số {d} (n = {int((~other).sum())})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        style(ax)
    fig.suptitle(
        f"Nhúng phổ T (NJW-10NN, 70 000 ảnh) chiếu PCA 2D, {fmt_int(len(y))} ảnh của tập con"
        + "\nnhãn thật chỉ dùng để tô màu minh họa", fontsize=11,
    )
    fig.tight_layout()
    save(fig, out, "embedding.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    base = REPO_ROOT / "results" / "mnist" / ("logs/dev" if args.dev else "")
    results = read_csv(base / "tables" / "results.csv")
    diagnostics = read_csv(base / "tables" / "diagnostics.csv")
    with np.load(base / "data" / "outputs.npz") as npz:
        outputs = {key: npz[key] for key in npz.files}
    out = base / "figures"
    plot_metrics(results, out)
    plot_contingency(outputs, out)
    plot_eigenvalues(diagnostics, out)
    plot_embedding(outputs, out)


if __name__ == "__main__":
    main()
