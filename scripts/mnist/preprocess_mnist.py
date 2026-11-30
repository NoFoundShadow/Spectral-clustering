"""Tiền xử lý MNIST (70 000 ảnh) và ghi cache, bảng tóm tắt, hình minh họa.

Cấu hình chốt trước: uint8 -> /255 (float32) -> gộp khối 2x2 lấy trung bình
(196 chiều) -> PCA 50 chiều (svd_solver="full", fit trên cả 70 000 ảnh, không
dùng nhãn). Cache chỉ được tính lại khi SHA256 của file nguồn thay đổi
(hoặc khi có ``--force``).
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spectral_clustering.mnist import FILES, PCA_COMPONENTS, load_mnist, preprocess  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw" / "mnist"
CACHE = REPO_ROOT / "data" / "processed" / "mnist" / "mnist_pre.npz"
TABLES = REPO_ROOT / "results" / "mnist" / "tables"
FIGURES = REPO_ROOT / "results" / "mnist" / "figures"


def source_hashes() -> dict[str, str]:
    return {
        name: hashlib.sha256((RAW_DIR / fname).read_bytes()).hexdigest()
        for name, fname in FILES.items()
    }


def cache_is_valid(hashes: dict[str, str]) -> bool:
    if not CACHE.exists():
        return False
    with np.load(CACHE) as cache:
        return all(
            f"sha256_{name}" in cache.files and str(cache[f"sha256_{name}"]) == value
            for name, value in hashes.items()
        )


def build_cache(hashes: dict[str, str]) -> None:
    images, y = load_mnist(RAW_DIR)
    Z_pool, Z_pca, pca = preprocess(images)
    # Phổ đầy đủ 196 thành phần, chỉ để vẽ đường phương sai tích lũy
    centered = Z_pool.astype(np.float64) - Z_pool.mean(axis=0, dtype=np.float64)
    eigvals = np.linalg.eigvalsh(centered.T @ centered)[::-1]
    full_ratio = np.clip(eigvals, 0, None) / np.clip(eigvals, 0, None).sum()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE,
        y=y,
        images=images,
        Z_pool=Z_pool,
        Z_pca=Z_pca,
        explained_variance_ratio=pca.explained_variance_ratio_,
        pool_variance_ratio_all=full_ratio,
        **{f"sha256_{name}": np.array(value) for name, value in hashes.items()},
    )
    print(f"đã ghi cache {CACHE.relative_to(REPO_ROOT)}")


def stage_row(stage: str, X: np.ndarray, y: np.ndarray, cumvar: float | None) -> dict:
    flat = X.reshape(len(X), -1)
    counts = np.bincount(y, minlength=10)
    return {
        "stage": stage,
        "n": flat.shape[0],
        "p": flat.shape[1],
        "dtype": str(flat.dtype),
        "min": f"{float(flat.min()):.6g}",
        "max": f"{float(flat.max()):.6g}",
        "n_constant_zero_features": int(np.sum(~flat.any(axis=0))),
        "zero_fraction": f"{float(np.mean(flat == 0)):.6f}",
        "n_duplicate_rows": int(flat.shape[0] - np.unique(flat, axis=0).shape[0]),
        "n_missing": int(np.isnan(flat).sum()) if flat.dtype.kind == "f" else 0,
        "class_counts": " ".join(f"{d}:{c}" for d, c in enumerate(counts)),
        "memory_MiB": f"{flat.nbytes / 2**20:.2f}",
        "cumulative_explained_variance": "" if cumvar is None else f"{cumvar:.6f}",
    }


def write_summary(cache) -> None:
    images, y = cache["images"], cache["y"]
    X = images.astype(np.float32) / np.float32(255.0)
    rows = [
        stage_row("1_raw_uint8_784", images, y, None),
        stage_row("2_div255_float32_784", X, y, None),
        stage_row("3_pool2x2_float32_196", cache["Z_pool"], y, None),
        stage_row(
            f"4_pca{PCA_COMPONENTS}_float32",
            cache["Z_pca"],
            y,
            float(cache["explained_variance_ratio"].sum()),
        ),
    ]
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / "preprocessing_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"đã ghi {path.relative_to(REPO_ROOT)}")


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"đã ghi results/mnist/figures/{name}")


def plot_samples(images, y, per_class: int = 10) -> None:
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 0.9, 10 * 0.95))
    for d in range(10):
        idx = np.flatnonzero(y == d)[:per_class]
        for j, i in enumerate(idx):
            ax = axes[d, j]
            ax.imshow(images[i], cmap="gray_r", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[d, 0].set_ylabel(str(d), rotation=0, fontsize=12, labelpad=12, va="center")
    fig.suptitle(
        f"Ảnh MNIST thô 28×28 (mỗi hàng một chữ số, {per_class} ảnh đầu tiên của lớp)",
        fontsize=12,
    )
    fig.tight_layout()
    save(fig, "samples.png")


def plot_pooling(images, Z_pool, y) -> None:
    picks = [int(np.flatnonzero(y == d)[0]) for d in (1, 4, 8)]
    fig, axes = plt.subplots(len(picks), 2, figsize=(5.4, 2.7 * len(picks)))
    for r, i in enumerate(picks):
        axes[r, 0].imshow(images[i] / 255.0, cmap="gray_r", vmin=0, vmax=1)
        axes[r, 0].set_title(f"Ảnh #{i} (nhãn {y[i]}): 28×28, giá trị /255", fontsize=9)
        axes[r, 1].imshow(Z_pool[i].reshape(14, 14), cmap="gray_r", vmin=0, vmax=1)
        axes[r, 1].set_title("Sau gộp khối 2×2 (trung bình): 14×14", fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Gộp khối 2×2: 784 → 196 chiều", fontsize=12)
    fig.tight_layout()
    save(fig, "pooling_example.png")


def plot_pca_variance(full_ratio, ratio50) -> None:
    cum = np.cumsum(full_ratio)
    k = np.arange(1, len(cum) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(k, cum, color="#1f5fa8", lw=1.8)
    at50 = float(np.sum(ratio50))
    ax.axvline(PCA_COMPONENTS, color="#c0392b", ls="--", lw=1)
    ax.plot([PCA_COMPONENTS], [at50], "o", color="#c0392b")
    ax.annotate(
        f"{PCA_COMPONENTS} thành phần: {at50:.1%}",
        (PCA_COMPONENTS, at50),
        xytext=(PCA_COMPONENTS + 12, at50 - 0.12),
        arrowprops={"arrowstyle": "->", "color": "#c0392b"},
        fontsize=10,
    )
    ax.set_xlabel("Số thành phần chính")
    ax.set_ylabel("Tỉ lệ phương sai giải thích tích lũy")
    ax.set_title("PCA trên dữ liệu đã gộp 2×2 (196 chiều, 70 000 ảnh)")
    ax.set_xlim(0, len(cum))
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "pca_variance.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="tính lại cache")
    args = parser.parse_args()

    hashes = source_hashes()
    if args.force or not cache_is_valid(hashes):
        build_cache(hashes)
    else:
        print("cache hợp lệ, bỏ qua tính lại")

    with np.load(CACHE) as npz:
        cache = {key: npz[key] for key in npz.files}
    if not np.allclose(
        cache["pool_variance_ratio_all"][:PCA_COMPONENTS],
        cache["explained_variance_ratio"],
        atol=1e-6,
    ):
        raise SystemExit("phổ eigvalsh không khớp explained_variance_ratio của PCA")
    write_summary(cache)
    plot_samples(cache["images"], cache["y"])
    plot_pooling(cache["images"], cache["Z_pool"], cache["y"])
    plot_pca_variance(cache["pool_variance_ratio_all"], cache["explained_variance_ratio"])


if __name__ == "__main__":
    main()
