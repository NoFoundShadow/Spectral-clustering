"""Kiểm chứng sparse_njw trên Digits và đo thời gian/RAM trên tập dev MNIST.

1. Digits 1 797 (X đã StandardScaler lưu trong results/data/knn_outputs.npz,
   gamma = 0.010333793853706821, m = 10): so nhãn với NJW dense graph="knn".
2. MNIST: ước lượng gamma trên toàn bộ Z_pca (70 000 x 50), rồi chạy
   sparse_njw trên tập dev 2 000 ảnh (chọn ngẫu nhiên, seed 42). Không ghi
   kết quả phân cụm.
"""

import sys
import time
from pathlib import Path

import numpy as np
import psutil
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spectral_clustering.sparse_spectral import estimate_gamma, sparse_njw  # noqa: E402

DIGITS_GAMMA = 0.010333793853706821
KNN_OUTPUTS = REPO_ROOT / "results" / "data" / "knn_outputs.npz"
CACHE = REPO_ROOT / "data" / "processed" / "mnist" / "mnist_pre.npz"
N_DEV = 2000


def rss_mib() -> float:
    return psutil.Process().memory_info().rss / 2**20


def peak_mib() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


def check_digits() -> None:
    with np.load(KNN_OUTPUTS) as data:
        X = data["digits_full_X_scaled"]
        y = data["digits_full_y"]
        reference = data["digits_full_spectral_knn_labels"]
    labels, diag = sparse_njw(X, k=10, gamma=DIGITS_GAMMA, n_neighbors=10, seed=42)
    print("== Digits ==")
    print(f"ARI(sparse, dense knn) = {adjusted_rand_score(reference, labels):.6f}")
    print(f"ARI(sparse, y) = {adjusted_rand_score(y, labels):.6f}")
    print(f"NMI(sparse, y) = {normalized_mutual_info_score(y, labels):.6f}")
    print(f"ARI(dense, y)  = {adjusted_rand_score(y, reference):.6f}")
    print(f"NMI(dense, y)  = {normalized_mutual_info_score(y, reference):.6f}")
    print(f"components = {diag['n_components']}, nnz = {diag['nnz']}")
    print(f"eigenvalues = {np.array2string(diag['eigenvalues'], precision=6)}")


def check_mnist_dev() -> None:
    with np.load(CACHE) as data:
        Z = data["Z_pca"]
        y = data["y"]
    print("== MNIST ==")
    start = time.perf_counter()
    gamma = estimate_gamma(Z, n_pairs=1_000_000, seed=42)
    print(f"gamma(Z_pca, 70000) = {gamma!r}  ({time.perf_counter() - start:.1f}s)")

    idx = np.sort(np.random.default_rng(42).choice(len(Z), size=N_DEV, replace=False))
    before = rss_mib()
    start = time.perf_counter()
    labels, diag = sparse_njw(Z[idx], k=10, gamma=gamma, n_neighbors=10, seed=42)
    elapsed = time.perf_counter() - start
    print(f"dev n = {N_DEV}: {elapsed:.2f}s, RSS {before:.0f} -> {rss_mib():.0f} MiB, "
          f"peak {peak_mib():.0f} MiB")
    print(f"dev components = {diag['n_components']}, nnz = {diag['nnz']}, "
          f"degree min/mean/max = {diag['degree_min']:.4g}/{diag['degree_mean']:.4g}/"
          f"{diag['degree_max']:.4g}")
    print(f"dev eigenvalues = {np.array2string(diag['eigenvalues'], precision=6)}")
    print(f"dev class counts = {np.bincount(y[idx], minlength=10).tolist()}")


if __name__ == "__main__":
    check_digits()
    check_mnist_dev()
