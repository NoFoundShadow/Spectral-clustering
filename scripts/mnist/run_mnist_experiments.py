"""So sánh NJW-10NN thưa với K-means trên MNIST (cấu hình chốt trước).

Mô hình chính trên Z_pca (70 000 x 50), k = 10: K-means và NJW-10NN thưa
(gamma ghi trong results/mnist/STATUS.md, m = 10). Phụ: K-means trên Z_pool.
Tập con 5 000 ảnh (default_rng(42), không hoàn lại, sắp chỉ số) trên Z_pca:
K-means, NJW-RBF đầy đủ (code dense, gamma = 1/median mọi cặp của tập con)
và NJW-10NN thưa (cùng gamma của tập con, chỉ khác đồ thị).

``--dev`` chạy cùng quy trình trên 2 000 / 500 ảnh và ghi vào
results/mnist/logs/dev/ để gỡ lỗi.
"""

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import scipy
import scipy.sparse as sp
import sklearn
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spectral_clustering.graphs import normalized_laplacian, rbf_affinity  # noqa: E402
from spectral_clustering.mnist import preprocess  # noqa: E402
from spectral_clustering.sparse_spectral import (  # noqa: E402
    estimate_gamma,
    knn_rbf_affinity_sparse,
    sparse_njw,
)
from spectral_clustering.spectral import spectral_clustering  # noqa: E402

CACHE = REPO_ROOT / "data" / "processed" / "mnist" / "mnist_pre.npz"
GAMMA = 0.054955675233619605  # results/mnist/STATUS.md (phiên 1)
K = 10
M = 10
SEED = 42
N_SUBSET = 5000
REPEATS = 3
N_EIGS = 12
NJW_STEPS = ["neighbors", "build_W", "eigsh", "row_normalize", "kmeans_T"]


def load_cache(dev: bool) -> dict:
    with np.load(CACHE) as npz:
        data = {key: npz[key] for key in ("y", "Z_pca", "Z_pool")}
    if dev:
        idx = np.sort(np.random.default_rng(SEED).choice(len(data["y"]), 2000, replace=False))
        data = {key: value[idx] for key, value in data.items()}
    return data


def peak_mib() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


def measure_peak(dev: bool) -> None:
    """Chạy trong tiến trình con: chỉ nạp Z_pca rồi chạy sparse_njw một lần."""
    with np.load(CACHE) as npz:
        Z = npz["Z_pca"]
    if dev:
        Z = Z[np.sort(np.random.default_rng(SEED).choice(len(Z), 2000, replace=False))]
    before_rss = psutil.Process().memory_info().rss / 2**20
    before_peak = peak_mib()
    sparse_njw(Z, k=K, gamma=GAMMA, n_neighbors=M, seed=SEED)
    print(json.dumps({"rss_before": before_rss, "peak_before": before_peak, "peak_after": peak_mib()}))


def kmeans(X: np.ndarray) -> np.ndarray:
    return KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(X).astype(np.int64)


def timed(fn, repeats: int):
    runs, result = [], None
    for r in range(repeats):
        start = time.perf_counter()
        out = fn()
        runs.append(time.perf_counter() - start)
        if r == 0:
            result = out
    return result, runs


def cross_class_ratio(W, y: np.ndarray) -> float:
    if sp.issparse(W):
        coo = W.tocoo()
        data = coo.data.astype(np.float64)
        return float(data[y[coo.row] != y[coo.col]].sum() / data.sum())
    W = np.asarray(W, dtype=np.float64)
    return float(W[y[:, None] != y[None, :]].sum() / W.sum())


def smallest_lsym_eigenvalues_sparse(W) -> np.ndarray:
    degrees = np.asarray(W.sum(axis=1, dtype=np.float64)).ravel()
    inv_sqrt = sp.diags(1.0 / np.sqrt(degrees))
    S = (inv_sqrt @ W.astype(np.float64) @ inv_sqrt).tocsr()
    v0 = np.random.default_rng(SEED).uniform(-1.0, 1.0, size=W.shape[0])
    nu = eigsh(S, k=N_EIGS, which="LA", v0=v0, return_eigenvectors=False)
    return np.sort(1.0 - nu)


def graph_diagnostics(name: str, W, y: np.ndarray, gamma: float, eigenvalues: np.ndarray) -> dict:
    if sp.issparse(W):
        nnz = int(W.nnz)
        size = W.data.nbytes + W.indices.nbytes + W.indptr.nbytes
        degrees = np.asarray(W.sum(axis=1, dtype=np.float64)).ravel()
        n_comp = connected_components(W, directed=False)[0]
    else:
        nnz = int(np.count_nonzero(W))
        size = W.nbytes
        degrees = W.sum(axis=1)
        n_comp = connected_components(sp.csr_matrix(W > 0), directed=False)[0]
    gaps = np.diff(eigenvalues[:N_EIGS])
    return {
        "graph": name,
        "n": W.shape[0],
        "gamma": repr(float(gamma)),
        "n_edges": nnz // 2,
        "nnz": nnz,
        "W_dtype": str(W.dtype),
        "W_MiB": f"{size / 2**20:.2f}",
        "n_components": int(n_comp),
        "degree_min": f"{degrees.min():.6g}",
        "degree_median": f"{np.median(degrees):.6g}",
        "degree_max": f"{degrees.max():.6g}",
        "cross_class_weight_ratio": f"{cross_class_ratio(W, y):.6f}",
        "eigenvalues_12": " ".join(f"{v:.6e}" for v in eigenvalues[:N_EIGS]),
        "largest_eigengap_after": int(np.argmax(gaps) + 1),
        "largest_eigengap": f"{gaps.max():.6e}",
    }


def result_row(model, representation, labels, y, params) -> dict:
    return {
        "model": model,
        "representation": representation,
        "n": len(labels),
        "params": params,
        "n_clusters_found": int(len(np.unique(labels))),
        "ARI": f"{adjusted_rand_score(y, labels):.6f}",
        "NMI": f"{normalized_mutual_info_score(y, labels):.6f}",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"đã ghi {path.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--measure-peak", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure_peak:
        measure_peak(args.dev)
        return

    out = REPO_ROOT / "results" / "mnist" / ("logs/dev" if args.dev else "")
    n_subset = 500 if args.dev else N_SUBSET
    scope_full = "dev_2000" if args.dev else "full_70000"
    scope_sub = f"subset_{n_subset}"
    runtime = []

    def add_runtime(scope, step, runs, peak=""):
        runtime.append({
            "scope": scope,
            "step": step,
            "repeats": len(runs),
            "median_s": f"{np.median(runs):.4f}",
            "runs_s": " ".join(f"{r:.4f}" for r in runs),
            "peak_RAM_MiB": peak,
        })

    data, runs = timed(lambda: load_cache(args.dev), REPEATS)
    add_runtime(scope_full, "load_cache (y, Z_pca, Z_pool)", runs)
    y, Z_pca, Z_pool = data["y"].astype(np.int64), data["Z_pca"], data["Z_pool"]
    n = len(y)
    if not args.dev:
        with np.load(CACHE) as npz:
            images = npz["images"]
        _, runs = timed(lambda: preprocess(images), REPEATS)
        add_runtime(scope_full, "preprocess (uint8 cache -> Z_pca)", runs)
        del images
        gamma_check = estimate_gamma(Z_pca, n_pairs=1_000_000, seed=SEED)
        if gamma_check != GAMMA:
            raise SystemExit(f"gamma {gamma_check!r} khác STATUS.md {GAMMA!r}")
    print(f"n = {n}, gamma = {GAMMA!r}")

    results = []
    labels_km, runs = timed(lambda: kmeans(Z_pca), REPEATS)
    add_runtime(scope_full, "kmeans Z_pca", runs)
    results.append(result_row("kmeans", "Z_pca", labels_km, y, "n_init=10;random_state=42"))

    step_runs = {step: [] for step in NJW_STEPS}
    total_runs = []
    for r in range(REPEATS):
        start = time.perf_counter()
        labels, diag = sparse_njw(Z_pca, k=K, gamma=GAMMA, n_neighbors=M, seed=SEED)
        total_runs.append(time.perf_counter() - start)
        for step in NJW_STEPS:
            step_runs[step].append(diag["timings"][step])
        if r == 0:
            labels_njw, njw_diag = labels, diag
        elif not np.array_equal(labels, labels_njw):
            raise SystemExit("sparse_njw không tất định giữa các lần chạy")
    for step in NJW_STEPS:
        add_runtime(scope_full, f"njw_knn {step}", step_runs[step])

    child = subprocess.run(
        [sys.executable, __file__, "--measure-peak"] + (["--dev"] if args.dev else []),
        capture_output=True, text=True, check=True,
    )
    peak = json.loads(child.stdout.strip().splitlines()[-1])
    add_runtime(
        scope_full, "njw_knn total", total_runs,
        f"{peak['peak_after']:.0f} (RSS trước khi chạy {peak['rss_before']:.0f}; "
        f"đỉnh trước khi chạy {peak['peak_before']:.0f})",
    )
    results.append(result_row(
        "njw_knn_sparse", "Z_pca", labels_njw, y, f"gamma={GAMMA!r};m={M};seed={SEED}"
    ))
    print(f"NJW-10NN: {np.median(total_runs):.1f}s, peak {peak['peak_after']:.0f} MiB")

    labels_pool, runs = timed(lambda: kmeans(Z_pool), 1)
    add_runtime(scope_full, "kmeans Z_pool", runs)
    results.append(result_row("kmeans", "Z_pool", labels_pool, y, "n_init=10;random_state=42"))

    W_knn = knn_rbf_affinity_sparse(Z_pca, gamma=GAMMA, n_neighbors=M)
    eig_full = smallest_lsym_eigenvalues_sparse(W_knn)
    if not np.allclose(eig_full[:K], njw_diag["eigenvalues"], atol=1e-6):
        raise SystemExit("12 trị riêng không khớp 10 trị riêng của sparse_njw")
    diagnostics = [graph_diagnostics(f"knn10_{scope_full}", W_knn, y, GAMMA, eig_full)]
    del W_knn

    # Tập con
    subset_idx = np.sort(np.random.default_rng(SEED).choice(n, n_subset, replace=False))
    Zs, ys = Z_pca[subset_idx], y[subset_idx]
    gamma_sub = 1.0 / float(np.median(pdist(Zs.astype(np.float64), "sqeuclidean")))
    print(f"subset n = {n_subset}, gamma_sub = {gamma_sub!r}")

    labels_sub_km, runs = timed(lambda: kmeans(Zs), 1)
    add_runtime(scope_sub, "kmeans Z_pca", runs)
    results.append(result_row("kmeans", f"Z_pca[{scope_sub}]", labels_sub_km, ys,
                              "n_init=10;random_state=42"))

    labels_sub_full, runs = timed(
        lambda: spectral_clustering(Zs, K, gamma=gamma_sub, seed=SEED, graph="full"), 1
    )
    add_runtime(scope_sub, "njw_full_rbf dense total", runs)
    results.append(result_row("njw_full_rbf_dense", f"Z_pca[{scope_sub}]", labels_sub_full, ys,
                              f"gamma={gamma_sub!r};seed={SEED}"))

    (labels_sub_knn, sub_diag), runs = timed(
        lambda: sparse_njw(Zs, k=K, gamma=gamma_sub, n_neighbors=M, seed=SEED), 1
    )
    add_runtime(scope_sub, "njw_knn total", runs)
    results.append(result_row("njw_knn_sparse", f"Z_pca[{scope_sub}]", labels_sub_knn, ys,
                              f"gamma={gamma_sub!r};m={M};seed={SEED}"))

    W_full = rbf_affinity(Zs, gamma=gamma_sub)
    eig_sub_full = np.linalg.eigvalsh(normalized_laplacian(W_full))[:N_EIGS]
    diagnostics.append(graph_diagnostics(f"full_rbf_{scope_sub}", W_full, ys, gamma_sub, eig_sub_full))
    del W_full
    W_sub_knn = knn_rbf_affinity_sparse(Zs, gamma=gamma_sub, n_neighbors=M)
    eig_sub_knn = smallest_lsym_eigenvalues_sparse(W_sub_knn)
    diagnostics.append(graph_diagnostics(f"knn10_{scope_sub}", W_sub_knn, ys, gamma_sub, eig_sub_knn))

    env = {
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "RAM_GiB": f"{psutil.virtual_memory().total / 2**30:.1f}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }
    runtime = [{**row, **env} for row in runtime]

    write_csv(out / "tables" / "results.csv", results)
    write_csv(out / "tables" / "diagnostics.csv", diagnostics)
    write_csv(out / "tables" / "runtime.csv", runtime)

    embedding_2d = PCA(n_components=2, random_state=SEED).fit_transform(
        njw_diag["embedding"][subset_idx]
    ).astype(np.float32)
    (out / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "data" / "outputs.npz",
        y=y.astype(np.uint8),
        labels_kmeans_pca=labels_km,
        labels_njw_knn=labels_njw,
        labels_kmeans_pool=labels_pool,
        subset_idx=subset_idx,
        labels_subset_kmeans=labels_sub_km,
        labels_subset_njw_full=labels_sub_full,
        labels_subset_njw_knn=labels_sub_knn,
        gamma=GAMMA,
        gamma_subset=gamma_sub,
        embedding_2d_subset=embedding_2d,
    )
    print(f"đã ghi {(out / 'data' / 'outputs.npz').relative_to(REPO_ROOT)}")
    for row in results:
        print(f"{row['model']:<20} {row['representation']:<20} ARI {row['ARI']} NMI {row['NMI']}")


if __name__ == "__main__":
    main()
