"""Vì sao đồ thị m-NN và độ nhạy theo m (MNIST, Z_pca).

Đọc cache ``data/processed/mnist/mnist_pre.npz`` và ``gamma``, ``gamma_subset``,
``subset_idx`` trong ``results/mnist/data/outputs.npz``. Không chạy lại pipeline
chính. Mỗi dòng CSV được ghi ngay khi tính xong; chạy lại thì bỏ qua các dòng
đã có (xóa file CSV để tính lại).

a) 70 000 ảnh, m in M_FULL: tính 100-NN một lần rồi cắt ``[:, :m]``.
b) Tập con 5 000 ảnh, m in M_SUBSET (1000-NN một lần) và đồ thị đầy đủ (eigh).
c) Độ sạch láng giềng theo n (hoán vị seed 0).
Rồi vẽ m_sweep.png, distance_hist.png, W_heatmaps.png.

Mỗi đồ thị: ``eigsh(S, k=11, which="LA")`` với v0 seed 42 như ``sparse_njw``;
K-means (n_init=10, random_state=42) trên 10 cột đầu sau chuẩn hóa hàng.
"""

import csv
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spectral_clustering.graph_analysis import (  # noqa: E402
    cross_weight_ratio,
    first_neighbor_disagreement,
    indicator_gap,
    lambda2_lower_bound,
    ncut_of_partition,
    neighbor_purity,
    rbf_graph_chunked,
)
from spectral_clustering.graphs import normalized_laplacian, rbf_affinity  # noqa: E402
from spectral_clustering.sparse_spectral import knn_indices  # noqa: E402

CACHE = REPO_ROOT / "data" / "processed" / "mnist" / "mnist_pre.npz"
OUTPUTS = REPO_ROOT / "results" / "mnist" / "data" / "outputs.npz"
TABLES = REPO_ROOT / "results" / "mnist" / "tables"
FIGURES = REPO_ROOT / "results" / "mnist" / "figures"
SEED = 42
K = 10
M_FULL = [3, 5, 7, 10, 15, 20, 30, 50, 100]
M_SUBSET = [3, 5, 10, 20, 50, 100, 200, 500, 1000]
N_PURITY = [1000, 2000, 5000, 10000, 20000, 40000, 70000]
KMEANS_ARI_70K = 0.359525  # results.csv, kmeans Z_pca 70000
BLUE, ORANGE, GREEN = "#257DE0", "#F47230", "#0FB38A"

FIELDS = [
    "m", "n", "n_edges", "n_components", "rho", "ncut", "vol_V", "vol_min", "vol_max",
    "sum_lambda_1_10", "lambda_11", "lambda_2", "s", "ARI", "NMI",
    "lambda2_bound", "w_min", "d_max", "seconds",
]


def peak_mib() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


def done_keys(path: Path, key: str) -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row[key] for row in csv.DictReader(f)}


def append_row(path: Path, fields: list[str], row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})


def cluster_rows(U: np.ndarray) -> np.ndarray:
    T = U / np.linalg.norm(U, axis=1, keepdims=True)
    return KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(T)


def analyze_sparse(W: sp.csr_matrix, y: np.ndarray) -> dict:
    d = np.asarray(W.sum(axis=1, dtype=np.float64)).ravel()
    inv_sqrt = sp.diags(1.0 / np.sqrt(d))
    S = (inv_sqrt @ W.astype(np.float64) @ inv_sqrt).tocsr()
    v0 = np.random.default_rng(SEED).uniform(-1.0, 1.0, size=W.shape[0])
    nu, vectors = eigsh(S, k=K + 1, which="LA", v0=v0)
    order = np.argsort(1.0 - nu, kind="stable")
    lam = (1.0 - nu)[order]
    U = vectors[:, order[:K]]
    labels = cluster_rows(U)
    return {
        "n_edges": W.nnz // 2,
        "n_components": connected_components(W, directed=False)[0],
        "rho": cross_weight_ratio(W, y),
        **ncut_of_partition(W, y),
        "sum_lambda_1_10": lam[:K].sum(),
        "lambda_11": lam[K],
        "lambda_2": lam[1],
        "s": indicator_gap(U, W, y),
        "ARI": adjusted_rand_score(y, labels),
        "NMI": normalized_mutual_info_score(y, labels),
    }


def analyze_full(W: np.ndarray, y: np.ndarray) -> dict:
    lam, vectors = np.linalg.eigh(normalized_laplacian(W))
    U = vectors[:, :K]
    labels = cluster_rows(U)
    bound = lambda2_lower_bound(W)
    n = W.shape[0]
    return {
        "n_edges": n * (n - 1) // 2,
        "n_components": 1,
        "rho": cross_weight_ratio(W, y),
        **ncut_of_partition(W, y),
        "sum_lambda_1_10": lam[:K].sum(),
        "lambda_11": lam[K],
        "lambda_2": lam[1],
        "s": indicator_gap(U, W, y),
        "ARI": adjusted_rand_score(y, labels),
        "NMI": normalized_mutual_info_score(y, labels),
        "lambda2_bound": bound["bound"],
        "w_min": bound["w_min"],
        "d_max": bound["d_max"],
    }


def report(tag: str, row: dict) -> None:
    print(f"{tag} m={row['m']}: rho={row['rho']:.4f} ncut={row['ncut']:.3f} "
          f"s={row['s']:.3f} ARI={row['ARI']:.3f} ({row['seconds']:.1f}s)", flush=True)


def m_sweep(Z, y, gamma, m_values, path, tag, max_m, props) -> np.ndarray:
    start = time.perf_counter()
    nb = knn_indices(Z, max_m)
    props[f"{tag}_knn{max_m}_seconds"] = time.perf_counter() - start
    done = done_keys(path, "m")
    for m in m_values:
        if str(m) in done:
            continue
        start = time.perf_counter()
        row = {"m": m, "n": len(Z), **analyze_sparse(rbf_graph_chunked(Z, nb[:, :m], gamma), y)}
        row["seconds"] = time.perf_counter() - start
        append_row(path, FIELDS, row)
        report(tag, row)
    return nb


def purity_vs_n(Z, y, gamma, path) -> None:
    fields = ["n", "rho_10nn", "first_neighbor_disagreement", "purity_10nn", "seconds"]
    done = done_keys(path, "n")
    perm = np.random.default_rng(0).permutation(len(Z))
    for n in N_PURITY:
        if str(n) in done:
            continue
        start = time.perf_counter()
        idx = perm[:n]
        nb = knn_indices(Z[idx], 10)
        W = rbf_graph_chunked(Z[idx], nb, gamma)
        row = {
            "n": n,
            "rho_10nn": cross_weight_ratio(W, y[idx]),
            "first_neighbor_disagreement": first_neighbor_disagreement(nb, y[idx]),
            "purity_10nn": neighbor_purity(nb, y[idx]),
            "seconds": time.perf_counter() - start,
        }
        append_row(path, fields, row)
        print(f"n={n}: rho={row['rho_10nn']:.4f} nn1_diff={row['first_neighbor_disagreement']:.4f}"
              f" purity={row['purity_10nn']:.4f}", flush=True)


def pair_distances(Z, y, n_pairs=1_000_000):
    """Same pair sampling as ``estimate_gamma`` (seed 42, i != j)."""
    rng = np.random.default_rng(SEED)
    i = rng.integers(0, len(Z), size=n_pairs)
    j = rng.integers(0, len(Z), size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    squared = np.empty(len(i))
    for start in range(0, len(i), 200_000):
        stop = start + 200_000
        diff = Z[i[start:stop]].astype(np.float64) - Z[j[start:stop]].astype(np.float64)
        squared[start:stop] = np.einsum("ij,ij->i", diff, diff)
    return squared, y[i] == y[j]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def figure_m_sweep(diff_pair_ratio: float) -> None:
    full = [r for r in read_csv(TABLES / "m_sweep_70k.csv")]
    sub = [r for r in read_csv(TABLES / "m_sweep_subset5k.csv") if r["m"] != "full"]
    sub_full = next(r for r in read_csv(TABLES / "m_sweep_subset5k.csv") if r["m"] == "full")
    pur = read_csv(TABLES / "purity_vs_n.csv")
    col = lambda rows, key: np.array([float(r[key]) for r in rows])  # noqa: E731
    x_full = int(sub_full["n"]) - 1

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    ax.plot(col(full, "m"), col(full, "ARI"), "o-", color=BLUE, label="m-NN, n = 70 000")
    ax.plot(col(sub, "m"), col(sub, "ARI"), "s-", color=ORANGE, label="m-NN, n = 5 000")
    ax.plot([x_full], [float(sub_full["ARI"])], "D", color=GREEN, ms=8,
            label="Đồ thị đầy đủ, n = 5 000")
    ax.axhline(KMEANS_ARI_70K, color="0.4", ls="--", lw=1, label="K-means, n = 70 000")
    ax.axvline(10, color="0.6", ls=":", lw=1)
    ax.text(10, 0.97, " m = 10", color="0.3", va="top", transform=ax.get_xaxis_transform())
    ax.set(xscale="log", xlabel="m (số láng giềng)", ylabel="ARI", ylim=(0.33, 0.70))
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    ax.plot(col(full, "m"), col(full, "rho"), "o-", color=BLUE, label="m-NN, n = 70 000")
    ax.plot(col(sub, "m"), col(sub, "rho"), "s-", color=ORANGE, label="m-NN, n = 5 000")
    ax.plot([x_full], [float(sub_full["rho"])], "D", color=GREEN, ms=8,
            label="Đồ thị đầy đủ, n = 5 000")
    ax.axhline(diff_pair_ratio, color="0.4", ls="--", lw=1,
               label=f"Tỉ lệ cặp khác chữ số ({diff_pair_ratio:.1%})")
    ax.axvline(10, color="0.6", ls=":", lw=1)
    ax.set(xscale="log", xlabel="m (số láng giềng)", ylabel="ρ (tỉ lệ trọng số giữa hai lớp)",
           ylim=(0, 1))
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    ax.plot(col(pur, "n"), col(pur, "rho_10nn"), "o-", color=BLUE, label="ρ của đồ thị 10-NN")
    ax.plot(col(pur, "n"), col(pur, "first_neighbor_disagreement"), "s-", color=ORANGE,
            label="Láng giềng gần nhất khác nhãn")
    ax.set(xscale="log", xlabel="n (số ảnh)", ylabel="Tỉ lệ", ylim=(0, None))
    ax.legend(fontsize=8)
    for ax, tag in zip(axes, "abc"):
        ax.text(0, 1.02, f"({tag})", transform=ax.transAxes, va="bottom", fontweight="bold")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "m_sweep.png", dpi=150)
    plt.close(fig)


def figure_distance_hist(squared, same) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, np.percentile(squared, 99.5), 120)
    for mask, color, name in ((same, BLUE, "Cặp cùng chữ số"), (~same, ORANGE, "Cặp khác chữ số")):
        med = np.median(squared[mask])
        ax.hist(squared[mask], bins=bins, density=True, alpha=0.55, color=color,
                label=f"{name} (trung vị {med:.1f})")
        ax.axvline(med, color=color, lw=1.5)
    ax.axvline(np.median(squared), color="0.3", ls="--", lw=1,
               label=f"Trung vị mọi cặp = 1/γ ({np.median(squared):.1f})")
    ax.set(xlabel="‖z_i − z_j‖² (Z_pca, 10⁶ cặp ngẫu nhiên)", ylabel="Mật độ")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "distance_hist.png", dpi=150)
    plt.close(fig)


def figure_heatmaps(Zs, ys, gamma_subset, nb_sub, W_full=None) -> None:
    order = np.argsort(ys, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    n, bins = len(ys), 250
    if W_full is None:
        W_full = rbf_affinity(Zs, gamma=gamma_subset)
    block = n // bins
    W_sorted = W_full[np.ix_(order, order)]
    W_blocks = W_sorted.reshape(bins, block, bins, block).mean(axis=(1, 3))
    del W_sorted
    W10 = rbf_graph_chunked(Zs, nb_sub[:, :10], gamma_subset).tocoo()
    counts, _, _ = np.histogram2d(rank[W10.row], rank[W10.col], bins=bins, range=[[0, n], [0, n]])
    boundaries = np.searchsorted(ys[order], np.arange(1, 10))
    centers = (np.concatenate([[0], boundaries]) + np.concatenate([boundaries, [n]])) / 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    panels = [
        (W_blocks, "Blues", "Trung bình w_il trong ô", "Đồ thị RBF đầy đủ"),
        (counts, "Oranges", "Số cạnh trong ô", "Đồ thị 10-NN"),
    ]
    for ax, (data, cmap, cbar_label, name) in zip(axes, panels):
        im = ax.imshow(data, cmap=cmap, extent=[0, n, n, 0], interpolation="nearest")
        for b in boundaries:
            ax.axhline(b, color="0.5", lw=0.4)
            ax.axvline(b, color="0.5", lw=0.4)
        ax.set_xticks(centers, [str(c) for c in range(10)])
        ax.set_yticks(centers, [str(c) for c in range(10)])
        ax.set(xlabel=f"{name}: ảnh sắp theo nhãn", ylabel="Nhãn")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    fig.tight_layout()
    fig.savefig(FIGURES / "W_heatmaps.png", dpi=150)
    plt.close(fig)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with np.load(CACHE) as data:
        Z = data["Z_pca"]
        y = data["y"].astype(np.int64)
    with np.load(OUTPUTS) as data:
        gamma = float(data["gamma"])
        gamma_subset = float(data["gamma_subset"])
        subset_idx = data["subset_idx"]
    props = {"n": len(Z), "ln_n": float(np.log(len(Z))), "gamma": gamma,
             "gamma_subset": gamma_subset}
    p = np.bincount(y) / len(y)
    props["diff_digit_pair_ratio"] = float(1 - np.sum(p**2))
    timings = {}

    start = time.perf_counter()
    m_sweep(Z, y, gamma, M_FULL, TABLES / "m_sweep_70k.csv", "70k", max(M_FULL), props)
    timings["a_70k"] = time.perf_counter() - start

    start = time.perf_counter()
    Zs, ys = Z[subset_idx], y[subset_idx]
    path_sub = TABLES / "m_sweep_subset5k.csv"
    nb_sub = m_sweep(Zs, ys, gamma_subset, M_SUBSET, path_sub, "5k", max(M_SUBSET), props)
    W_full = rbf_affinity(Zs, gamma=gamma_subset)
    if "full" not in done_keys(path_sub, "m"):
        t0 = time.perf_counter()
        row = {"m": "full", "n": len(Zs), **analyze_full(W_full, ys)}
        row["seconds"] = time.perf_counter() - t0
        append_row(path_sub, FIELDS, row)
        report("5k", row)
        print(f"5k full: lambda2={row['lambda_2']:.4f} bound={row['lambda2_bound']:.4f}")
    timings["b_subset"] = time.perf_counter() - start

    start = time.perf_counter()
    purity_vs_n(Z, y, gamma, TABLES / "purity_vs_n.csv")
    timings["c_purity"] = time.perf_counter() - start

    start = time.perf_counter()
    squared, same = pair_distances(Z, y)
    props["n_pairs"] = len(squared)
    props["median_sq_dist_all"] = float(np.median(squared))
    props["median_sq_dist_same_digit"] = float(np.median(squared[same]))
    props["median_sq_dist_diff_digit"] = float(np.median(squared[~same]))
    props["sampled_diff_digit_pair_ratio"] = float(np.mean(~same))
    figure_m_sweep(props["diff_digit_pair_ratio"])
    figure_distance_hist(squared, same)
    figure_heatmaps(Zs, ys, gamma_subset, nb_sub, W_full)
    timings["figures"] = time.perf_counter() - start

    for name, seconds in timings.items():
        props[f"time_{name}_seconds"] = seconds
    props["peak_working_set_mib"] = peak_mib()
    with open(TABLES / "graph_props.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["property", "value"])
        writer.writerows(props.items())
    print("timings:", {k: round(v, 1) for k, v in timings.items()},
          f"peak={props['peak_working_set_mib']:.0f} MiB")


if __name__ == "__main__":
    main()
