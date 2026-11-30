"""Tái lập bước đếm khối 4x4 trên bitmap UCI thô và đối chiếu với bản 8x8.

Đọc ``data/raw/optdigits`` (chạy ``scripts/download_raw_digits.py`` trước),
ghi bảng vào ``results/tables`` và hình vào ``results/figures/preprocessing``.
Không chạy phân cụm.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

from spectral_clustering.preprocessing import standardize_features
from spectral_clustering.raw_digits import block_count, parse_orig, parse_processed

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "optdigits"
TABLE_DIR = REPO_ROOT / "results" / "tables"
FIGURE_DIR = REPO_ROOT / "results" / "figures" / "preprocessing"

# Tên file orig và nhóm người viết theo optdigits-orig.names
ORIG_FILES = {
    "tra": "Training",
    "cv": "Validation",
    "wdep": "Writer-dependent",
    "windep": "Writer-independent",
}
EXAMPLE_DIGITS = (0, 3, 5, 8)
SAMPLES_PER_DIGIT = 10


def _class_counts(y: np.ndarray) -> str:
    return "/".join(str(c) for c in np.bincount(y, minlength=10))


def _n_duplicates(X: np.ndarray) -> int:
    return int(len(X) - len(np.unique(X, axis=0)))


def _fmt(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.4f}"


def _stage_row(stage: str, source: str, X: np.ndarray, y: np.ndarray, domain) -> dict:
    """Thống kê một giai đoạn; ``domain`` là tập giá trị hợp lệ hoặc None."""
    constant = np.ptp(X, axis=0) == 0
    n_invalid = 0 if domain is None else int((~np.isin(X, domain)).sum())
    return {
        "stage": stage,
        "source_file": source,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "value_range": f"[{_fmt(X.min())}, {_fmt(X.max())}]",
        "n_constant_features": int(constant.sum()),
        "n_always_zero_features": int((X == 0).all(axis=0).sum()),
        "n_duplicate_rows": _n_duplicates(X),
        "n_missing": int(np.isnan(X.astype(np.float64)).sum()),
        "n_invalid_values": n_invalid,
        "zero_fraction": round(float((X == 0).mean()), 6),
        "n_classes": int(len(np.unique(y))),
        "class_counts": _class_counts(y),
    }


def _keys(X: np.ndarray, y: np.ndarray) -> list[tuple[bytes, int]]:
    X = np.ascontiguousarray(X, dtype=np.int64)
    return [(row.tobytes(), int(label)) for row, label in zip(X, y)]


def _match_row(name: str, X: np.ndarray, y: np.ndarray, target: str, Xt, yt) -> dict:
    """So khớp theo nội dung (vector 64 chiều + nhãn), không phụ thuộc thứ tự."""
    vec_t = {k for k, _ in _keys(Xt, yt)}
    pairs_o, pairs_t = Counter(_keys(X, y)), Counter(_keys(Xt, yt))
    keys_o = _keys(X, y)
    n_vec = sum(k in vec_t for k, _ in keys_o)
    n_vec_label = sum(pairs_t[k] > 0 for k in keys_o)
    same_shape = X.shape == Xt.shape
    same_order = bool(same_shape and (X == Xt).all() and (y == yt).all())
    n_row_diff = int(((X != Xt).any(axis=1) | (y != yt)).sum()) if same_shape else None
    max_abs = int(np.abs(X - Xt).max()) if same_shape else None
    return {
        "orig_source": name,
        "target": target,
        "n_orig": len(X),
        "n_target": len(Xt),
        "n_orig_vector_in_target": n_vec,
        "n_orig_vector_and_label_in_target": n_vec_label,
        "n_label_conflicts": n_vec - n_vec_label,
        "n_target_matched": sum(pairs_o[k] > 0 for k in _keys(Xt, yt)),
        "bijection": pairs_o == pairs_t,
        "same_order": same_order,
        "n_rows_differ_same_index": n_row_diff,
        "max_abs_diff_same_index": max_abs,
    }


def _report_mismatch(name: str, X, y, Xt, yt) -> None:
    """In số ảnh lệch, độ lệch lớn nhất và 3 ví dụ (theo cùng chỉ số)."""
    bad = np.flatnonzero((X != Xt).any(axis=1) | (y != yt))
    print(f"  {name}: {len(bad)} ảnh lệch, |lệch| lớn nhất = {np.abs(X - Xt).max()}")
    for i in bad[:3]:
        print(f"    #{i}: nhãn {y[i]} vs {yt[i]}, ô lệch {np.flatnonzero(X[i] != Xt[i]).tolist()}")


def _plot_raw_to_blocks(bitmaps, counts, y, sk_images, sk_index, path: Path) -> None:
    examples = [int(np.flatnonzero(y == d)[0]) for d in EXAMPLE_DIGITS]
    fig, axes = plt.subplots(len(examples), 3, figsize=(11, 3.7 * len(examples)))
    fig.patch.set_facecolor("white")
    for row, i in enumerate(examples):
        ax = axes[row, 0]
        ax.imshow(bitmaps[i], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        for t in np.arange(4, 32, 4) - 0.5:
            ax.axhline(t, color="tab:red", lw=0.6)
            ax.axvline(t, color="tab:red", lw=0.6)
        ax.set_title(f"windep #{i}, nhãn {y[i]}: bitmap 32×32\n(lưới khối 4×4)", fontsize=10)

        ax = axes[row, 1]
        ax.imshow(counts[i], cmap="gray_r", vmin=0, vmax=16, interpolation="nearest")
        for (r, c), v in np.ndenumerate(counts[i]):
            ax.text(c, r, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 8 else "black")
        ax.set_title("Số pixel bật mỗi khối\n(nhóm tính, 0..16)", fontsize=10)

        j = sk_index[i]
        ax = axes[row, 2]
        ax.imshow(sk_images[j], cmap="gray_r", vmin=0, vmax=16, interpolation="nearest")
        same = "khớp" if np.array_equal(sk_images[j], counts[i]) else "KHÔNG khớp"
        ax.set_title(f"load_digits #{j}\n({same} với cột giữa)", fontsize=10)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Từ bitmap 32×32 đến ma trận 8×8 bằng đếm khối 4×4", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_raw_samples(bitmaps, y, path: Path) -> None:
    fig, axes = plt.subplots(10, SAMPLES_PER_DIGIT, figsize=(SAMPLES_PER_DIGIT * 1.0, 10.6))
    fig.patch.set_facecolor("white")
    for d in range(10):
        idx = np.flatnonzero(y == d)[:SAMPLES_PER_DIGIT]
        for c, i in enumerate(idx):
            ax = axes[d, c]
            ax.imshow(bitmaps[i], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[d, 0].set_ylabel(str(d), rotation=0, fontsize=12, labelpad=12, va="center")
    fig.suptitle(
        f"Bitmap thô 32×32 (optdigits-orig.windep): {SAMPLES_PER_DIGIT} ảnh đầu mỗi chữ số",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    orig = {}
    for name, group in ORIG_FILES.items():
        bitmaps, labels = parse_orig(RAW_DIR / f"optdigits-orig.{name}")
        orig[name] = (bitmaps, labels, block_count(bitmaps).reshape(len(bitmaps), 64))
        print(f"optdigits-orig.{name} ({group}): {len(bitmaps)} ảnh")

    X_tra, y_tra = parse_processed(RAW_DIR / "optdigits.tra")
    X_tes, y_tes = parse_processed(RAW_DIR / "optdigits.tes")
    digits = load_digits()
    X_sk, y_sk = digits.data.astype(np.int64), digits.target.astype(np.int64)
    if not np.array_equal(digits.data, X_sk):
        raise SystemExit("load_digits().data có giá trị không nguyên")

    # Bảng tóm tắt các giai đoạn
    rows = []
    for name, (bitmaps, labels, _) in orig.items():
        rows.append(_stage_row("1_raw_bitmap_32x32", f"optdigits-orig.{name}",
                               bitmaps.reshape(len(bitmaps), -1), labels, (0, 1)))
    for name, (_, labels, counts) in orig.items():
        rows.append(_stage_row("2_block_count_8x8", f"optdigits-orig.{name}",
                               counts, labels, np.arange(17)))
    rows.append(_stage_row("2_block_count_8x8", "optdigits.tra", X_tra, y_tra, np.arange(17)))
    rows.append(_stage_row("2_block_count_8x8", "optdigits.tes", X_tes, y_tes, np.arange(17)))
    rows.append(_stage_row("2_block_count_8x8", "sklearn load_digits", X_sk, y_sk, np.arange(17)))
    rows.append(_stage_row("3_standard_scaler", "sklearn load_digits",
                           standardize_features(X_sk), y_sk, None))
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLE_DIR / "raw_preprocessing_summary.csv", index=False)

    # So khớp theo nội dung
    combined = [orig[n] for n in ("tra", "cv", "wdep")]
    X_comb = np.vstack([c for _, _, c in combined])
    y_comb = np.concatenate([lab for _, lab, _ in combined])
    sources = {f"optdigits-orig.{n}": (c, lab) for n, (_, lab, c) in orig.items()}
    sources["optdigits-orig.tra+cv+wdep"] = (X_comb, y_comb)
    targets = {
        "optdigits.tra": (X_tra, y_tra),
        "optdigits.tes": (X_tes, y_tes),
        "sklearn load_digits": (X_sk, y_sk),
    }
    match_rows = [
        _match_row(s, X, y, t, Xt, yt)
        for s, (X, y) in sources.items()
        for t, (Xt, yt) in targets.items()
    ]
    match_rows.append(_match_row("optdigits.tes", X_tes, y_tes, "sklearn load_digits", X_sk, y_sk))
    match = pd.DataFrame(match_rows).astype(
        {"n_rows_differ_same_index": "Int64", "max_abs_diff_same_index": "Int64"}
    )
    match.to_csv(TABLE_DIR / "raw_vs_processed_match.csv", index=False)

    expected = [
        ("optdigits-orig.windep", "optdigits.tes"),
        ("optdigits-orig.windep", "sklearn load_digits"),
        ("optdigits-orig.tra+cv+wdep", "optdigits.tra"),
    ]
    print("\nĐối chiếu chính:")
    for s, t in expected:
        r = match[(match.orig_source == s) & (match.target == t)].iloc[0]
        print(f"  {s} -> {t}: {r.n_orig_vector_and_label_in_target}/{r.n_orig} khớp "
              f"(vector+nhãn), song ánh={r.bijection}, cùng thứ tự={r.same_order}")
        if not r.same_order and r.n_orig == r.n_target:
            _report_mismatch(s, *sources[s], *targets[t])

    # Chỉ số load_digits tương ứng từng ảnh windep (tìm theo nội dung)
    bitmaps, labels, counts = orig["windep"]
    lookup: dict[tuple[bytes, int], int] = {}
    for j, k in enumerate(_keys(X_sk, y_sk)):
        lookup.setdefault(k, j)
    sk_index = {i: lookup.get(k, -1) for i, k in enumerate(_keys(counts, labels))}
    _plot_raw_to_blocks(bitmaps, counts.reshape(-1, 8, 8), labels,
                        X_sk.reshape(-1, 8, 8), sk_index, FIGURE_DIR / "raw_to_blocks.png")
    _plot_raw_samples(bitmaps, labels, FIGURE_DIR / "raw_samples.png")

    print("\n" + summary.to_string(index=False))
    print("\n" + json.dumps(match.to_dict(orient="records"), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
