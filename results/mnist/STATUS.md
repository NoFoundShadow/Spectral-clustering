# MNIST — trạng thái: HOÀN TẤT (phiên 1/2 và 2/2, 2026-11-30)

Kết quả và mô tả đầy đủ: [docs/mnist.md](../../docs/mnist.md).

## Phiên 2 (đã xong)

| Commit | Nội dung |
| --- | --- |
| `exp: run NJW vs K-means on MNIST` | `scripts/mnist/run_mnist_experiments.py`, `scripts/mnist/make_mnist_figures.py`, `results/mnist/tables/{results,diagnostics,runtime}.csv`, `results/mnist/data/outputs.npz`, 4 hình; `sparse_njw` ghi thêm thời gian từng bước và T |
| `docs: document MNIST sparse NJW experiment` | `docs/mnist.md`, mục MNIST trong README, mục giấy phép trong SOURCE.md |

- ARI / NMI (k = 10, 70 000 ảnh): K-means Z_pca 0.360 / 0.481, NJW-10NN thưa
  0.668 / 0.788, K-means Z_pool 0.360 / 0.481. Tập con 5 000: K-means
  0.349 / 0.483, NJW-RBF đầy đủ 0.374 / 0.481, NJW-10NN 0.576 / 0.711.
- `sparse_njw` 70 000 ảnh: trung vị 14.49 s (3 lần), đỉnh RAM 981 MiB.
- Bất thường: lần chạy NJW đầu tiên 6.06 s, hai lần sau 14.49 s (chưa rõ nguyên nhân).
- Khe trị riêng lớn nhất nằm sau λ1 trên cả ba đồ thị, không sau λ10.

# Phiên 1 (lưu lại)

Nhánh `feat/mnist-sparse-njw` (tách từ `master` đã chứa `feat/raw-digits-preprocessing`).

## Đã xong

| Bước | Commit | Nội dung |
| --- | --- | --- |
| 1 | `data: add MNIST download script and source record` | `scripts/mnist/download_mnist.py`, `data/raw/mnist/SOURCE.md` |
| 2 | `feat: add MNIST parser and preprocessing pipeline` | `src/spectral_clustering/mnist.py`, `scripts/mnist/preprocess_mnist.py`, `tests/test_mnist.py`, bảng + 3 hình |
| 3 | `feat: add sparse NJW for large datasets` | `src/spectral_clustering/sparse_spectral.py`, `tests/test_sparse_spectral.py`, `scripts/mnist/check_sparse_njw.py` |

## Dữ liệu và cache

- Nguồn: bản sao CVDF `https://storage.googleapis.com/cvdf-datasets/mnist/`
  (trang LeCun trả 404). SHA256 trong `data/raw/mnist/SOURCE.md`.
  Giấy phép: trang gốc không ghi; nguồn thứ cấp ghi khác nhau (xem SOURCE.md).
- Cache: `data/processed/mnist/mnist_pre.npz` (gitignored, 34 MB): `y` uint8,
  `images` uint8 70000x28x28, `Z_pool` float32 70000x196, `Z_pca` float32
  70000x50, `explained_variance_ratio` (50), `pool_variance_ratio_all` (196),
  `sha256_*` của 4 file nguồn. Tạo lại: `python scripts/mnist/preprocess_mnist.py`
  (bỏ qua nếu SHA256 nguồn không đổi).
- Thứ tự: train 60 000 rồi test 10 000. Phân bố lớp:
  0:6903 1:7877 2:6990 3:7141 4:6824 5:6313 6:6876 7:7293 8:6825 9:6958.
- PCA 50 chiều giải thích 91.94 % phương sai của dữ liệu đã gộp 2x2.
- Không có ảnh trùng lặp, không giá trị thiếu ở cả 4 giai đoạn
  (`results/mnist/tables/preprocessing_summary.csv`).

## Gamma cho phiên 2

`gamma = 0.054955675233619605` = 1 / median ||z_i − z_j||² trên 1 000 000 cặp
i<j ngẫu nhiên của `Z_pca` (70 000 ảnh), `estimate_gamma(seed=42)`.

## Kiểm chứng sparse_njw trên Digits 1 797

X = `digits_full_X_scaled` (StandardScaler) trong `results/data/knn_outputs.npz`,
gamma = 0.010333793853706821, m = 10, seed 42.

| So sánh | Giá trị |
| --- | ---: |
| ARI(sparse, `digits_full_spectral_knn_labels`) | 1.000000 |
| ARI(sparse, y) | 0.696030 |
| NMI(sparse, y) | 0.798294 |

Đồ thị liên thông (1 thành phần), nnz = 25 236 = 2 × 12 618 cạnh, khớp
`knn_n_edges` trong `results/tables/knn_graph_diagnostics.csv`.

## Tập dev MNIST (2 000 ảnh ngẫu nhiên, seed 42, Z_pca, gamma ở trên, m = 10)

- `sparse_njw`: 0.24 s; RSS tiến trình không đổi (168 MiB), đỉnh working set
  của cả tiến trình 494 MiB (gồm nạp cache và `estimate_gamma`).
- 1 thành phần liên thông, nnz = 28 322, bậc min/mean/max = 4.83/10.6/30.3.
- `estimate_gamma` trên 70 000 ảnh: 0.4 s.
- Chưa tính ARI/NMI trên dev (theo yêu cầu không ghi kết quả).

## pytest

48 passed (gồm 7 test `test_mnist.py`, 5 test `test_sparse_spectral.py`).

## Vấn đề / chưa xác minh

- (Phiên 2 đã đo `sparse_njw` trên đủ 70 000 ảnh: nnz = 1 017 592.)
- Cần đặt `PYTHONUTF8=1` khi chạy script trên console Windows cp1252 (thông
  báo tiếng Việt).
- Log: `results/mnist/logs/{preprocess,check_sparse_njw,run_dev,run_full}.log` (gitignored).
