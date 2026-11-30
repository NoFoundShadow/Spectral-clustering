# MNIST — trạng thái sau phiên 1/2 (2026-11-30)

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
  Giấy phép: **chưa xác minh** (không trang nguồn nào truy cập được ghi giấy phép).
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

- Giấy phép MNIST chưa xác minh từ trang nguồn (OpenML không kết nối được).
- Chưa chạy `sparse_njw` trên đủ 70 000 ảnh: thời gian `eigsh` và RAM ở quy
  mô đầy đủ chưa đo (dự kiến nnz ≈ 1 triệu, không có ma trận n x n đặc).
- Cần đặt `PYTHONUTF8=1` khi chạy script trên console Windows cp1252 (thông
  báo tiếng Việt).
- Log: `results/mnist/logs/{preprocess,check_sparse_njw}.log` (gitignored).
