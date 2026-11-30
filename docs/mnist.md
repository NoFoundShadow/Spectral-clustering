# Thí nghiệm MNIST: NJW với đồ thị 10-NN thưa

Thí nghiệm này mở rộng phần Digits lên 70 000 ảnh. Ở quy mô này, ma trận
affinity đầy đủ $n \times n$ không còn khả thi, nên NJW được cài lại với đồ
thị m-NN thưa. Mọi số liệu dưới đây được chép từ các file trong
`results/mnist/tables/`.

## 1. Nguồn và giấy phép

- Bốn file IDX gốc (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`,
  `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`). Chúng được tải
  ngày 2026-11-30 từ bản sao CVDF
  `https://storage.googleapis.com/cvdf-datasets/mnist/`, vì trang
  `yann.lecun.com/exdb/mnist/` trả 404. Kích thước và SHA256 nằm trong
  [data/raw/mnist/SOURCE.md](../data/raw/mnist/SOURCE.md). Script
  `scripts/mnist/download_mnist.py` kiểm tra lại các SHA256 này.
- Giấy phép: trang gốc (yann.lecun.com/exdb/mnist) không ghi giấy phép, còn
  các nguồn thứ cấp ghi khác nhau (CC BY-SA 3.0, MIT, CC0). Thí nghiệm dùng
  dữ liệu cho mục đích học thuật và trích dẫn LeCun, Cortes, Burges.

## 2. Dữ liệu thô

Nguồn: `results/mnist/tables/preprocessing_summary.csv`.

- 70 000 ảnh xám 28×28 kiểu `uint8` (0..255), xếp train 60 000 trước rồi đến
  test 10 000.
- Nhãn chỉ dùng để đánh giá. Phân bố lớp:
  0:6903 1:7877 2:6990 3:7141 4:6824 5:6313 6:6876 7:7293 8:6825 9:6958.
- Không có ảnh trùng lặp và không có giá trị thiếu.
- 65/784 pixel luôn bằng 0, và 80.9 % tổng số giá trị bằng 0.

![Ảnh mẫu](../results/mnist/figures/samples.png)

## 3. Tiền xử lý (chốt trước, không dùng nhãn)

| Giai đoạn | p | Miền giá trị | Đặc trưng luôn 0 | Tỉ lệ giá trị 0 | MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Ảnh thô `uint8` | 784 | 0..255 | 65 | 0.809 | 52.34 |
| Chia 255, `float32` | 784 | 0..1 | 65 | 0.809 | 209.35 |
| Gộp khối 2×2 (trung bình) | 196 | 0..1 | 8 | 0.744 | 52.34 |
| PCA 50 chiều | 50 | −2.86..4.58 | 0 | 0 | 13.35 |

Lý do chọn từng bước:

- **Chia 255, không StandardScaler từng cột.** Mọi pixel đã cùng thang đo.
  Nếu chuẩn hóa từng cột, các pixel gần như luôn bằng 0 sẽ bị chia cho độ lệch
  chuẩn rất nhỏ. Trên Digits, bước này đã biến vài nét bút lạc vào vùng biên
  thành điểm ngoại lai.
- **Gộp khối 2×2.** Cách làm giống tác giả bộ Digits, vốn đếm pixel trong
  khối 4×4 để thu ảnh 32×32 về 8×8. Bước này giảm 784 chiều xuống 196, làm
  mượt các dịch chuyển nhỏ của nét bút, và giảm số pixel luôn bằng 0 từ 65
  xuống 8.
- **PCA 50 chiều** (`svd_solver="full"`, fit trên cả 70 000 ảnh). 50 thành
  phần giữ **91.94 %** phương sai của dữ liệu đã gộp. Khoảng cách Euclid trong
  50 chiều rẻ hơn khi tìm láng giềng và ít bị nhiễu bởi các hướng phương sai
  nhỏ.

![Gộp 2×2](../results/mnist/figures/pooling_example.png)
![Phương sai PCA](../results/mnist/figures/pca_variance.png)

Cache `data/processed/mnist/mnist_pre.npz` chứa ảnh, `Z_pool`, `Z_pca`, tỉ lệ
phương sai và SHA256 của các file nguồn. Cache chỉ được tính lại khi SHA256
nguồn thay đổi.

## 4. NJW với đồ thị thưa

Mã nguồn: `src/spectral_clustering/sparse_spectral.py`.

1. **Dựng W.** `NearestNeighbors` tìm 10 láng giềng gần nhất của mỗi điểm
   (không tính chính nó). Cạnh $ij$ được giữ nếu $i$ thuộc 10-NN của $j$ hoặc
   ngược lại (quy tắc OR). Trọng số là $w_{ij} = \exp(-\gamma\|z_i-z_j\|^2)$
   và $w_{ii}=0$. W được lưu ở dạng CSR `float32`, nên không bao giờ tạo ma
   trận $n\times n$ đặc.
2. **Chuẩn hóa.** $d_i = \sum_j w_{ij}$ (báo lỗi nếu có $d_i = 0$) và
   $S = D^{-1/2} W D^{-1/2}$. Vì $L_{sym} = I - S$ nên $\lambda(L_{sym}) = 1 - \nu(S)$.
   Do đó $k$ trị riêng nhỏ nhất của $L_{sym}$ chính là $k$ trị riêng lớn nhất
   của $S$. Chúng được tính bằng `eigsh(S, k, which="LA")` với `v0` cố định
   theo seed, rồi sắp tăng dần theo $\lambda$.
3. **Phân cụm.** Chuẩn hóa từng hàng của $U$ về độ dài 1 để được $T$, rồi chạy
   `KMeans(k, n_init=10, random_state=42)` trên $T$.

Kiểm chứng (`tests/test_sparse_spectral.py`):

- W thưa trùng với W 10-NN dense.
- Trị riêng từ `eigsh` trùng với `eigh` dense, sai số ≤ 1e-6.
- Nhãn của bản thưa và bản dense có ARI = 1.

Trên Digits 1 797 ảnh, bản thưa cho đúng các nhãn của
`digits_full_spectral_knn_labels` (ARI = 1), với ARI/NMI so với y là
0.696/0.798.

## 5. Cấu hình chốt trước

Mọi lựa chọn dưới đây được cố định trước khi xem kết quả. Không dò tham số.

- $k = 10$ và seed 42 cho mọi mô hình.
- Mô hình chính trên `Z_pca` (70 000 × 50):
  - K-means (`n_init=10`);
  - NJW-10NN thưa với $\gamma = 0.054955675233619605$, tức $1/\text{median}$
    bình phương khoảng cách trên 1 000 000 cặp ngẫu nhiên.
- Mô hình phụ: K-means trên `Z_pool` (196 chiều).
- Tập con 5 000 ảnh (`default_rng(42)`, lấy không hoàn lại, sắp theo chỉ số)
  trên `Z_pca`. Chạy K-means, NJW-RBF đầy đủ (code dense) và NJW-10NN thưa.
  Hai NJW dùng cùng $\gamma = 0.05489765824158225$ (1/median của mọi cặp
  trong tập con), nên chỉ khác nhau ở đồ thị.

## 6. Kết quả

Nguồn: `results/mnist/tables/results.csv`. Mọi mô hình đều tìm được đủ 10 cụm.

| Mô hình | Biểu diễn | n | ARI | NMI |
| --- | --- | ---: | ---: | ---: |
| K-means | Z_pca | 70 000 | 0.360 | 0.481 |
| **NJW-10NN thưa** | Z_pca | 70 000 | **0.668** | **0.788** |
| K-means | Z_pool | 70 000 | 0.360 | 0.481 |
| K-means | Z_pca, tập con | 5 000 | 0.349 | 0.483 |
| NJW-RBF đầy đủ | Z_pca, tập con | 5 000 | 0.374 | 0.481 |
| NJW-10NN thưa | Z_pca, tập con | 5 000 | 0.576 | 0.711 |

![ARI và NMI](../results/mnist/figures/metrics.png)

Nhận xét:

- Trên 70 000 ảnh, NJW-10NN có ARI gần gấp đôi K-means (0.668 so với 0.360).
- K-means trên `Z_pool` cho kết quả gần như trùng K-means trên `Z_pca` (ARI
  0.359708 so với 0.359525). Như vậy PCA 50 chiều không làm giảm chất lượng
  của K-means.
- Trên tập con, với cùng $\gamma$, đồ thị đầy đủ chỉ nhỉnh hơn K-means một
  chút. Đồ thị 10-NN vượt xa cả hai. Đây là cùng một xu hướng như trên Digits.
- Bảng chéo giữa K-means và NJW-10NN: sau khi ghép cặp cụm, 61.6 % số ảnh nằm
  trên đường chéo. Nhiều cụm K-means bị NJW tách thành hai, ví dụ cụm K-means 1
  và 6.

![Bảng chéo](../results/mnist/figures/contingency.png)
![Nhúng phổ](../results/mnist/figures/embedding.png)

## 7. Chẩn đoán đồ thị

Nguồn: `results/mnist/tables/diagnostics.csv`. Ký hiệu $\rho(W)$ là tỉ lệ tổng
trọng số nằm trên các cạnh nối hai lớp khác nhau.

| Đồ thị | n | Số cạnh | nnz | W (MiB) | Thành phần liên thông | Bậc min / median / max | ρ(W) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 10-NN | 70 000 | 508 796 | 1 017 592 | 8.03 | 1 | 5.60 / 11.74 / 43.27 | 0.046 |
| RBF đầy đủ | 5 000 | 12 497 500 | 24 995 000 | 190.73 | 1 | 826.3 / 1952.5 / 2513.3 | 0.869 |
| 10-NN | 5 000 | 35 676 | 71 352 | 0.56 | 1 | 4.78 / 10.47 / 33.10 | 0.131 |

Mười hai trị riêng nhỏ nhất của $L_{sym}$:

- 10-NN, 70 000: $\lambda_2 = 0.00475$, $\lambda_{10} = 0.01884$, $\lambda_{11} = 0.02093$.
- RBF đầy đủ, 5 000: $\lambda_2 = 0.872$, $\lambda_{10} = 0.964$.
- 10-NN, 5 000: $\lambda_2 = 0.0168$, $\lambda_{10} = 0.0559$.

![Trị riêng](../results/mnist/figures/eigenvalues.png)

Nhận xét:

- Với đồ thị đầy đủ, 87 % trọng số nằm giữa hai lớp khác nhau. Trị riêng
  $\lambda_2..\lambda_{12}$ dồn sát nhau quanh 0.87–0.97, nên phổ gần như
  không chứa cấu trúc cụm.
- Đồ thị 10-NN giữ lại chủ yếu các cạnh trong cùng lớp: $\rho$ chỉ còn 0.131
  trên 5 000 ảnh và 0.046 trên 70 000 ảnh. Khi mật độ điểm dày hơn, láng
  giềng gần nhất càng dễ cùng lớp.
- Trên cả ba đồ thị, khe trị riêng lớn nhất trong 11 khoảng đầu đều nằm sau
  $\lambda_1$, không phải sau $\lambda_{10}$. Vì vậy heuristic eigengap
  **không** gợi ý $k = 10$. Kết quả ở mục 6 có được là nhờ $k = 10$ đã được
  cho trước.

## 8. Chi phí

Nguồn: `results/mnist/tables/runtime.csv`. Mỗi bước được tính bằng trung vị
của 3 lần chạy (bước có ghi 1 lần thì chỉ chạy một lần). Máy chạy: Intel64
Family 6 Model 183, 24 nhân vật lý / 32 luồng, 31.7 GiB RAM, Python 3.12.10,
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1.

| Phạm vi | Bước | Trung vị (s) | Các lần chạy (s) |
| --- | --- | ---: | --- |
| 70 000 | Nạp cache (y, Z_pca, Z_pool) | 0.16 | 3 lần |
| 70 000 | Tiền xử lý từ ảnh `uint8` trong cache đến Z_pca | 3.07 | 1.01 / 3.07 / 3.72 |
| 70 000 | K-means trên Z_pca | 3.69 | 4.19 / 3.69 / 2.58 |
| 70 000 | NJW: tìm láng giềng | 7.50 | 3.24 / 7.53 / 7.50 |
| 70 000 | NJW: dựng W | 0.84 | 0.31 / 0.84 / 0.94 |
| 70 000 | NJW: `eigsh` | 4.87 | 1.39 / 4.95 / 4.87 |
| 70 000 | NJW: chuẩn hóa hàng | 0.011 | |
| 70 000 | NJW: K-means trên T | 0.99 | |
| 70 000 | NJW tổng | 14.49 | 6.06 / 14.49 / 14.49 |
| 70 000 | K-means trên Z_pool | 8.18 | 1 lần |
| 5 000 | K-means | 0.84 | 1 lần |
| 5 000 | NJW-RBF đầy đủ (dense) | 25.70 | 1 lần |
| 5 000 | NJW-10NN thưa | 1.04 | 1 lần |

- **RAM.** Đỉnh working set của bước `sparse_njw` trên 70 000 ảnh là
  **981 MiB**. Con số này đo trong một tiến trình con chỉ nạp `Z_pca`; RSS
  trước khi chạy là 164 MiB. W thưa chiếm 8.03 MiB. Một W `float64` đầy đủ
  cho 70 000 ảnh sẽ cần $70\,000^2 \times 8$ byte ≈ 36.5 GiB, vượt RAM của
  máy.
- **Thời gian.** NJW thưa trên 5 000 ảnh nhanh hơn bản dense khoảng 25 lần
  (1.04 s so với 25.70 s).
- **Bất thường chưa giải thích.** Lần chạy NJW đầu tiên nhanh hơn hai lần
  sau khoảng 2.4 lần (6.06 s so với 14.49 s), chủ yếu ở bước tìm láng giềng
  và `eigsh`. Có thể do tải nền hoặc nhiệt độ CPU; nhãn của cả 3 lần trùng
  nhau.

## 9. Tái lập

Chạy từ thư mục gốc repo. Trên console Windows cp1252, đặt `PYTHONUTF8=1`.

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe scripts\mnist\download_mnist.py
.\.venv\Scripts\python.exe scripts\mnist\preprocess_mnist.py
.\.venv\Scripts\python.exe scripts\mnist\check_sparse_njw.py      # kiểm chứng trên Digits
.\.venv\Scripts\python.exe scripts\mnist\run_mnist_experiments.py # khoảng 2.5 phút
.\.venv\Scripts\python.exe scripts\mnist\make_mnist_figures.py
```

`run_mnist_experiments.py --dev` chạy cùng quy trình trên 2 000 / 500 ảnh và
ghi vào `results/mnist/logs/dev/` (không commit).

## Tài liệu tham khảo

- Y. LeCun, C. Cortes, C. J. C. Burges. *The MNIST database of handwritten
  digits*. http://yann.lecun.com/exdb/mnist/
- A. Y. Ng, M. I. Jordan, Y. Weiss. *On spectral clustering: Analysis and an
  algorithm*. NIPS 2001.
