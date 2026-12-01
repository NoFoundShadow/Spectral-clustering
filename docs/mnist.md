# Thí nghiệm MNIST: vai trò của đồ thị tương đồng trong NJW

Thí nghiệm này mở rộng phần Digits lên 70 000 ảnh. Câu hỏi chính là: với cùng
các bước NJW (chuẩn hóa $L_{sym}$, lấy $k$ vectơ riêng, chuẩn hóa hàng,
K-means), kết quả thay đổi thế nào khi chỉ đổi cách dựng đồ thị tương đồng
$W$. Ở quy mô 70 000 ảnh, ma trận $W$ đầy đủ $n\times n$ không còn khả thi,
nên đồ thị đầy đủ chỉ được chạy trên một tập con 5 000 ảnh.

Mọi con số dưới đây được chép từ các file trong `results/mnist/tables/`; nguồn
được ghi ở đầu mỗi mục hoặc ngay sau con số.

## 1. Dữ liệu

### 1.1. Nguồn và giấy phép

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

### 1.2. Dữ liệu thô

Nguồn: `results/mnist/tables/preprocessing_summary.csv`.

- 70 000 ảnh xám 28×28 kiểu `uint8` (0..255), xếp train 60 000 trước rồi đến
  test 10 000.
- Nhãn chỉ dùng để đánh giá và chẩn đoán đồ thị, không dùng để chọn tham số.
  Phân bố lớp:
  0:6903 1:7877 2:6990 3:7141 4:6824 5:6313 6:6876 7:7293 8:6825 9:6958.
- Không có ảnh trùng lặp và không có giá trị thiếu.
- 65/784 pixel luôn bằng 0, và 80.9 % tổng số giá trị bằng 0.

![Ảnh mẫu](../results/mnist/figures/samples.png)

## 2. Tiền xử lý (chốt trước, không dùng nhãn)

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

## 3. Hai cách dựng đồ thị

Theo von Luxburg (2007), có ba cách dựng đồ thị tương đồng chuẩn: đồ thị
$\varepsilon$-lân cận, đồ thị $m$-NN (và biến thể tương hỗ) và đồ thị đầy đủ.
Repo cài đặt hai cách sau; đồ thị $\varepsilon$-lân cận không được cài.
Cả hai dùng cùng trọng số RBF $w_{il} = \exp(-\gamma\|z_i-z_l\|^2)$, $w_{ii}=0$.

1. **Đồ thị RBF đầy đủ** (`spectral.py`, `graph="full"`): mọi cặp $i \ne l$
   đều có cạnh. $W$ đặc, $L_{sym}$ được phân rã bằng `numpy.linalg.eigh`.
   Bộ nhớ $O(n^2)$: với 70 000 ảnh, $W$ `float64` cần $70\,000^2\times 8$ byte
   ≈ 36.5 GiB, nên chỉ chạy trên tập con 5 000 ảnh.
2. **Đồ thị m-NN thưa** (`sparse_spectral.py`): `NearestNeighbors` tìm $m$
   láng giềng gần nhất của mỗi điểm (không tính chính nó). Cạnh $il$ được giữ
   nếu $i$ thuộc $m$-NN của $l$ hoặc ngược lại (quy tắc "hoặc"). $W$ được lưu
   dạng CSR `float32`. Với $S = D^{-1/2} W D^{-1/2}$ và $L_{sym} = I - S$ ta có
   $\lambda(L_{sym}) = 1 - \nu(S)$, nên $k$ trị riêng nhỏ nhất của $L_{sym}$ là
   $k$ trị riêng lớn nhất của $S$, tính bằng `eigsh(S, k, which="LA")` với `v0`
   cố định theo seed.

Hai bản dùng chung các bước còn lại: chuẩn hóa từng hàng của $U$ thành $T$, rồi
`KMeans(k, n_init=10, random_state=42)` trên $T$.

Kiểm chứng (`tests/test_sparse_spectral.py`): $W$ thưa trùng $W$ m-NN dense;
trị riêng từ `eigsh` trùng `eigh` với sai số ≤ 1e-6; nhãn của bản thưa và bản
dense có ARI = 1. Trên Digits 1 797 ảnh, bản thưa cho đúng nhãn của bản dense
(ARI = 1; ARI/NMI so với $y$ là 0.696/0.798, nguồn
`results/tables/results_knn.csv`).

### Cấu hình chốt trước

Mọi lựa chọn dưới đây được cố định trước khi xem kết quả. Không dò tham số.

- $k = 10$ và seed 42 cho mọi mô hình.
- $\gamma = 1/\text{median}\|z_i - z_l\|^2$ trên 1 000 000 cặp ngẫu nhiên:
  $\gamma = 0.054955675233619605$ cho 70 000 ảnh,
  $\gamma = 0.05489765824158225$ cho tập con (mọi cặp trong tập con).
- $m = 10$ (lý do ở mục 7).
- Mô hình trên `Z_pca` (70 000 × 50): K-means và NJW-10NN thưa. Mô hình phụ:
  K-means trên `Z_pool` (196 chiều).
- Tập con 5 000 ảnh (`default_rng(42)`, lấy không hoàn lại, sắp theo chỉ số):
  K-means, NJW-RBF đầy đủ và NJW-10NN thưa. Hai NJW dùng cùng $\gamma$, nên
  chỉ khác nhau ở đồ thị.

## 4. Kết quả

Nguồn: `results/mnist/tables/results.csv`. Mọi mô hình đều tìm được đủ 10 cụm.

| Mô hình | Biểu diễn | n | ARI | NMI |
| --- | --- | ---: | ---: | ---: |
| K-means | Z_pca | 70 000 | 0.360 | 0.481 |
| NJW, đồ thị 10-NN | Z_pca | 70 000 | 0.668 | 0.788 |
| K-means | Z_pool | 70 000 | 0.360 | 0.481 |
| K-means | Z_pca, tập con | 5 000 | 0.349 | 0.483 |
| NJW, đồ thị RBF đầy đủ | Z_pca, tập con | 5 000 | 0.374 | 0.481 |
| NJW, đồ thị 10-NN | Z_pca, tập con | 5 000 | 0.576 | 0.711 |

![ARI và NMI](../results/mnist/figures/metrics.png)

- NJW với đồ thị cục bộ (10-NN) vượt K-means: ARI 0.668 so với 0.360 trên
  70 000 ảnh, 0.576 so với 0.349 trên tập con. NJW với đồ thị đầy đủ thì
  không: ARI 0.374, gần K-means (0.349) trên cùng tập con và cùng $\gamma$.
- Vì các bước sau khi dựng $W$ là như nhau, khác biệt này đến từ đồ thị. Xu
  hướng giống trên Digits.
- K-means trên `Z_pool` cho kết quả gần như trùng K-means trên `Z_pca` (ARI
  0.359708 so với 0.359525), nên PCA 50 chiều không làm giảm chất lượng của
  K-means.
- Bảng chéo giữa K-means và NJW-10NN cho thấy nhiều cụm K-means bị NJW tách
  thành hai, ví dụ cụm K-means 1 và 6.

![Bảng chéo](../results/mnist/figures/contingency.png)
![Nhúng phổ](../results/mnist/figures/embedding.png)

## 5. Vì sao đồ thị đầy đủ thất bại

Nguồn: `m_sweep_subset5k.csv` (dòng `full`), `graph_props.csv`,
`diagnostics.csv`. Ký hiệu: phân hoạch theo nhãn $C = \{A_1,\dots,A_k\}$,
$d_i = \sum_l w_{il}$, $\mathrm{vol}(A) = \sum_{i\in A} d_i$, và

$$\rho(W) = \frac{\sum_{y_i\ne y_l} w_{il}}{\sum_{i,l} w_{il}},\qquad
\mathrm{Ncut}(C) = \sum_{j=1}^{k}\frac{\mathrm{cut}(A_j,\bar A_j)}{\mathrm{vol}(A_j)}.$$

Hai đại lượng này dùng nhãn nên chỉ để chẩn đoán, không để chọn tham số.

- **Trọng số gần như không phân biệt lớp.** Trên 10⁶ cặp ngẫu nhiên, trung vị
  $\|z_i-z_l\|^2$ là 13.2 với cặp cùng chữ số và 18.7 với cặp khác chữ số;
  hai phân bố chồng lấn nhiều. Với $\gamma = 1/18.2$, mọi cặp đều nhận trọng
  số cùng bậc độ lớn.
- **$\rho = 86.9\,\%$**, gần mức 90.0 % của một đồ thị có trọng số đều (tỉ lệ
  cặp khác chữ số, $1 - \sum_c p_c^2$). Khi các lớp có thể tích gần bằng nhau,
  $\mathrm{Ncut}(C) \approx k\rho$; thực tế $\mathrm{Ncut}(C) = 8.707$.
- **Phổ không có khối.** Theo Rayleigh–Ritz,
  $\sum_{j\le k}\lambda_j \le \mathrm{Ncut}(C)$; ở đây
  $\sum_{j\le 10}\lambda_j = 8.380$, nên mười trị riêng nhỏ nhất đều xa 0.
  Hơn nữa, vì $w_{il}\ge w_{\min}$ với mọi $i\ne l$, đồ thị đầy đủ thỏa
  $\lambda_2 \ge n\,w_{\min}/d_{\max}$ (hàm `lambda2_lower_bound`); với
  $w_{\min} = 0.0608$, $d_{\max} = 2513.3$ cận này là 0.121, thực tế
  $\lambda_2 = 0.872$. Như vậy trên đồ thị đầy đủ $\lambda_2$ luôn bị chặn
  xa 0, bất kể nhãn được phân bố thế nào.
- **Không gian phổ lệch khỏi không gian nhãn.** Đặt
  $Z_C[i, y_i] = \sqrt{d_i/\mathrm{vol}(A_{y_i})}$ (cột trực chuẩn) và
  $s = k - \|U^\top Z_C\|_F^2$. Với đồ thị đầy đủ $s = 5.77$, tức span($U$)
  chỉ chứa $(10-5.77)/10 \approx 42\,\%$ không gian nhãn.

![W đầy đủ và 10-NN, tập con sắp theo nhãn](../results/mnist/figures/W_heatmaps.png)
![Phân bố khoảng cách](../results/mnist/figures/distance_hist.png)

## 6. Vì sao đồ thị m-NN thành công

Nguồn: `m_sweep_70k.csv` (dòng $m = 10$), `purity_vs_n.csv`, `diagnostics.csv`.

| Đồ thị | n | Số cạnh | nnz | W (MiB) | Thành phần liên thông | Bậc min / median / max | ρ(W) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 10-NN | 70 000 | 508 796 | 1 017 592 | 8.03 | 1 | 5.60 / 11.74 / 43.27 | 0.046 |
| RBF đầy đủ | 5 000 | 12 497 500 | 24 995 000 | 190.73 | 1 | 826.3 / 1952.5 / 2513.3 | 0.869 |
| 10-NN | 5 000 | 35 676 | 71 352 | 0.56 | 1 | 4.78 / 10.47 / 33.10 | 0.131 |

- **$\rho$ nhỏ ⇒ Ncut nhỏ.** Đồ thị 10-NN trên 70 000 ảnh chỉ đặt 4.6 % trọng
  số giữa hai lớp, và $\mathrm{Ncut}(C) = 0.471$.
- **Ncut nhỏ ⇒ $k$ trị riêng nhỏ.** $\sum_{j\le 10}\lambda_j = 0.101 \le 0.471$,
  và $\lambda_{11} = 0.021$.
- **Không gian phổ gần không gian nhãn.** $s = 3.07$, tức span($U$) chứa
  khoảng 69 % không gian nhãn, so với 42 % của đồ thị đầy đủ.
- **Láng giềng gần càng sạch khi $n$ tăng.** Trên các tập con lồng nhau (hoán
  vị seed 0), tỉ lệ ảnh có láng giềng gần nhất khác nhãn giảm từ 10.4 %
  ($n = 1000$) xuống 2.2 % ($n = 70\,000$), và $\rho$ của đồ thị 10-NN giảm
  từ 25.8 % xuống 4.6 %. Đây là lý do đồ thị 10-NN trên 70 000 ảnh tốt hơn
  trên 5 000 ảnh ($\rho$ 0.046 so với 0.131).

## 7. Vì sao dùng đồ thị m-NN và chọn m = 10

$m = 10$ được chốt trước theo quy tắc $m \sim \log n$ (von Luxburg, 2007):
$\ln 70\,000 \approx 11.2$ (`graph_props.csv`). Giá trị này **không** được
chọn theo ARI. Bảng dưới là khảo sát độ nhạy làm sau, chỉ để kiểm tra kết
luận không phụ thuộc vào một giá trị $m$ cụ thể.

70 000 ảnh, $\gamma = 0.054956$ (nguồn: `m_sweep_70k.csv`). Mọi đồ thị đều
liên thông.

| m | Số cạnh | ρ | Ncut(C) | Σλ₁..₁₀ | λ₁₁ | s | ARI | NMI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 158 406 | 3.1 % | 0.311 | 0.039 | 0.008 | 2.82 | 0.671 | 0.806 |
| 5 | 258 922 | 3.7 % | 0.372 | 0.065 | 0.014 | 2.97 | 0.676 | 0.795 |
| 7 | 358 866 | 4.1 % | 0.417 | 0.082 | 0.017 | 3.03 | 0.673 | 0.793 |
| **10** | 508 796 | 4.6 % | 0.471 | 0.101 | 0.021 | 3.07 | 0.668 | 0.788 |
| 15 | 757 589 | 5.3 % | 0.541 | 0.125 | 0.025 | 3.12 | 0.661 | 0.780 |
| 20 | 1 005 499 | 5.9 % | 0.600 | 0.145 | 0.029 | 3.16 | 0.657 | 0.775 |
| 30 | 1 499 982 | 6.8 % | 0.694 | 0.175 | 0.035 | 3.22 | 0.651 | 0.762 |
| 50 | 2 484 033 | 8.2 % | 0.836 | 0.222 | 0.043 | 3.31 | 0.641 | 0.752 |
| 100 | 4 928 742 | 10.7 % | 1.087 | 0.305 | 0.058 | 3.44 | 0.626 | 0.734 |

Tập con 5 000 ảnh, $\gamma = 0.054898$ (nguồn: `m_sweep_subset5k.csv`).

| m | Số cạnh | ρ | Ncut(C) | Σλ₁..₁₀ | λ₁₁ | s | ARI | NMI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 11 130 | 8.4 % | 0.852 | 0.119 | 0.022 | 3.18 | 0.593 | 0.716 |
| 5 | 18 190 | 10.0 % | 1.018 | 0.197 | 0.039 | 3.29 | 0.591 | 0.728 |
| **10** | 35 676 | 13.1 % | 1.327 | 0.327 | 0.062 | 3.41 | 0.576 | 0.711 |
| 20 | 70 201 | 16.6 % | 1.686 | 0.486 | 0.094 | 3.52 | 0.542 | 0.678 |
| 50 | 173 046 | 24.3 % | 2.469 | 0.851 | 0.167 | 3.84 | 0.517 | 0.647 |
| 100 | 345 134 | 32.8 % | 3.337 | 1.356 | 0.262 | 4.13 | 0.488 | 0.622 |
| 200 | 691 810 | 44.0 % | 4.458 | 2.194 | 0.400 | 4.46 | 0.456 | 0.579 |
| 500 | 1 743 652 | 61.5 % | 6.177 | 3.946 | 0.614 | 5.07 | 0.405 | 0.513 |
| 1000 | 3 471 667 | 73.1 % | 7.328 | 5.398 | 0.780 | 5.59 | 0.377 | 0.492 |
| đầy đủ | 12 497 500 | 86.9 % | 8.707 | 8.380 | 0.966 | 5.77 | 0.374 | 0.481 |

![Độ nhạy theo m và theo n](../results/mnist/figures/m_sweep.png)

- Trên 70 000 ảnh, ARI nằm trong khoảng 0.626–0.676 với mọi $m$ từ 3 đến 100,
  luôn trên K-means (0.360). $m = 10$ không phải giá trị tốt nhất ($m = 5$ cho
  0.676); chênh lệch 0.008 ARI nhỏ so với khoảng cách tới K-means.
- Khi $m$ tăng, $\rho$, Ncut(C), $\sum\lambda$ và $s$ cùng tăng đơn điệu và ARI
  giảm. Trên tập con, ARI của $m = 1000$ (0.377) đã gần đồ thị đầy đủ (0.374),
  dù $\rho$ còn thấp hơn (73.1 % so với 86.9 %): đồ thị đầy đủ là giới hạn
  $m \to n-1$ của cùng họ đồ thị.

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
  **981 MiB**, đo trong một tiến trình con chỉ nạp `Z_pca` (RSS trước khi chạy
  164 MiB). W thưa chiếm 8.03 MiB (`diagnostics.csv`).
- **Thời gian.** NJW thưa trên 5 000 ảnh nhanh hơn bản dense khoảng 25 lần
  (1.04 s so với 25.70 s).
- **Bất thường chưa giải thích.** Lần chạy NJW đầu tiên nhanh hơn hai lần
  sau khoảng 2.4 lần (6.06 s so với 14.49 s), chủ yếu ở bước tìm láng giềng
  và `eigsh`. Có thể do tải nền hoặc nhiệt độ CPU; nhãn của cả 3 lần trùng
  nhau.
- **Phân tích đồ thị** (`scripts/mnist/mnist_graph_analysis.py`, nguồn
  `graph_props.csv`): khảo sát $m$ trên 70 000 ảnh 47.6 s (tìm 100-NN một lần
  2.5 s), trên tập con 45.6 s (riêng đồ thị đầy đủ 32.7 s), độ sạch láng giềng
  theo $n$ 5.8 s; đỉnh working set 1 400 MiB.

## 9. Giới hạn

- Một seed, một giá trị $\gamma$ cho mỗi tập. Không đánh giá độ biến thiên
  theo seed.
- Heuristic eigengap không gợi ý $k = 10$: trên cả ba đồ thị ở mục 6, khe trị
  riêng lớn nhất trong 11 khoảng đầu nằm sau $\lambda_1$ (`diagnostics.csv`).
  Kết quả ở mục 4 có được vì $k = 10$ được cho trước.
- Đồ thị đầy đủ chỉ được so trên tập con 5 000 ảnh; trên 70 000 ảnh chỉ có
  thể so gián tiếp qua xu hướng theo $m$.
- Cận $\lambda_2 \ge n\,w_{\min}/d_{\max}$ khá lỏng (0.121 so với 0.872); nó
  chỉ cho thấy $\lambda_2$ bị chặn xa 0, không giải thích giá trị cụ thể.
- $\rho$, Ncut(C) và $s$ dùng nhãn thật, nên chỉ là đại lượng chẩn đoán sau
  thí nghiệm.

## 10. Tái lập

Chạy từ thư mục gốc repo. Trên console Windows cp1252, đặt `PYTHONUTF8=1`.

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe scripts\mnist\download_mnist.py
.\.venv\Scripts\python.exe scripts\mnist\preprocess_mnist.py
.\.venv\Scripts\python.exe scripts\mnist\check_sparse_njw.py      # kiểm chứng trên Digits
.\.venv\Scripts\python.exe scripts\mnist\run_mnist_experiments.py # khoảng 2.5 phút
.\.venv\Scripts\python.exe scripts\mnist\make_mnist_figures.py
.\.venv\Scripts\python.exe scripts\mnist\mnist_graph_analysis.py  # mục 5–7, khoảng 1.7 phút
```

`run_mnist_experiments.py --dev` chạy cùng quy trình trên 2 000 / 500 ảnh và
ghi vào `results/mnist/logs/dev/` (không commit). `mnist_graph_analysis.py`
ghi từng dòng CSV ngay khi tính xong và bỏ qua các dòng đã có; xóa các file
`m_sweep_*.csv`, `purity_vs_n.csv` để tính lại.

## Tài liệu tham khảo

- Y. LeCun, C. Cortes, C. J. C. Burges. *The MNIST database of handwritten
  digits*. http://yann.lecun.com/exdb/mnist/
- A. Y. Ng, M. I. Jordan, Y. Weiss. *On spectral clustering: Analysis and an
  algorithm*. NIPS 2001.
- U. von Luxburg. *A Tutorial on Spectral Clustering*. Statistics and
  Computing, 17, 395–416, 2007.
