# Spectral Clustering — CS115

Đồ án môn **Toán cho Khoa học máy tính (CS115)**, Trường Đại học Công nghệ
Thông tin, ĐHQG-HCM.

Repo cài đặt thuật toán Spectral Clustering chuẩn hóa theo Ng–Jordan–Weiss
(đồ thị RBF, Laplacian chuẩn hóa đối xứng $L_{\mathrm{sym}}$, chuẩn hóa hàng
và K-Means) bằng NumPy, sau đó so sánh với K-Means và DBSCAN trên bốn tập dữ
liệu synthetic và một tập dữ liệu thực tế (Digits), rồi mở rộng lên MNIST.

Thông điệp chính: **Spectral Clustering hiệu quả hay không phụ thuộc vào cách
dựng đồ thị tương đồng.** Trên MNIST, với cùng các bước NJW, đồ thị đầy đủ chỉ
ngang K-means (ARI 0.374 so với 0.349 trên tập con 5 000 ảnh), còn đồ thị
10-NN cho ARI gần gấp đôi K-means (0.668 so với 0.360 trên 70 000 ảnh). Nguồn:
[results/mnist/tables/results.csv](results/mnist/tables/results.csv).

## Nội dung chính

- Cài đặt Spectral Clustering của nhóm trong
  `src/spectral_clustering/spectral.py`. Kết quả không dùng
  `sklearn.cluster.SpectralClustering`.
- Ví dụ tính tay $W$, $D$, $L$ có test đối chiếu và notebook minh họa từng bước
  $X \to W \to L_{\mathrm{sym}} \to U \to T \to$ nhãn.
- Thí nghiệm tái lập được: 5 dataset × 3 mô hình = 15 lượt chạy, đánh giá bằng
  ARI và NMI so với nhãn thật.
- Thí nghiệm bổ sung với đồ thị $m$-NN ($m=10$ chốt trước, không dò tham số)
  trên bốn tập synthetic và Digits đầy đủ 1 797 mẫu.
- Tài liệu lý thuyết, phương pháp thực nghiệm và báo cáo dùng chung một bộ ký
  hiệu (xem [docs/theory.md](docs/theory.md#0-ký-hiệu)).

## Thuật toán

Với dữ liệu đã chuẩn hóa $X\in\mathbb{R}^{n\times p}$ và số cụm $k$:

1. Dựng ma trận tương đồng
   $w_{ij}=\exp(-\gamma\lVert x_i-x_j\rVert^2)$ với $i\ne j$, $w_{ii}=0$,
   trong đó $\gamma=1/(2\sigma^2)$.
2. Tính $d_i=\sum_j w_{ij}$, $D=\operatorname{diag}(d_1,\ldots,d_n)$ và
   $L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2}$.
3. Lấy $k$ vector riêng ứng với $k$ trị riêng nhỏ nhất của $L_{\mathrm{sym}}$,
   ghép thành $U\in\mathbb{R}^{n\times k}$.
4. Chuẩn hóa từng hàng của $U$ thành $T$.
5. Chạy K-Means trên các hàng của $T$ để lấy nhãn cụm.

### Ba cách dựng đồ thị tương đồng

Theo von Luxburg (2007), với $N_m(i)$ là tập $m$ láng giềng gần nhất của $x_i$:

- Đồ thị $\varepsilon$-lân cận: nối $i, j$ khi $\lVert x_i-x_j\rVert<\varepsilon$.
- Đồ thị $m$-NN: nối $i, j$ khi $j\in N_m(i)$ **hoặc** $i\in N_m(j)$ (dùng
  trong repo); đồ thị $m$-NN tương hỗ: khi $j\in N_m(i)$ **và** $i\in N_m(j)$.
- Đồ thị đầy đủ RBF: $w_{ij}=\exp(-\gamma\lVert x_i-x_j\rVert^2)$ với mọi
  $i\ne j$.

Repo cài đặt đồ thị đầy đủ (`graph="full"`, mặc định, như bước 1 ở trên) và
đồ thị $m$-NN (`graph="knn"`, mặc định `n_neighbors=10`; bản thưa cho dữ liệu
lớn trong `sparse_spectral.py`). Trên đồ thị $m$-NN, cạnh được giữ mang cùng
trọng số RBF, các cạnh khác bằng 0; các bước 2–5 không đổi. Đồ thị
$\varepsilon$-lân cận chỉ được nêu để đối chiếu, không được cài.

## Dữ liệu

| Dataset | Loại | Số quan sát $n$ | Số đặc trưng $p$ | Số lớp |
| --- | --- | ---: | ---: | ---: |
| Blobs | synthetic | 300 | 2 | 3 |
| Moons | synthetic | 300 | 2 | 2 |
| Circles | synthetic | 300 | 2 | 2 |
| Anisotropic | synthetic | 300 | 2 | 3 |
| Digits (500/1 797 mẫu) | thực tế, UCI Optical Recognition of Handwritten Digits | 500 | 64 | 10 |
| Digits đầy đủ | thực tế, UCI Optical Recognition of Handwritten Digits | 1 797 | 64 | 10 |

Dữ liệu synthetic được sinh bằng scikit-learn với seed 42. Digits được nạp qua
`sklearn.datasets.load_digits`, sau đó lấy cố định 500 mẫu bằng
`numpy.random.default_rng(42)`; thí nghiệm bổ sung dùng đủ 1 797 mẫu theo
thứ tự gốc. Phân bố lớp, cấu hình mô hình và dữ liệu dùng
trong kiểm thử được mô tả trong [docs/methodology.md](docs/methodology.md).

Bản thô của Digits (bitmap $32\times32$ từ UCI, CC BY 4.0) nằm trong
`data/raw/optdigits/` kèm [SOURCE.md](data/raw/optdigits/SOURCE.md). Đếm số
pixel bật trong từng khối $4\times4$ tái lập đúng 1 797/1 797 ảnh của
`load_digits` (file `optdigits-orig.windep`, cùng thứ tự). Tải lại, kiểm tra
SHA256 và đối chiếu:

```powershell
.\.venv\Scripts\python.exe scripts\download_raw_digits.py
.\.venv\Scripts\python.exe scripts\compare_raw_preprocessing.py
```

## Kết quả

ARI / NMI so với nhãn thật (nguồn:
[results_final.csv](results/tables/results_final.csv)):

| Dataset | K-Means | DBSCAN | Spectral-RBF |
| --- | ---: | ---: | ---: |
| Blobs | 1.000 / 1.000 | 0.995 / 0.992 | 1.000 / 1.000 |
| Moons | 0.470 / 0.374 | 1.000 / 1.000 | 0.987 / 0.971 |
| Circles | −0.003 / 0.000 | 1.000 / 1.000 | −0.003 / 0.001 |
| Anisotropic | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Digits | 0.551 / 0.691 | 0.001 / 0.016 | 0.525 / 0.637 |

![So sánh trên bốn tập synthetic](results/figures/experiments/synthetic_comparison.png)

Spectral-RBF cải thiện rõ so với K-Means trên Moons. Với $\gamma=5$ chung cho
các tập synthetic, Spectral-RBF không tách được Circles, và trên tập con Digits
K-Means nhỉnh hơn. Phân tích chi tiết và giới hạn của thí nghiệm nằm trong
[reports/report.md](reports/report.md).

### Thí nghiệm bổ sung: đồ thị 10-NN

Cùng dữ liệu, cùng $\gamma$, chỉ đổi cách dựng $W$ (nguồn:
[results_knn.csv](results/tables/results_knn.csv); chẩn đoán đồ thị:
[knn_graph_diagnostics.csv](results/tables/knn_graph_diagnostics.csv)).
ARI / NMI trên synthetic, $\gamma=5$:

| Dataset | Spectral-RBF (đầy đủ) | Spectral-RBF-10NN |
| --- | ---: | ---: |
| Blobs | 1.000 / 1.000 | 1.000 / 1.000 |
| Moons | 0.987 / 0.971 | 1.000 / 1.000 |
| Circles | −0.003 / 0.001 | 1.000 / 1.000 |
| Anisotropic | 1.000 / 1.000 | 1.000 / 1.000 |

ARI / NMI trên Digits đầy đủ (1 797 mẫu, $k=10$):

| K-Means | DBSCAN | Spectral-RBF (đầy đủ) | Spectral-RBF-10NN |
| ---: | ---: | ---: | ---: |
| 0.534 / 0.671 | 0.001 / 0.022 | 0.462 / 0.570 | 0.696 / 0.798 |

![So sánh đồ thị đầy đủ và 10-NN trên synthetic](results/figures/experiments/synthetic_knn_comparison.png)

Với cấu hình chốt trước $m=10$, đồ thị 10-NN tách được Circles và cho ARI/NMI
cao nhất trên Digits đầy đủ, trong khi đồ thị đầy đủ vẫn thua K-Means trên
Digits. Đây là một cấu hình và một seed, chưa phải kết luận chung; chẩn đoán
đồ thị và nhận xét nằm trong [reports/report.md](reports/report.md).

## Cài đặt

Yêu cầu Python 3.12 trở lên. Từ thư mục gốc repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Trên Linux/macOS, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.
Package được cài ở chế độ editable nên script và notebook dùng trực tiếp code
trong `src/`.

## Tái lập kết quả

```powershell
# 1. Kiểm thử và ví dụ W, D, L
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\demo.py

# 2. Chạy 15 lượt thí nghiệm, ghi CSV và NPZ
.\.venv\Scripts\python.exe scripts\run_experiments.py

# 3. Vẽ hình từ CSV/NPZ đã lưu (không fit lại mô hình)
.\.venv\Scripts\python.exe scripts\generate_figures.py

# 4. Thí nghiệm bổ sung đồ thị 10-NN, rồi vẽ hình từ kết quả đã lưu
.\.venv\Scripts\python.exe scripts\run_knn_experiments.py
.\.venv\Scripts\python.exe scripts\generate_knn_figures.py

# 5. Chạy notebook minh họa
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\02_graph_to_embedding.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\demo.ipynb
```

Để mở notebook tương tác, chạy `.\.venv\Scripts\python.exe -m notebook` và chọn
kernel của `.venv`.

## Thí nghiệm MNIST

NJW với hai cách dựng đồ thị trên MNIST, so với K-means. Dữ liệu được chia
255, gộp khối 2×2 rồi giảm về 50 chiều bằng PCA. Kết quả với $k=10$
(ARI / NMI, nguồn
[results/mnist/tables/results.csv](results/mnist/tables/results.csv)):
trên 70 000 ảnh, K-means đạt 0.360 / 0.481, NJW với đồ thị 10-NN thưa đạt
0.668 / 0.788; trên tập con 5 000 ảnh, NJW với đồ thị đầy đủ chỉ đạt
0.374 / 0.481, so với 0.349 / 0.483 của K-means. Như vậy NJW với đồ thị cục bộ
vượt K-means, còn NJW với đồ thị đầy đủ thì không.
Mô tả đầy đủ (nguồn, tiền xử lý, chẩn đoán đồ thị, chi phí) nằm trong
[docs/mnist.md](docs/mnist.md); lý do chọn đồ thị $m$-NN với $m = 10$ và độ
nhạy theo $m$: [docs/mnist.md, mục 7](docs/mnist.md#7-vì-sao-dùng-đồ-thị-m-nn-và-chọn-m--10).
Tái lập:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe scripts\mnist\download_mnist.py
.\.venv\Scripts\python.exe scripts\mnist\preprocess_mnist.py
.\.venv\Scripts\python.exe scripts\mnist\run_mnist_experiments.py
.\.venv\Scripts\python.exe scripts\mnist\make_mnist_figures.py
.\.venv\Scripts\python.exe scripts\mnist\mnist_graph_analysis.py
```

## Quy ước đánh giá

- Ba mô hình nhận cùng dữ liệu đã chuẩn hóa và cùng thứ tự mẫu.
- Nhãn thật chỉ dùng sau khi phân cụm, để tính ARI/NMI và vẽ Ground Truth.
- Điểm noise của DBSCAN giữ nhãn $-1$ khi tính ARI/NMI; số cụm tìm được không
  tính noise.
- ID cụm có thể hoán đổi giữa các mô hình nên không so sánh trực tiếp mã nhãn.

## Cấu trúc thư mục

```text
src/spectral_clustering/
  datasets.py          # sinh dữ liệu synthetic
  preprocessing.py     # chuẩn hóa StandardScaler
  graphs.py            # khoảng cách, W, D, L, L_sym
  spectral.py          # Spectral Clustering (NJW) của nhóm, graph="full" | "knn"
  baselines.py         # K-Means, DBSCAN
  evaluation.py        # ARI, NMI
  visualization.py     # hàm vẽ 2D
  raw_digits.py        # đọc bitmap UCI 32x32, đếm khối 4x4
scripts/
  run_experiments.py   # chạy thí nghiệm synthetic + Digits
  generate_figures.py  # vẽ hình từ kết quả đã lưu
  run_knn_experiments.py   # thí nghiệm bổ sung đồ thị 10-NN
  generate_knn_figures.py  # vẽ hình thí nghiệm 10-NN từ kết quả đã lưu
  demo.py              # ví dụ W, D, L bốn đỉnh
  download_raw_digits.py       # tải bản thô UCI Digits, kiểm tra SHA256
  compare_raw_preprocessing.py # tái lập đếm khối 4x4, đối chiếu load_digits
notebooks/
  01_baselines.ipynb
  02_graph_to_embedding.ipynb
  demo.ipynb
tests/
  test_graphs.py       # W, D, L, khoảng cách, RBF, dữ liệu synthetic
  test_affinity.py     # RBF và Laplacian trên tam giác 3-4-5
  test_spectral.py     # L_sym và Spectral trên ví dụ nhỏ
  test_evaluation.py   # ARI, NMI
  test_knn_graph.py    # đồ thị m-NN và tùy chọn graph="knn"
  test_raw_digits.py   # parser bitmap thô và đếm khối 4x4
data/raw/optdigits/    # bản thô UCI Digits và SOURCE.md
docs/
  theory.md            # cơ sở lý thuyết và bảng ký hiệu
  methodology.md       # dữ liệu, cấu hình và quy trình thực nghiệm
results/
  tables/              # results_final.csv, results_knn.csv, knn_graph_diagnostics.csv,
                       # raw_preprocessing_summary.csv, raw_vs_processed_match.csv
  data/                # experiment_outputs.npz, knn_outputs.npz
  figures/             # hình kết quả
reports/
  report.md            # báo cáo và dàn ý trình bày
```

## Tài liệu tham khảo

- U. von Luxburg (2007). *A Tutorial on Spectral Clustering*. Statistics and
  Computing, 17, 395–416.
- A. Y. Ng, M. I. Jordan, Y. Weiss (2001). *On Spectral Clustering: Analysis
  and an Algorithm*. NIPS 14, 849–856.
- E. Alpaydin, C. Kaynak (1998). *Optical Recognition of Handwritten Digits*.
  UCI Machine Learning Repository.
