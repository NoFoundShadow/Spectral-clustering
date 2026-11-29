# Spectral Clustering — CS115

Đồ án môn **Toán cho Khoa học máy tính (CS115)**, Trường Đại học Công nghệ
Thông tin, ĐHQG-HCM.

Repo cài đặt thuật toán Spectral Clustering chuẩn hóa theo Ng–Jordan–Weiss
(đồ thị RBF, Laplacian chuẩn hóa đối xứng $L_{\mathrm{sym}}$, chuẩn hóa hàng
và K-Means) bằng NumPy, sau đó so sánh với K-Means và DBSCAN trên bốn tập dữ
liệu synthetic và một tập dữ liệu thực tế (Digits).

## Nội dung chính

- Cài đặt Spectral Clustering của nhóm trong
  `src/spectral_clustering/spectral.py`. Kết quả không dùng
  `sklearn.cluster.SpectralClustering`.
- Ví dụ tính tay $W$, $D$, $L$ có test đối chiếu và notebook minh họa từng bước
  $X \to W \to L_{\mathrm{sym}} \to U \to T \to$ nhãn.
- Thí nghiệm tái lập được: 5 dataset × 3 mô hình = 15 lượt chạy, đánh giá bằng
  ARI và NMI so với nhãn thật.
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

## Dữ liệu

| Dataset | Loại | Số quan sát $n$ | Số đặc trưng $p$ | Số lớp |
| --- | --- | ---: | ---: | ---: |
| Blobs | synthetic | 300 | 2 | 3 |
| Moons | synthetic | 300 | 2 | 2 |
| Circles | synthetic | 300 | 2 | 2 |
| Anisotropic | synthetic | 300 | 2 | 3 |
| Digits (500/1 797 mẫu) | thực tế, UCI Optical Recognition of Handwritten Digits | 500 | 64 | 10 |

Dữ liệu synthetic được sinh bằng scikit-learn với seed 42. Digits được nạp qua
`sklearn.datasets.load_digits`, sau đó lấy cố định 500 mẫu bằng
`numpy.random.default_rng(42)`. Phân bố lớp, cấu hình mô hình và dữ liệu dùng
trong kiểm thử được mô tả trong [docs/methodology.md](docs/methodology.md).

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

# 4. Chạy notebook minh họa
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\02_graph_to_embedding.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\demo.ipynb
```

Để mở notebook tương tác, chạy `.\.venv\Scripts\python.exe -m notebook` và chọn
kernel của `.venv`.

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
  spectral.py          # Spectral Clustering (NJW) của nhóm
  baselines.py         # K-Means, DBSCAN
  evaluation.py        # ARI, NMI
  visualization.py     # hàm vẽ 2D
scripts/
  run_experiments.py   # chạy thí nghiệm synthetic + Digits
  generate_figures.py  # vẽ hình từ kết quả đã lưu
  demo.py              # ví dụ W, D, L bốn đỉnh
notebooks/
  01_baselines.ipynb
  02_graph_to_embedding.ipynb
  demo.ipynb
tests/                 # kiểm thử pytest
docs/
  theory.md            # cơ sở lý thuyết và bảng ký hiệu
  methodology.md       # dữ liệu, cấu hình và quy trình thực nghiệm
results/
  tables/              # results_final.csv
  data/                # experiment_outputs.npz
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
