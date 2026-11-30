# Phương pháp thực nghiệm

## 1. Nguyên tắc chung

Thí nghiệm chính so sánh K-Means, DBSCAN và bản Spectral-RBF của nhóm. Mỗi
dataset được sinh hoặc lấy mẫu đúng một lần, chuẩn hóa đúng một lần bằng
`StandardScaler`, rồi ba mô hình nhận cùng `X_scaled` và cùng thứ tự mẫu.
Nhãn thật $y$ chỉ dùng để tính ARI/NMI và vẽ Ground Truth.

Các chỉ số không so trực tiếp mã nhãn cụm vì ID cụm có thể hoán đổi:

- ARI: Adjusted Rand Index;
- NMI: Normalized Mutual Information.

ARI/NMI của DBSCAN được tính trên toàn bộ mẫu, giữ nguyên noise $-1$.
`n_clusters_found` không tính nhãn noise. Kết quả chính có đúng 15 dòng tại
`results/tables/results_final.csv`; dữ liệu đã chuẩn hóa, nhãn và chỉ số
Digits nằm trong `results/data/experiment_outputs.npz`. Thí nghiệm bổ sung
với đồ thị $m$-NN (mục 6) ghi vào các file riêng và không ghi đè hai file này.

## 2. Dữ liệu và số quan sát

Ký hiệu theo [theory.md](theory.md#0-ký-hiệu): $n$ là số quan sát, $p$ là số
đặc trưng. Số liệu dưới đây được kiểm tra trực tiếp trên
`results/data/experiment_outputs.npz` và `results/data/knn_outputs.npz`
(mảng `*_X_scaled` và `*_y`).

| Dataset | Loại | Nguồn | $n$ | $p$ | Số giá trị $n\times p$ | Số lớp | Số mẫu mỗi lớp |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Blobs | synthetic | `make_blobs` | 300 | 2 | 600 | 3 | 100 / 100 / 100 |
| Moons | synthetic | `make_moons` | 300 | 2 | 600 | 2 | 150 / 150 |
| Circles | synthetic | `make_circles` | 300 | 2 | 600 | 2 | 150 / 150 |
| Anisotropic | synthetic | `make_blobs` + biến đổi tuyến tính | 300 | 2 | 600 | 3 | 100 / 100 / 100 |
| Digits (tập con) | thực tế | UCI Optical Recognition of Handwritten Digits | 500 | 64 | 32 000 | 10 | 46 / 45 / 47 / 49 / 40 / 54 / 59 / 62 / 52 / 46 |
| Digits đầy đủ (`digits_full`) | thực tế | UCI Optical Recognition of Handwritten Digits | 1 797 | 64 | 115 008 | 10 | 178 / 182 / 177 / 183 / 181 / 182 / 181 / 179 / 174 / 180 |

Ghi chú:

- Digits đầy đủ gồm 1 797 ảnh chữ số viết tay $8\times8$ (64 đặc trưng, giá
  trị nguyên 0–16), 10 lớp với 174–183 mẫu mỗi lớp, do 13 người viết. Đây
  là bản sao tập test của bộ UCI do E. Alpaydin tạo năm 1998, được nạp qua
  `sklearn.datasets.load_digits`. Bản bitmap thô $32\times32$ của UCI được lưu
  trong `data/raw/optdigits/` chỉ để đối chiếu tiền xử lý (mục 9), không dùng
  trong thí nghiệm phân cụm. Thí nghiệm chính dùng tập con 500/1 797 mẫu (27,8%); thí
  nghiệm bổ sung ở mục 6 (`digits_full`) dùng đủ 1 797 mẫu theo thứ tự gốc.
- Số mẫu mỗi lớp của Digits liệt kê theo thứ tự chữ số 0 đến 9; tập con
  không được lấy mẫu phân tầng nên các lớp không bằng nhau.
- Trong tập con Digits có 5 đặc trưng hằng (cột 0, 24, 32, 39, 56); Digits
  đầy đủ có 3 đặc trưng hằng (cột 0, 32, 39). `StandardScaler` giữ các cột
  này bằng 0 sau chuẩn hóa.
- Mọi $X$ đều được chuẩn hóa về trung bình 0, độ lệch chuẩn 1 trước khi dựng
  đồ thị, nên $\sigma$ và $\gamma$ được hiểu trên thang đo đã chuẩn hóa.

## 3. Synthetic

Bốn dataset dùng `make_synthetic(name, n_samples=300, seed=42)`:

| Dataset | Số cụm $k$ | Tham số sinh riêng |
| --- | ---: | --- |
| Blobs | 3 | `centers=3`, `cluster_std=1.0` |
| Moons | 2 | `noise=0.05` |
| Circles | 2 | `factor=0.5`, `noise=0.05` |
| Anisotropic | 3 | biến đổi `[[0.6,-0.6],[-0.4,0.8]]` |

Cấu hình mô hình:

- K-Means: $k$ như bảng, `random_state=42`, `n_init=10`.
- DBSCAN: $\mathrm{MinPts}=5$ (`min_samples=5`); $\varepsilon=0.25$
  (`eps`) cho Blobs, Moons và Anisotropic; $\varepsilon=0.40$ cho Circles.
- Spectral-RBF: $k$ như bảng, $\gamma=5.0$ (tức
  $\sigma=1/\sqrt{10}\approx0.316$), `seed=42`,
  normalized Laplacian và K-Means `n_init=10` trên embedding đã chuẩn hóa
  hàng.

Cấu hình DBSCAN là cấu hình minh họa đã được nhóm khảo sát ở baseline, không
được trình bày như một đánh giá độc lập chưa từng xem dữ liệu. Repo chưa có
cấu hình Spectral chính thức trước lượt chạy cuối, nên nhóm dùng một giá trị
chung $\gamma=5.0$ như đã chốt trước khi xem ARI/NMI; không chọn lại gamma
theo kết quả và không chỉ báo lượt thắng.

## 4. Digits

Nguồn dữ liệu là `sklearn.datasets.load_digits` (64 đặc trưng cường độ
pixel). Để giới hạn chi phí eigendecomposition:

1. khởi tạo `numpy.random.default_rng(42)`;
2. chọn không hoàn lại 500 chỉ số, không dùng nhãn để chọn;
3. sắp xếp các chỉ số tăng dần để giữ thứ tự gốc trong tập con;
4. chuẩn hóa 64 đặc trưng một lần bằng `StandardScaler`.

Các chỉ số mẫu được lưu trong NPZ. Nhóm đặt $k=10$ cho K-Means và Spectral
theo số lớp benchmark Digits; đây là thông tin nhãn được dùng để đặt trước số
cụm, không phải đầu vào huấn luyện.

Tham số được xác định trước khi tính ARI/NMI:

- K-Means: `n_clusters=10`, `random_state=42`, `n_init=10`.
- Spectral-RBF: $\gamma=1/\operatorname{median}_{i<j} \lVert x_i-x_j\rVert^2=0.01021277340775214$, `n_clusters=10`.
- DBSCAN: $\mathrm{MinPts}=5$; $\varepsilon=7.050960794155199$, là phân vị
  90% của khoảng cách đến láng giềng thứ 5 trên `X_scaled`.

Không sweep lớn và không đổi cấu hình sau khi xem điểm. DBSCAN tìm một cụm
chính và 4.8% noise; kết quả yếu này được giữ nguyên trong bảng chính.

## 5. Pipeline chạy và lưu kết quả

Từ thư mục gốc repo:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py
.\.venv\Scripts\python.exe scripts\generate_figures.py
```

`run_experiments.py` fit mô hình và ghi CSV/NPZ. `generate_figures.py`
chỉ đọc hai artifact này nên việc chỉnh bố cục ảnh không chạy lại clustering.
Hình synthetic giữ cùng tọa độ và thứ tự mẫu trong mỗi hàng. PCA không được
dùng để huấn luyện hay thay kết quả thí nghiệm.

Notebook pipeline và demo được kiểm tra từ kernel sạch:

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\02_graph_to_embedding.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\demo.ipynb
```

## 6. Thí nghiệm bổ sung: đồ thị m-NN

Thí nghiệm này chỉ đổi cách dựng $W$ sang đồ thị $m$-NN đối xứng (quy tắc
OR, giữ trọng số RBF; xem [theory.md](theory.md#2-từ-khoảng-cách-đến-đồ-thị-rbf)).
Thuật toán NJW ($L_{\mathrm{sym}}\rightarrow U\rightarrow T\rightarrow$
K-Means) không đổi. Cấu hình được chốt trước khi chạy:

- $m=10$ cho mọi dataset; không thử giá trị $m$ khác, không dò tham số và
  không chọn lại $\gamma$ hay $\varepsilon$ sau khi xem ARI/NMI.
- Synthetic: đúng dữ liệu, thứ tự mẫu và `X_scaled` của thí nghiệm chính
  (script kiểm tra trùng với `experiment_outputs.npz`), $k=(3,2,2,3)$,
  $\gamma=5.0$, `seed=42`; chỉ chạy thêm Spectral-RBF-10NN.
- Digits đầy đủ (`digits_full`): toàn bộ $n=1797$ mẫu của `load_digits`,
  không lấy mẫu con, giữ thứ tự gốc, chuẩn hóa bằng `StandardScaler`,
  $k=10$.
- $\gamma=1/\operatorname{median}_{i<j}\lVert x_i-x_j\rVert^2=0.010333793853706821$,
  tính trên 1 797 mẫu.
- DBSCAN: $\mathrm{MinPts}=5$; $\varepsilon=5.912272392286759$, là phân vị 90%
  của khoảng cách đến láng giềng thứ 5, cùng quy tắc ở mục 4 nhưng tính lại
  trên 1 797 mẫu.
- Bốn mô hình trên Digits đầy đủ: K-Means (`n_init=10`, `random_state=42`),
  DBSCAN, Spectral-RBF (đồ thị đầy đủ) và Spectral-RBF-10NN.

Chẩn đoán đồ thị trong `results/tables/knn_graph_diagnostics.csv` dùng nhãn
thật $y$ **sau** khi phân cụm, chỉ để phân tích:

- tỉ lệ $\sum_{y_i\ne y_j}w_{ij}/\sum_{i,j}w_{ij}$, tức phần tổng trọng số của
  $W$ nằm trên cạnh nối hai lớp khác nhau, cho $W$ đầy đủ và $W$ 10-NN;
- trung vị các $w_{ij}$ với $i\ne j$ của $W$ đầy đủ;
- số cạnh của $W$ 10-NN.

```powershell
.\.venv\Scripts\python.exe scripts\run_knn_experiments.py
.\.venv\Scripts\python.exe scripts\generate_knn_figures.py
```

Script ghi `results/tables/results_knn.csv`,
`results/tables/knn_graph_diagnostics.csv` và `results/data/knn_outputs.npz`.
Hình được vẽ từ các file này, không fit lại mô hình.

## 7. Phạm vi đối chiếu thư viện

`sklearn.cluster.SpectralClustering` chỉ là tài liệu tham khảo về cách thư
viện hiện thực thuật toán. Nó không được chạy như một model thứ tư và không
thuộc bảng kết quả chính. Nhãn Spectral trong báo cáo luôn đến từ
`src/spectral_clustering/spectral.py`.

## 8. Dữ liệu dùng trong kiểm thử

`pytest` không đọc file dữ liệu ngoài. Các test tự tạo dữ liệu nhỏ có đáp án
tính tay, cùng một lần sinh lại dữ liệu synthetic:

| File test | Dữ liệu | Số quan sát / đỉnh | Kiểm tra |
| --- | --- | ---: | --- |
| `test_graphs.py` | đồ thị 4 đỉnh, cạnh $(0,1,5),(1,3,2),(2,3,9),(0,3,3)$ | 4 đỉnh, 4 cạnh | $W$, $D$, $L$ khớp tính tay |
| `test_graphs.py` | điểm $(0,0)$, $(0.3,0.4)$ | 2 | khoảng cách và RBF |
| `test_graphs.py` | điểm $(0,0)$, $(3,0)$, $(0,4)$ | 3 | đối xứng, $w_{ii}=0$, $L\mathbf{1}=\mathbf{0}$ |
| `test_graphs.py` | 4 bộ synthetic, seed 42 | $4\times300$ | sinh lại trùng khớp, đúng shape và số lớp |
| `test_affinity.py` | tam giác $(0,0)$, $(3,0)$, $(0,4)$ | 3 | khoảng cách 3–4–5, RBF, $L$; từ chối $\gamma$ không hợp lệ |
| `test_spectral.py` | điểm 1 chiều $0,\,0.1,\,5,\,5.1$ | 4 | Spectral tách hai cặp |
| `test_spectral.py` | $W$ 3 đỉnh dạng đường; $W$ có đỉnh bậc 0 | 3 | $L_{\mathrm{sym}}$ và trị riêng $0,1,2$; báo lỗi bậc 0 |
| `test_evaluation.py` | nhãn $(0,0,1,1)$ và $(1,1,0,0)$ | 4 | ARI = NMI = 1 khi chỉ đổi tên cụm |
| `test_knn_graph.py` | điểm 1 chiều $0,\,1,\,3,\,6$, $m=1$, $\gamma=0.1$ | 4 | tập cạnh theo quy tắc OR và trọng số khớp tính tay |
| `test_knn_graph.py` | Moons, seed 0, $m=5$ | 60 | $W$ đối xứng, không âm, $w_{ii}=0$, mỗi hàng có ít nhất $m$ phần tử dương |
| `test_knn_graph.py` | 4 điểm 1 chiều | 4 | từ chối $m\in\{0,4\}$, $m$ không nguyên; từ chối $\gamma$ bằng 0, âm, vô cùng, NaN |
| `test_knn_graph.py` | điểm 1 chiều $0,\,0.1,\,5,\,5.1$, $m=1$ | 4 | Spectral với `graph="knn"` tách hai cặp |
| `test_knn_graph.py` | 8 điểm 2 chiều cố định, $k=3$ | 8 | `graph="full"` mặc định cho đúng nhãn như trước khi thêm tùy chọn; từ chối `graph` lạ |
| `test_knn_graph.py` | Circles, seed 42, đã chuẩn hóa, $m=10$ | 300 | mọi $d_i>0$ |
| `test_raw_digits.py` | bitmap $8\times8$ dựng tay; bitmap $32\times32$ toàn 0 / toàn 1 | 1 | đếm khối $4\times4$ khớp tính tay (16, 1, 0, 3), toàn 1 → 16, toàn 0 → 0; từ chối kích thước không chia hết cho 4 và giá trị khác 0/1 |
| `test_raw_digits.py` | chuỗi file orig mẫu, bitmap $8\times8$ ngẫu nhiên seed 0; một dòng `optdigits.tes` | 2 / 1 | parse đúng bitmap và nhãn; báo lỗi khi `ndigit` sai, dòng bitmap hỏng, nhãn không hợp lệ, dòng không đủ 65 trường |

## 9. Dữ liệu thô và tái lập tiền xử lý

Nguồn: file zip chính thức của UCI (dataset id 80, CC BY 4.0, Alpaydin &
Kaynak 1998, DOI 10.24432/C50P49), lưu tại `data/raw/optdigits/`; URL, ngày
tải và SHA256 từng file ghi trong
[SOURCE.md](../data/raw/optdigits/SOURCE.md).

Theo `optdigits-orig.names`, mỗi file `optdigits-orig.*` có header 21 dòng
(tiêu đề và các dòng `key = value` như `entwidth = 32`, `entheight = 32`,
`ndigit`), sau đó mỗi ảnh gồm 32 dòng, mỗi dòng 32 ký tự `0`/`1`, và một dòng
nhãn 0–9. Bốn file theo nhóm người viết:

| File | Nhóm | $n$ |
| --- | --- | ---: |
| `optdigits-orig.tra` | Training | 1 934 |
| `optdigits-orig.cv` | Validation | 946 |
| `optdigits-orig.wdep` | Writer-dependent | 943 |
| `optdigits-orig.windep` | Writer-independent (13 người viết khác) | 1 797 |

Các giai đoạn (`results/tables/raw_preprocessing_summary.csv`):

1. Bitmap nhị phân $32\times32$, $p=1024$. Với `windep`: tỉ lệ pixel bằng 0
   là 0,6947; 176 pixel luôn bằng 0; không có ảnh trùng lặp, giá trị thiếu
   hay giá trị ngoài $\{0,1\}$.
2. Chia bitmap thành $8\times8$ khối $4\times4$ không chồng nhau và đếm pixel
   bật (`block_count`): $p=64$, giá trị nguyên 0–16. Với `windep`: 3 đặc
   trưng hằng (luôn bằng 0), tỉ lệ giá trị 0 là 0,4893, không có ảnh trùng.
3. `StandardScaler` trên 1 797 ảnh của `load_digits` như pipeline phân cụm:
   miền giá trị $[-3{,}0126;\,42{,}3792]$, 3 cột hằng thành cột 0.

Kết quả đối chiếu theo nội dung (vector 64 chiều + nhãn,
`results/tables/raw_vs_processed_match.csv`):

- `block_count(windep)` khớp 1 797/1 797 ảnh với `optdigits.tes` và với
  `load_digits()`, là song ánh và trùng cả thứ tự; độ lệch lớn nhất 0.
- `tra`, `cv`, `wdep` nối theo thứ tự đó (3 823 ảnh) khớp 3 823/3 823 với
  `optdigits.tra`, cùng thứ tự.
- Không ảnh nào của `windep` xuất hiện trong `optdigits.tra` và ngược lại.

Vậy 1 797 ảnh Digits dùng trong repo chính là tập writer-independent
`optdigits-orig.windep` sau bước đếm khối $4\times4$ của tác giả.

```powershell
.\.venv\Scripts\python.exe scripts\download_raw_digits.py
.\.venv\Scripts\python.exe scripts\compare_raw_preprocessing.py
```
