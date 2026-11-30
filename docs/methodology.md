# Phương pháp thực nghiệm

## 1. Nguyên tắc chung

Thí nghiệm chính so sánh K-Means, DBSCAN và bản Spectral-RBF của nhóm. Mỗi
dataset được sinh hoặc lấy mẫu đúng một lần, chuẩn hóa đúng một lần bằng
`StandardScaler`, rồi ba mô hình nhận cùng `X_scaled` và cùng thứ tự mẫu.
Nhãn thật \(y\) chỉ dùng để tính ARI/NMI và vẽ Ground Truth.

Các chỉ số không so trực tiếp mã nhãn cụm vì ID cụm có thể hoán đổi:

- ARI: Adjusted Rand Index;
- NMI: Normalized Mutual Information.

ARI/NMI của DBSCAN được tính trên toàn bộ mẫu, giữ nguyên noise \(-1\).
`n_clusters_found` không tính nhãn noise. Kết quả chính có đúng 15 dòng tại
`results/tables/results_final.csv`; dữ liệu đã chuẩn hóa, nhãn và chỉ số
Digits nằm trong `results/data/experiment_outputs.npz`.

## 2. Synthetic

Bốn dataset dùng `make_synthetic(name, n_samples=300, seed=42)`:

| Dataset | Số cụm \(k\) | Tham số sinh riêng |
| --- | ---: | --- |
| Blobs | 3 | `centers=3`, `cluster_std=1.0` |
| Moons | 2 | `noise=0.05` |
| Circles | 2 | `factor=0.5`, `noise=0.05` |
| Anisotropic | 3 | biến đổi `[[0.6,-0.6],[-0.4,0.8]]` |

Cấu hình mô hình:

- K-Means: \(k\) như bảng, `random_state=42`, `n_init=10`.
- DBSCAN: `min_samples=5`; `eps=0.25` cho Blobs, Moons và
  Anisotropic; `eps=0.40` cho Circles.
- Spectral-RBF: \(k\) như bảng, `gamma=5.0`, `seed=42`,
  normalized Laplacian và K-Means `n_init=10` trên embedding đã chuẩn hóa
  hàng.

Cấu hình DBSCAN là cấu hình minh họa đã được nhóm khảo sát ở baseline, không
được trình bày như một đánh giá độc lập chưa từng xem dữ liệu. Repo chưa có
cấu hình Spectral chính thức trước lượt chạy cuối, nên nhóm dùng một giá trị
chung `gamma=5.0` như đã chốt trước khi xem ARI/NMI; không chọn lại gamma
theo kết quả và không chỉ báo lượt thắng.

## 3. Digits

Nguồn dữ liệu là `sklearn.datasets.load_digits` (64 đặc trưng cường độ
pixel). Để giới hạn chi phí eigendecomposition:

1. khởi tạo `numpy.random.default_rng(42)`;
2. chọn không hoàn lại 500 chỉ số, không dùng nhãn để chọn;
3. sắp xếp các chỉ số tăng dần để giữ thứ tự gốc trong tập con;
4. chuẩn hóa 64 đặc trưng một lần bằng `StandardScaler`.

Các chỉ số mẫu được lưu trong NPZ. Nhóm đặt \(k=10\) cho K-Means và Spectral
theo số lớp benchmark Digits; đây là thông tin nhãn được dùng để đặt trước số
cụm, không phải đầu vào huấn luyện.

Tham số được xác định trước khi tính ARI/NMI:

- K-Means: `n_clusters=10`, `random_state=42`, `n_init=10`.
- Spectral-RBF: \(\gamma=1/\operatorname{median}_{i<j}
  \lVert x_i-x_j\rVert^2=0.01021277340775214\), `n_clusters=10`.
- DBSCAN: `min_samples=5`; \(\varepsilon=7.050960794155199\), là phân vị
  90% của khoảng cách đến láng giềng thứ 5 trên `X_scaled`.

Không sweep lớn và không đổi cấu hình sau khi xem điểm. DBSCAN tìm một cụm
chính và 4.8% noise; kết quả yếu này được giữ nguyên trong bảng chính.

## 4. Pipeline chạy và lưu kết quả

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

## 5. Thí nghiệm bổ sung: đồ thị m-NN

Thí nghiệm này chỉ đổi cách dựng \(W\) sang đồ thị \(m\)-NN đối xứng (quy tắc
OR, giữ trọng số RBF; xem `docs/theory.md`). Thuật toán NJW
(\(L_{\mathrm{sym}}\rightarrow U\rightarrow\) chuẩn hóa hàng
\(\rightarrow\) K-Means) không đổi. Cấu hình được chốt trước khi chạy:

- \(m=10\) cho mọi dataset; không thử giá trị \(m\) khác, không dò tham số.
- Synthetic: đúng dữ liệu, thứ tự mẫu và `X_scaled` của thí nghiệm chính
  (script kiểm tra trùng với `experiment_outputs.npz`), \(k=(3,2,2,3)\),
  `gamma=5.0`, `seed=42`; chỉ chạy thêm Spectral-RBF-10NN.
- Digits đầy đủ (`dataset=digits_full`): toàn bộ 1797 mẫu của `load_digits`,
  không lấy mẫu con, giữ thứ tự gốc, chuẩn hóa bằng `StandardScaler`,
  \(k=10\). \(\gamma=1/\operatorname{median}_{i<j}\lVert x_i-x_j\rVert^2
  =0.010333793853706821\); DBSCAN `min_samples=5`,
  \(\varepsilon=5.912272392286759\) (phân vị 90% khoảng cách đến láng giềng
  thứ 5, cùng quy tắc ở mục 3, tính lại trên 1797 mẫu). Bốn mô hình:
  K-Means (`n_init=10`, `random_state=42`), DBSCAN, Spectral-RBF đầy đủ và
  Spectral-RBF-10NN.

Bảng dữ liệu Digits:

| Dataset | \(n\) | \(p\) | \(n\times p\) | Số lớp | Số mẫu mỗi lớp (0→9) |
| --- | ---: | ---: | ---: | ---: | --- |
| Digits 500 (thí nghiệm chính) | 500 | 64 | 32000 | 10 | 46, 45, 47, 49, 40, 54, 59, 62, 52, 46 |
| Digits 1797 (bổ sung) | 1797 | 64 | 115008 | 10 | 178, 182, 177, 183, 181, 182, 181, 179, 174, 180 |

Chẩn đoán đồ thị trong `results/tables/knn_graph_diagnostics.csv` dùng nhãn
thật **sau** khi phân cụm, chỉ để phân tích: tỉ lệ tổng trọng số \(W\) nằm
trên cạnh nối hai lớp khác nhau (cho \(W\) đầy đủ và \(W\) 10-NN), trung vị
trọng số ngoài đường chéo của \(W\) đầy đủ và số cạnh của \(W\) 10-NN.

```powershell
.\.venv\Scripts\python.exe scripts\run_knn_experiments.py
.\.venv\Scripts\python.exe scripts\generate_knn_figures.py
```

Script mới ghi `results/tables/results_knn.csv`,
`results/tables/knn_graph_diagnostics.csv` và
`results/data/knn_outputs.npz`; không ghi đè bảng 15 dòng, NPZ hay hình của
thí nghiệm chính.

## 6. Phạm vi đối chiếu thư viện

`sklearn.cluster.SpectralClustering` chỉ là tài liệu tham khảo về cách thư
viện hiện thực thuật toán. Nó không được chạy như một model thứ tư và không
thuộc bảng kết quả chính. Nhãn Spectral trong báo cáo luôn đến từ
`src/spectral_clustering/spectral.py`.
