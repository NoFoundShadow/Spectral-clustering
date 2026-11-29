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

## 5. Phạm vi đối chiếu thư viện

`sklearn.cluster.SpectralClustering` chỉ là tài liệu tham khảo về cách thư
viện hiện thực thuật toán. Nó không được chạy như một model thứ tư và không
thuộc bảng kết quả chính. Nhãn Spectral trong báo cáo luôn đến từ
`src/spectral_clustering/spectral.py`.
