# CS115 — Spectral Clustering

Dự án cài đặt Spectral Clustering dùng đồ thị RBF (đầy đủ hoặc m-NN) và
symmetric normalized Laplacian, sau đó so sánh với K-Means và DBSCAN trên
Blobs, Moons, Circles, Anisotropic Blobs và tập Digits.

Thuật toán Spectral chính là code của nhóm trong
`src/spectral_clustering/spectral.py`; dự án không dùng
`sklearn.cluster.SpectralClustering` thay cho bản cài đặt này.

## Kết quả chính

- Bảng 15 lượt chạy:
  [results_final.csv](results/tables/results_final.csv)
- Mảng đã chuẩn hóa, nhãn và chỉ số mẫu:
  [experiment_outputs.npz](results/data/experiment_outputs.npz)
- So sánh 4 synthetic:
  [synthetic_comparison.png](results/figures/experiments/synthetic_comparison.png)
- ARI/NMI trên Digits:
  [digits_metrics.png](results/figures/experiments/digits_metrics.png)
- Pipeline normalized Spectral:
  [pipeline.png](results/figures/spectral/pipeline.png)
- Thí nghiệm bổ sung đồ thị 10-NN (synthetic + Digits đủ 1797 mẫu):
  [results_knn.csv](results/tables/results_knn.csv),
  [knn_graph_diagnostics.csv](results/tables/knn_graph_diagnostics.csv),
  [knn_outputs.npz](results/data/knn_outputs.npz)
- So sánh NJW đầy đủ và 10-NN trên synthetic:
  [synthetic_knn_comparison.png](results/figures/experiments/synthetic_knn_comparison.png)
- ARI/NMI trên Digits 1797:
  [digits_full_metrics.png](results/figures/experiments/digits_full_metrics.png)
- Báo cáo:
  [reports/report.md](reports/report.md)

![So sánh synthetic](results/figures/experiments/synthetic_comparison.png)

## Chuẩn bị môi trường

Repo đã được kiểm tra với Python 3.12.10 trên Windows. Từ thư mục gốc:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Không cần hard-code đường dẫn máy cá nhân. Package được cài editable nên script
và notebook dùng trực tiếp code trong `src/`.

## Chạy lại

Thứ tự đầy đủ:

```powershell
# 1. Kiểm tra code
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\demo.py

# 2. Fit 15 lượt chạy và ghi CSV/NPZ
.\.venv\Scripts\python.exe scripts\run_experiments.py

# 3. Vẽ từ CSV/NPZ đã lưu, không fit lại clustering
.\.venv\Scripts\python.exe scripts\generate_figures.py

# 4. Thí nghiệm bổ sung đồ thị 10-NN (m=10 chốt trước), rồi vẽ hình
.\.venv\Scripts\python.exe scripts\run_knn_experiments.py
.\.venv\Scripts\python.exe scripts\generate_knn_figures.py

# 5. Chạy sạch notebook minh họa và demo
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\02_graph_to_embedding.ipynb
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks\demo.ipynb
```

Nếu muốn mở notebook tương tác:

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Sau đó chọn kernel của `.venv` và chạy từ thư mục gốc repo hoặc
`notebooks/`.

## Cấu trúc đang dùng

```text
src/spectral_clustering/
  datasets.py          # synthetic datasets
  preprocessing.py     # StandardScaler
  graphs.py            # khoảng cách, W, D, L, L_sym
  spectral.py          # Spectral-RBF của nhóm (graph="full" hoặc "knn")
  baselines.py         # K-Means, DBSCAN
  evaluation.py        # ARI, NMI
  visualization.py     # hàm vẽ 2D
scripts/
  run_experiments.py   # chạy synthetic + Digits
  generate_figures.py  # vẽ lại từ artifact đã lưu
  run_knn_experiments.py   # thí nghiệm bổ sung đồ thị 10-NN
  generate_knn_figures.py  # vẽ hình thí nghiệm 10-NN từ artifact đã lưu
  demo.py              # ví dụ W, D, L bốn đỉnh
notebooks/
  01_baselines.ipynb
  02_graph_to_embedding.ipynb
  demo.ipynb
docs/
  theory.md
  methodology.md
results/
  data/
  tables/
  figures/
reports/
  report.md
```

## Quy ước đánh giá

Ba mô hình nhận cùng dữ liệu đã chuẩn hóa và cùng thứ tự mẫu. Nhãn thật chỉ
dùng sau khi phân cụm để tính ARI/NMI và làm Ground Truth. Noise DBSCAN giữ
nhãn \(-1\) khi đánh giá. Không so trực tiếp mã nhãn cụm giữa các mô hình vì
ID cụm có thể hoán đổi.

Chi tiết toán học, cấu hình và nhận xét dựa trên kết quả thật nằm trong
[docs/theory.md](docs/theory.md),
[docs/methodology.md](docs/methodology.md) và
[reports/report.md](reports/report.md).
