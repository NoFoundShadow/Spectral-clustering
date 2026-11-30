# Báo cáo: Spectral Clustering

## 1. Bài toán và động lực

Phân cụm tìm cấu trúc nhóm trong dữ liệu khi không dùng nhãn để huấn luyện.
K-Means nhanh và dễ hiểu nhưng phân chia theo khoảng cách đến centroid nên có
thể cắt ngang cụm cong. DBSCAN mô hình hóa mật độ, tìm được cụm phi tuyến và
noise nhưng nhạy với $\varepsilon$ và $\mathrm{MinPts}$. Spectral Clustering biểu diễn dữ liệu
thành đồ thị tương đồng, dùng vector riêng để tạo không gian mới rồi mới chạy
K-Means.

Mục tiêu của nhóm là cài đặt pipeline Spectral-RBF normalized và so sánh công
bằng ba phương pháp trên bốn tập synthetic cùng một thí nghiệm Digits. Một
thí nghiệm bổ sung chỉ đổi cách dựng $W$ sang đồ thị $m$-NN. Nhãn thật chỉ
dùng sau khi phân cụm để tính ARI/NMI.

## 2. Ý tưởng toán học và thuật toán

Bảng ký hiệu đầy đủ nằm ở [docs/theory.md](../docs/theory.md#0-ký-hiệu).

Với dữ liệu đã chuẩn hóa, trọng số RBF là

$$
w_{ij}=\exp\left(-\frac{\lVert x_i-x_j\rVert^2}{2\sigma^2}\right)
=\exp\left(-\gamma\lVert x_i-x_j\rVert^2\right),\quad
w_{ii}=0,
$$

với $\gamma=1/(2\sigma^2)$. Từ $d_i=\sum_j w_{ij}$ và
$D=\operatorname{diag}(d_1,\ldots,d_n)$, nhóm dùng

$$
L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2}.
$$

Các bước chính:

1. lấy $k$ vector riêng ứng với $k$ trị riêng nhỏ nhất của
   $L_{\mathrm{sym}}$, kể cả vector ứng với trị riêng 0;
2. ghép thành $U=[u_1,\ldots,u_k]\in\mathbb{R}^{n\times k}$;
3. chuẩn hóa từng hàng của $U$ thành $T$;
4. chạy K-Means (`n_init=10`) trên các hàng của $T$.

Code báo lỗi nếu đồ thị có đỉnh bậc 0 hoặc embedding có hàng norm bằng 0.
Không cộng epsilon, không đổi gamma ngầm và không dùng SpectralClustering của
scikit-learn thay bản nhóm.

Ngoài đồ thị đầy đủ, code có tùy chọn đồ thị $m$-NN: giữ $w_{ij}$ khi
$j\in N_m(i)$ hoặc $i\in N_m(j)$ (quy tắc OR), các cạnh khác bằng 0, với
$N_m(i)$ là $m$ điểm gần $x_i$ nhất. Các bước 1–4 ở trên không đổi; định
nghĩa đầy đủ nằm ở [docs/theory.md](../docs/theory.md#2-từ-khoảng-cách-đến-đồ-thị-rbf).

![Pipeline normalized Spectral](../results/figures/spectral/pipeline.png)

Ô giữa vẽ $T$, tức $U$ sau chuẩn hóa hàng. Ở ví dụ Moons 40 điểm,
$W,D,L_{\mathrm{sym}}$ đều có shape $40\times40$, còn $U,T$ có shape
$40\times2$.

## 3. Ví dụ $W,D,L$ bốn đỉnh

Với các cạnh
$(0,1,5),(1,3,2),(2,3,9),(0,3,3)$ và thứ tự đỉnh $0,1,2,3$:

$$
W=\begin{bmatrix}
0&5&0&3\\
5&0&0&2\\
0&0&0&9\\
3&2&9&0
\end{bmatrix},
\qquad
D=\operatorname{diag}(8,7,9,14),
$$

$$
L=D-W=
\begin{bmatrix}
8&-5&0&-3\\
-5&7&0&-2\\
0&0&9&-9\\
-3&-2&-9&14
\end{bmatrix}.
$$

Tổng mỗi hàng của $L$ bằng 0. Không suy rộng tính chất này cho
$L_{\mathrm{sym}}$.

## 4. Thiết kế thực nghiệm

### Synthetic

- Blobs, Moons, Circles, Anisotropic; mỗi tập 300 mẫu, data seed 42.
- $k=(3,2,2,3)$.
- K-Means: `random_state=42`, `n_init=10`.
- DBSCAN: `eps=0.25` cho Blobs/Moons/Anisotropic, `eps=0.40` cho
  Circles, `min_samples=5`. Đây là cấu hình minh họa đã khảo sát ở baseline.
- Spectral-RBF: $\gamma=5.0$ (tức $\sigma=1/\sqrt{10}\approx0.316$),
  `seed=42` cho cả bốn tập; không chọn lại $\gamma$ theo ARI/NMI.

### Digits

Nhóm lấy 500 chỉ số không hoàn lại bằng `default_rng(42)`, sắp xếp chỉ số
tăng dần rồi chuẩn hóa 64 đặc trưng. Cùng tập con và thứ tự được dùng cho ba
mô hình. $k=10$ được đặt theo số lớp benchmark; $y$ không đi vào
$X,W$ hay quá trình huấn luyện.

- K-Means: $k=10$, seed 42, `n_init=10`.
- Spectral-RBF:
  $\gamma=1/\operatorname{median}_{i<j}\lVert x_i-x_j\rVert^2 =0.0102127734$.
- DBSCAN: `min_samples=5`,
  $\varepsilon=7.0509607942$, là phân vị 90% của khoảng cách đến láng
  giềng thứ 5.

Các quy tắc tham số Digits được chốt trước khi xem ARI/NMI. Không có sweep lớn
hay đổi cấu hình để làm điểm đẹp hơn.

## 5. Kết quả

Bảng nguồn đầy đủ là
[results_final.csv](../results/tables/results_final.csv). ARI/NMI của DBSCAN
được tính trên toàn bộ mẫu, giữ noise $-1$; số cụm tìm được không tính
noise.

### Synthetic

| Dataset | Model | Số cụm | Noise | ARI | NMI |
| --- | --- | ---: | ---: | ---: | ---: |
| Blobs | K-Means | 3 | 0.0% | 1.000 | 1.000 |
| Blobs | DBSCAN | 3 | 0.3% | 0.995 | 0.992 |
| Blobs | Spectral-RBF | 3 | 0.0% | 1.000 | 1.000 |
| Moons | K-Means | 2 | 0.0% | 0.470 | 0.374 |
| Moons | DBSCAN | 2 | 0.0% | 1.000 | 1.000 |
| Moons | Spectral-RBF | 2 | 0.0% | 0.987 | 0.971 |
| Circles | K-Means | 2 | 0.0% | -0.003 | 0.000 |
| Circles | DBSCAN | 2 | 0.0% | 1.000 | 1.000 |
| Circles | Spectral-RBF | 2 | 0.0% | -0.003 | 0.001 |
| Anisotropic | K-Means | 3 | 0.0% | 1.000 | 1.000 |
| Anisotropic | DBSCAN | 3 | 0.0% | 1.000 | 1.000 |
| Anisotropic | Spectral-RBF | 3 | 0.0% | 1.000 | 1.000 |

![So sánh synthetic](../results/figures/experiments/synthetic_comparison.png)

Nhận xét:

- Blobs và Anisotropic trong cấu hình sinh hiện tại được cả ba phương pháp
  tách gần như hoàn hảo.
- Moons cho thấy giới hạn của biên centroid: K-Means chỉ đạt ARI 0.470, trong
  khi Spectral-RBF đạt 0.987 và DBSCAN đạt 1.000.
- Circles là phản ví dụ quan trọng: `gamma=5.0` chung không tạo embedding
  phù hợp, nên Spectral gần mức ngẫu nhiên giống K-Means; DBSCAN với cấu hình
  baseline đạt 1.000. Kết quả này được giữ nguyên, không sweep gamma sau khi
  xem điểm.
- Vì ID cụm tùy ý, màu chỉ có ý nghĩa trong từng ô; không gọi một điểm là sai
  chỉ vì số nhãn khác Ground Truth.

### Digits

| Model | Số cụm | Noise | ARI | NMI |
| --- | ---: | ---: | ---: | ---: |
| K-Means | 10 | 0.0% | 0.551 | 0.691 |
| DBSCAN | 1 | 4.8% | 0.001 | 0.016 |
| Spectral-RBF | 10 | 0.0% | 0.525 | 0.637 |

![Digits ARI/NMI](../results/figures/experiments/digits_metrics.png)

K-Means nhỉnh hơn Spectral-RBF trên tập con Digits này. DBSCAN gom phần lớn
điểm thành một cụm chính và đánh dấu 4.8% noise, nên ARI/NMI gần 0. Đây là kết
quả đúng của quy tắc k-distance đã chốt; nhóm không bê `eps` synthetic sang
và cũng không thay `eps` sau khi xem điểm.

### Thí nghiệm bổ sung: đồ thị $m$-NN

Thí nghiệm này chỉ thay cách dựng $W$ bằng đồ thị 10-NN đối xứng (quy tắc
OR, giữ trọng số RBF cùng $\gamma$); NJW giữ nguyên. Cấu hình $m=10$ được
chốt trước, không thử $m$ khác và không chọn lại $\gamma$ hay
$\varepsilon$. Bảng nguồn:
[results_knn.csv](../results/tables/results_knn.csv); cấu hình chi tiết ở
[docs/methodology.md](../docs/methodology.md), mục 6.

Synthetic (cùng `X_scaled`, $k$ và $\gamma=5.0$ như bảng chính):

| Dataset | Model | Số cụm | Noise | ARI | NMI |
| --- | --- | ---: | ---: | ---: | ---: |
| Blobs | Spectral-RBF-10NN | 3 | 0.0% | 1.000 | 1.000 |
| Moons | Spectral-RBF-10NN | 2 | 0.0% | 1.000 | 1.000 |
| Circles | Spectral-RBF-10NN | 2 | 0.0% | 1.000 | 1.000 |
| Anisotropic | Spectral-RBF-10NN | 3 | 0.0% | 1.000 | 1.000 |

![NJW đầy đủ và 10-NN trên synthetic](../results/figures/experiments/synthetic_knn_comparison.png)

Digits đầy đủ $n=1797$ ($k=10$, $\gamma=0.0103337939$,
$\varepsilon=5.9122723923$, $\mathrm{MinPts}=5$):

| Model | Số cụm | Noise | ARI | NMI |
| --- | ---: | ---: | ---: | ---: |
| K-Means | 10 | 0.0% | 0.534 | 0.671 |
| DBSCAN | 2 | 4.5% | 0.001 | 0.022 |
| Spectral-RBF | 10 | 0.0% | 0.462 | 0.570 |
| Spectral-RBF-10NN | 10 | 0.0% | 0.696 | 0.798 |

![Digits 1797 ARI/NMI](../results/figures/experiments/digits_full_metrics.png)

Chẩn đoán đồ thị trên Digits đầy đủ
([knn_graph_diagnostics.csv](../results/tables/knn_graph_diagnostics.csv);
nhãn thật chỉ dùng sau khi phân cụm):

| Chỉ số | Giá trị |
| --- | ---: |
| Tỉ lệ tổng trọng số trên cạnh khác lớp, $W$ đầy đủ | 85.6% |
| Tỉ lệ tổng trọng số trên cạnh khác lớp, $W$ 10-NN | 6.4% |
| Trung vị $w_{ij}$ ngoài đường chéo, $W$ đầy đủ | 0.368 |
| Số cạnh của $W$ 10-NN | 12618 |

Nhận xét:

- Trên Circles, cùng $\gamma=5.0$ nhưng đồ thị 10-NN cho ARI 1.000, trong khi
  đồ thị đầy đủ chỉ đạt -0.003. Moons tăng từ 0.987 lên 1.000; Blobs và
  Anisotropic giữ 1.000. Đây là một cấu hình duy nhất, một seed; kết quả cho
  thấy cách dựng $W$ ảnh hưởng mạnh, chưa đủ để kết luận 10-NN luôn tốt hơn.
- Trên Digits đầy đủ, Spectral-RBF-10NN có ARI/NMI cao nhất trong bốn mô hình
  (0.696/0.798), còn Spectral-RBF đầy đủ thấp hơn K-Means (0.462/0.570 so với
  0.534/0.671). DBSCAN tìm 2 cụm với 4.5% noise, ARI/NMI gần 0.
- Chẩn đoán phù hợp với khác biệt trên: vì $\gamma$ bằng nghịch đảo trung vị
  bình phương khoảng cách, trung vị $w_{ij}$ của $W$ đầy đủ đúng bằng
  $e^{-1}\approx0.368$; 85.6% tổng trọng số nằm trên cặp khác lớp, gần tỉ lệ
  cặp khác lớp trong dữ liệu (90.0%, tính từ số mẫu mỗi lớp). Với 10-NN, chỉ
  6.4% tổng trọng số còn nằm trên cạnh khác lớp, trên 12618 cạnh. Đây là mô
  tả đồ thị, không phải chứng minh quan hệ nhân quả.
- Số liệu Digits đầy đủ không so trực tiếp với bảng Digits 500 ở trên vì khác
  tập mẫu, khác $\gamma$ và $\varepsilon$.

## 6. Trả lời câu hỏi trọng tâm

- **Dùng để giải bài toán gì?** Phân cụm dữ liệu chưa có nhãn huấn luyện, đặc
  biệt khi cấu trúc nhóm được mô tả tốt bằng quan hệ tương đồng.
- **Vì sao Spectral có thể có lợi thế?** Embedding vector riêng có thể biến
  quan hệ kết nối phi tuyến thành cấu trúc dễ tách bởi K-Means, như kết quả
  Moons.
- **Phù hợp cấu trúc nào?** Cụm cong, manifold, hoặc nhóm được xác định bởi
  liên kết lân cận hơn là một centroid duy nhất.
- **Khi nào mô hình khác tốt hơn?** K-Means phù hợp dữ liệu gần hình cầu và
  cần tốc độ/độ đơn giản; DBSCAN phù hợp cụm theo mật độ, không biết trước số
  cụm và cần phát hiện noise. Circles và Digits trong thí nghiệm chính cho
  thấy Spectral không mặc nhiên thắng; thí nghiệm bổ sung cho thấy kết quả
  còn phụ thuộc mạnh vào cách dựng $W$.

## 7. Giới hạn

- Affinity RBF dày cần $O(n^2)$ bộ nhớ; eigendecomposition trở nên đắt khi
  $n$ lớn.
- Spectral phụ thuộc $\gamma$, cách xây graph và $k$.
- DBSCAN phụ thuộc $\varepsilon$, $\mathrm{MinPts}$ (`min_samples`) và giả định mật độ.
- Kết quả báo cáo dùng một seed và không phải benchmark tốc độ hay sweep lớn.
- Digits chỉ dùng 500/1797 mẫu để giới hạn chi phí; kết luận không đại diện
  cho mọi cách lấy mẫu hoặc cấu hình. Thí nghiệm bổ sung chạy đủ 1797 mẫu
  nhưng chỉ với một giá trị $m=10$ và một seed.

## 8. Dàn ý trình bày

1. Bài toán phân cụm và giới hạn của centroid.
2. Chuyển dữ liệu thành graph: $W,D,L,L_{\mathrm{sym}}$.
3. Tính tay ví dụ bốn đỉnh.
4. Pipeline $X\rightarrow W\rightarrow L_{\mathrm{sym}}\rightarrow U\rightarrow T\rightarrow$ K-Means.
5. Hình so sánh bốn synthetic.
6. Digits và lý do giảm còn 500 mẫu.
7. Khi Spectral tốt, khi không tốt, chi phí và độ nhạy tham số.
8. Thí nghiệm bổ sung: đồ thị 10-NN trên synthetic và Digits đầy đủ.

Demo ngắn nên chạy `notebooks/demo.ipynb`; quy trình đầy đủ và lệnh tái lập
nằm trong [README](../README.md).
