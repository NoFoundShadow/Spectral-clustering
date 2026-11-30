# Cơ sở lý thuyết Spectral Clustering

## 1. Bài toán phân cụm

Phân cụm là bài toán chia các mẫu chưa có nhãn huấn luyện thành các nhóm sao
cho các điểm trong cùng nhóm giống nhau hơn các điểm ở nhóm khác. Trong đồ án
này, nhãn thật chỉ được dùng sau khi phân cụm để tính ARI/NMI và vẽ ô
Ground Truth; nhãn không đi vào đặc trưng, ma trận tương đồng hay quá trình
huấn luyện.

K-Means biểu diễn mỗi cụm bằng một tâm và tối thiểu hóa

$$
J = \sum_{i=1}^{n}\left\lVert x_i-\mu_{c_i}\right\rVert^2.
$$

Ranh giới giữa hai tâm K-Means là một siêu phẳng. Vì vậy, phương pháp có thể
cắt ngang các cấu trúc cong. DBSCAN có thể tìm cụm theo mật độ và đánh dấu
noise, nhưng phụ thuộc mạnh vào \(\varepsilon\), `min_samples` và gặp khó
khi mật độ thay đổi nhiều.

Spectral Clustering thay đổi góc nhìn: các điểm là đỉnh của một đồ thị, còn độ
tương đồng là trọng số cạnh. Các vector riêng của Laplacian tạo một embedding
nơi quan hệ kết nối có thể dễ tách hơn bằng K-Means. Đây là lý do phương pháp
có thể có lợi thế với cấu trúc cong hoặc phi tuyến; nó không bảo đảm luôn tốt
hơn K-Means hay DBSCAN.

## 2. Từ khoảng cách đến đồ thị RBF

Với hai điểm \(x_i,x_j\), nhóm dùng affinity RBF

$$
W_{ij} = \exp\left(-\gamma\lVert x_i-x_j\rVert^2\right),\qquad i\ne j,
$$

và đặt \(W_{ii}=0\) để không có self-loop. Khi đó \(W\) đối xứng, không âm và
có đường chéo bằng 0.

Ví dụ với \(\gamma=0.5\):

| Bình phương khoảng cách \(\lVert x_i-x_j\rVert^2\) | Trọng số \(\exp(-0.5\,\lVert x_i-x_j\rVert^2)\) |
| ---: | ---: |
| 0 | 1.0000 |
| 1 | 0.6065 |
| 2 | 0.3679 |
| 4 | 0.1353 |
| 6 | 0.0498 |

\(\gamma\) lớn làm trọng số giảm nhanh và chỉ giữ liên hệ mạnh giữa các điểm
rất gần. \(\gamma\) nhỏ làm đồ thị dày hơn vì các điểm xa vẫn có trọng số đáng
kể. RBF chỉ xây dựng quan hệ tương đồng; nó chưa trực tiếp tạo nhãn cụm.

**Đồ thị \(m\)-NN.** Ngoài đồ thị RBF đầy đủ, code có thêm một cách dựng
\(W\) thưa hơn. Gọi \(N_m(i)\) là tập \(m\) điểm gần \(x_i\) nhất theo
khoảng cách Euclid, không tính chính \(i\). Cạnh \(ij\) được giữ theo quy tắc
OR:

$$
W_{ij}=
\begin{cases}
\exp\left(-\gamma\lVert x_i-x_j\rVert^2\right), & j\in N_m(i)\ \text{hoặc}\ i\in N_m(j),\\
0, & \text{ngược lại},
\end{cases}
\qquad W_{ii}=0.
$$

Quy tắc OR làm \(W\) đối xứng và mỗi đỉnh có ít nhất \(m\) cạnh dương. Trọng
số trên cạnh được giữ trùng với đồ thị RBF đầy đủ cùng \(\gamma\); chỉ các
cạnh ngoài lân cận bị đặt về 0. Đây chỉ là cách dựng \(W\): các bước
\(D\), \(L_{\mathrm{sym}}\), \(U\), chuẩn hóa hàng và K-Means với \(k\) cụm
ở mục 4 giữ nguyên (`graph="knn"` trong `spectral_clustering`).

Ma trận bậc và Laplacian cơ bản là

$$
D = \operatorname{diag}\left(\sum_j W_{ij}\right),\qquad L=D-W.
$$

Vì \(D_{ii}\) là tổng hàng \(i\) của \(W\), \(L\mathbf{1}=\mathbf{0}\), hay
tổng mỗi hàng của \(L\) bằng 0.

## 3. Ví dụ đồ thị bốn đỉnh

Đồ thị vô hướng có thứ tự đỉnh \(0,1,2,3\) và các cạnh:

| Cạnh | Trọng số |
| --- | ---: |
| \((0,1)\) | 5 |
| \((1,3)\) | 2 |
| \((2,3)\) | 9 |
| \((0,3)\) | 3 |

Theo đúng thứ tự hàng/cột trên:

$$
W=\begin{bmatrix}
0&5&0&3\\
5&0&0&2\\
0&0&0&9\\
3&2&9&0
\end{bmatrix}.
$$

Bậc từng đỉnh:

- \(D_{00}=5+3=8\)
- \(D_{11}=5+2=7\)
- \(D_{22}=9\)
- \(D_{33}=3+2+9=14\)

$$
D=\begin{bmatrix}
8&0&0&0\\
0&7&0&0\\
0&0&9&0\\
0&0&0&14
\end{bmatrix},
\qquad
L=D-W=
\begin{bmatrix}
8&-5&0&-3\\
-5&7&0&-2\\
0&0&9&-9\\
-3&-2&-9&14
\end{bmatrix}.
$$

Các ma trận này khớp với `scripts/demo.py` và
`test_four_node_graph_matches_hand_calculation`.

## 4. Pipeline normalized Spectral

Thuật toán chính của nhóm:

1. Chuẩn hóa \(X\in\mathbb{R}^{n\times d}\).
2. Dựng \(W\in\mathbb{R}^{n\times n}\) bằng RBF, đường chéo bằng 0.
3. Tính \(D=\operatorname{diag}(W\mathbf{1})\).
4. Tính

   $$
   L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2}\in\mathbb{R}^{n\times n}.
   $$

5. Dùng `numpy.linalg.eigh` và lấy \(k\) vector riêng ứng với \(k\) trị
   riêng nhỏ nhất, kể cả vector ứng với trị riêng 0. Ghép thành
   \(U\in\mathbb{R}^{n\times k}\).
6. Chuẩn hóa từng hàng:

   $$
   T_{ij}=\frac{U_{ij}}{\sqrt{\sum_{\ell=1}^{k}U_{i\ell}^{2}}}.
   $$

7. Chạy K-Means trên \(n\) hàng của \(T\) để lấy nhãn cuối.

Code báo lỗi rõ nếu có đỉnh bậc 0 hoặc một hàng embedding có norm bằng 0;
không tự cộng epsilon để che lỗi. Khác với \(L=D-W\), tổng hàng của
\(L_{\mathrm{sym}}\) nói chung **không** bằng 0.

Minh họa 40 điểm Moons nằm trong
`notebooks/02_graph_to_embedding.ipynb` và
`results/figures/spectral/pipeline.png`. Ô embedding vẽ \(T\), tức \(U\) sau
khi chuẩn hóa từng hàng.

## 5. Khi nào dùng và giới hạn

Spectral Clustering đáng cân nhắc khi quan hệ lân cận hoặc kết nối mô tả cụm
tốt hơn khoảng cách đến centroid, ví dụ Moons, Circles hoặc dữ liệu có cấu
trúc manifold. Tuy nhiên:

- kết quả phụ thuộc cách xây graph và \(\gamma\);
- vẫn phải chọn \(k\);
- ma trận affinity dày tốn \(O(n^2)\) bộ nhớ, còn phân rã trị riêng có thể
  tốn gần \(O(n^3)\) thời gian;
- cấu hình không phù hợp có thể cho kết quả rất kém, như
  \(\gamma=5.0\) trên Circles trong thí nghiệm chính;
- DBSCAN có thể tốt hơn khi cụm được xác định rõ bởi mật độ và cần phát hiện
  noise; K-Means thường đơn giản, nhanh và mạnh trên cụm gần hình cầu.

Do đó, lựa chọn mô hình phải dựa trên cấu trúc dữ liệu, yêu cầu bài toán và
kết quả đánh giá thực tế, không dựa vào giả định Spectral luôn thắng.
