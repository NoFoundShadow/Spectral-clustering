# Nguồn dữ liệu: MNIST (bốn file IDX gốc)

- Tải bằng `scripts/mnist/download_mnist.py` ngày 2026-11-30.
- Nguồn (a) http://yann.lecun.com/exdb/mnist/ : thư mục hiện trống, cả bốn file
  trả HTTP 404 (hoặc hết thời gian chờ); không dùng được.
- Nguồn (b) đã dùng: https://storage.googleapis.com/cvdf-datasets/mnist/
  (bản sao CVDF). Không cần nguồn (c) OpenML.
- File không được commit (`.gitignore`); chạy lại script để tải và kiểm tra.

| File | Kích thước (byte) | SHA256 |
| --- | ---: | --- |
| `train-images-idx3-ubyte.gz` | 9 912 422 | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
| `train-labels-idx1-ubyte.gz` | 28 881 | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |
| `t10k-images-idx3-ubyte.gz` | 1 648 877 | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
| `t10k-labels-idx1-ubyte.gz` | 4 542 | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |

## Giấy phép

Chưa xác minh. Cả hai trang nguồn đã truy cập (thư mục LeCun và bucket CVDF)
không ghi giấy phép; trang OpenML không kết nối được vào ngày tải. Không ghi
giấy phép cụ thể ở đây cho đến khi kiểm tra được trên trang nguồn.

## Trích dẫn

Y. LeCun, C. Cortes, C. J. C. Burges. *The MNIST database of handwritten
digits*. http://yann.lecun.com/exdb/mnist/
