"""Đọc file IDX của MNIST và tiền xử lý cho phân cụm phổ.

Định dạng IDX (big-endian): 2 byte 0, 1 byte kiểu dữ liệu (0x08 = uint8),
1 byte số chiều d, rồi d số nguyên 4 byte là kích thước từng chiều, sau đó
là dữ liệu. Magic number: 2049 (nhãn, d = 1), 2051 (ảnh, d = 3).
"""

import gzip
import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
PCA_COMPONENTS = 50


def parse_idx(data: bytes, expected_magic: int | None = None) -> NDArray[np.uint8]:
    """Phân tích nội dung một file IDX kiểu uint8 (đã giải nén)."""
    if len(data) < 4:
        raise ValueError("IDX quá ngắn")
    magic = struct.unpack(">I", data[:4])[0]
    if expected_magic is not None and magic != expected_magic:
        raise ValueError(f"magic number {magic}, cần {expected_magic}")
    if data[0] != 0 or data[1] != 0:
        raise ValueError("hai byte đầu của IDX phải bằng 0")
    if data[2] != 0x08:
        raise ValueError(f"kiểu dữ liệu 0x{data[2]:02x} không phải uint8")
    ndim = data[3]
    header_end = 4 + 4 * ndim
    if len(data) < header_end:
        raise ValueError("IDX thiếu phần kích thước")
    shape = struct.unpack(f">{ndim}I", data[4:header_end])
    expected_size = int(np.prod(shape))
    if len(data) - header_end != expected_size:
        raise ValueError(
            f"IDX có {len(data) - header_end} byte dữ liệu, cần {expected_size}"
        )
    return np.frombuffer(data, dtype=np.uint8, offset=header_end).reshape(shape).copy()


def read_idx_gz(path: str | Path, expected_magic: int | None = None) -> NDArray[np.uint8]:
    with gzip.open(path, "rb") as f:
        return parse_idx(f.read(), expected_magic)


def load_mnist(raw_dir: str | Path) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Trả (ảnh 70000x28x28, nhãn 70000): train 60 000 rồi test 10 000."""
    raw_dir = Path(raw_dir)
    parts = []
    for split in ("train", "test"):
        images = read_idx_gz(raw_dir / FILES[f"{split}_images"], IMAGE_MAGIC)
        labels = read_idx_gz(raw_dir / FILES[f"{split}_labels"], LABEL_MAGIC)
        if images.ndim != 3 or labels.ndim != 1 or len(images) != len(labels):
            raise ValueError(f"{split}: số ảnh và số nhãn không khớp")
        parts.append((images, labels))
    images = np.concatenate([p[0] for p in parts])
    labels = np.concatenate([p[1] for p in parts])
    return images, labels


def pool2x2_mean(images: NDArray) -> NDArray[np.float32]:
    """Gộp khối 2x2 không chồng lấn, lấy trung bình: (n, h, w) -> (n, h/2, w/2)."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3:
        raise ValueError("images phải có shape (n, h, w)")
    n, h, w = images.shape
    if h % 2 or w % 2:
        raise ValueError("h và w phải chẵn")
    return images.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4), dtype=np.float32)


def preprocess(
    images: NDArray[np.uint8], n_components: int = PCA_COMPONENTS
) -> tuple[NDArray[np.float32], NDArray[np.float32], PCA]:
    """uint8 -> /255 -> gộp 2x2 -> PCA (svd_solver="full", không dùng nhãn).

    Trả (Z_pool phẳng n x 196, Z_pca n x n_components, mô hình PCA đã fit).
    """
    images = np.asarray(images)
    if images.dtype != np.uint8:
        raise ValueError("images phải có dtype uint8")
    X = images.astype(np.float32) / np.float32(255.0)
    Z_pool = pool2x2_mean(X).reshape(len(X), -1)
    pca = PCA(n_components=n_components, svd_solver="full")
    Z_pca = pca.fit_transform(Z_pool).astype(np.float32)
    return Z_pool, Z_pca, pca
