"""Đọc bộ UCI Optical Recognition of Handwritten Digits (bản thô 32x32 và bản 8x8).

Định dạng file ``optdigits-orig.*`` theo ``optdigits-orig.names`` và phần
header của từng file: vài dòng tiêu đề tự do, các dòng ``key = value``
(``entwidth``, ``entheight``, ``ndigit``, ...), sau đó mỗi ảnh gồm
``entheight`` dòng, mỗi dòng ``entwidth`` ký tự '0'/'1', và một dòng nhãn
chứa chữ số 0..9.
"""

import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_HEADER_KV = re.compile(r"^\s*(\w+)\s*=\s*(\S+)\s*$")
_BITMAP_ROW = re.compile(r"^[01]+$")


def _read_lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="ascii").splitlines()


def parse_orig_lines(
    lines: list[str], source: str = "<string>"
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Phân tích nội dung một file orig đã tách dòng."""
    header: dict[str, str] = {}
    start = None
    for idx, line in enumerate(lines):
        if _BITMAP_ROW.match(line):
            start = idx
            break
        match = _HEADER_KV.match(line)
        if match:
            header[match.group(1)] = match.group(2)
    if start is None:
        raise ValueError(f"{source}: không tìm thấy dòng bitmap nào")
    for key in ("entwidth", "entheight", "ndigit"):
        if key not in header:
            raise ValueError(f"{source}: header thiếu khóa {key!r}")
    try:
        width = int(header["entwidth"])
        height = int(header["entheight"])
        n_declared = int(header["ndigit"])
    except ValueError as exc:
        raise ValueError(f"{source}: giá trị header không phải số nguyên") from exc

    body = lines[start:]
    while body and body[-1].strip() == "":
        body.pop()
    record = height + 1
    if len(body) % record != 0:
        raise ValueError(
            f"{source}: {len(body)} dòng dữ liệu không chia hết cho {record} "
            f"({height} dòng bitmap + 1 dòng nhãn)"
        )
    n_images = len(body) // record
    if n_images != n_declared:
        raise ValueError(
            f"{source}: header khai báo ndigit={n_declared} nhưng đọc được {n_images} ảnh"
        )

    bitmaps = np.empty((n_images, height, width), dtype=np.uint8)
    labels = np.empty(n_images, dtype=np.int64)
    for i in range(n_images):
        base = start + i * record
        for r in range(height):
            row = body[i * record + r]
            if len(row) != width or not _BITMAP_ROW.match(row):
                raise ValueError(
                    f"{source}: dòng {base + r + 1} không phải {width} ký tự '0'/'1': {row!r}"
                )
            bitmaps[i, r] = np.frombuffer(row.encode("ascii"), dtype=np.uint8) - ord("0")
        label_line = body[i * record + height].strip()
        if not re.fullmatch(r"[0-9]", label_line):
            raise ValueError(
                f"{source}: dòng {base + height + 1} không phải nhãn 0..9: {label_line!r}"
            )
        labels[i] = int(label_line)
    return bitmaps, labels


def parse_orig(path: str | Path) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Đọc file ``optdigits-orig.*`` -> (bitmap (N, 32, 32) uint8, nhãn (N,))."""
    return parse_orig_lines(_read_lines(path), source=str(path))


def block_count(bitmaps: NDArray, block: int = 4) -> NDArray[np.int64]:
    """Đếm số pixel bật trong từng khối ``block x block`` không chồng nhau.

    Với bitmap 32x32 và ``block=4`` cho ma trận 8x8, mỗi phần tử trong 0..16.
    """
    arr = np.asarray(bitmaps)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"bitmaps phải có shape (N, H, W), nhận {arr.shape}")
    n, height, width = arr.shape
    if block <= 0 or height % block or width % block:
        raise ValueError(
            f"kích thước {height}x{width} không chia hết cho khối {block}"
        )
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("bitmap phải là nhị phân 0/1")
    blocks = arr.astype(np.int64).reshape(n, height // block, block, width // block, block)
    return blocks.sum(axis=(2, 4))


def parse_processed(path: str | Path) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Đọc ``optdigits.tra``/``optdigits.tes`` -> (X (N, 64), y (N,))."""
    rows = [line for line in _read_lines(path) if line.strip()]
    data = np.empty((len(rows), 65), dtype=np.int64)
    for i, line in enumerate(rows):
        fields = line.split(",")
        if len(fields) != 65:
            raise ValueError(f"{path}: dòng {i + 1} có {len(fields)} trường, cần 65")
        try:
            data[i] = [int(v) for v in fields]
        except ValueError as exc:
            raise ValueError(f"{path}: dòng {i + 1} có giá trị không phải số nguyên") from exc
    X, y = data[:, :64], data[:, 64]
    if X.min() < 0 or X.max() > 16 or y.min() < 0 or y.max() > 9:
        raise ValueError(f"{path}: giá trị ngoài miền 0..16 hoặc nhãn ngoài 0..9")
    return X, y
