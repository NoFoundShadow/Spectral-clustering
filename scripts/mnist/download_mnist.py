"""Tải bốn file IDX gốc của MNIST và kiểm tra SHA256.

Thứ tự nguồn: (a) trang của Yann LeCun, (b) bản sao CVDF trên Google Cloud
Storage. Nếu cả hai lỗi, script dừng; dùng ``--openml`` để chuyển sang (c)
OpenML ``mnist_784`` (ghi lại thành file IDX .gz cùng định dạng).
"""

import argparse
import gzip
import hashlib
import struct
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "data" / "raw" / "mnist"
MIRRORS = [
    "http://yann.lecun.com/exdb/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]

# SHA256 của file .gz (bản CVDF, tải ngày 2026-11-30)
SHA256 = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(name: str, out: Path) -> str:
    for base in MIRRORS:
        url = base + name
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
        except Exception as exc:  # noqa: BLE001 - thử nguồn kế tiếp
            print(f"lỗi {url}: {exc}")
            continue
        out.write_bytes(data)
        return url
    raise RuntimeError(f"không tải được {name} từ nguồn (a), (b)")


def write_from_openml(out_dir: Path) -> None:
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
    X = X.astype("uint8").reshape(-1, 28, 28)
    y = y.astype("uint8")
    parts = {"train": slice(0, 60000), "t10k": slice(60000, 70000)}
    for prefix, part in parts.items():
        images, labels = X[part], y[part]
        with gzip.open(out_dir / f"{prefix}-images-idx3-ubyte.gz", "wb") as f:
            f.write(struct.pack(">IIII", 2051, len(images), 28, 28) + images.tobytes())
        with gzip.open(out_dir / f"{prefix}-labels-idx1-ubyte.gz", "wb") as f:
            f.write(struct.pack(">II", 2049, len(labels)) + labels.tobytes())
    print("đã ghi file IDX từ OpenML (SHA256 sẽ khác bản gốc)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--openml", action="store_true", help="dùng nguồn (c) OpenML")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.openml:
        write_from_openml(args.out_dir)
        return

    for name, expected in SHA256.items():
        path = args.out_dir / name
        if path.exists() and sha256(path) == expected:
            print(f"OK  {name} (đã có)")
            continue
        url = download(name, path)
        actual = sha256(path)
        if actual != expected:
            sys.exit(f"SHA256 sai cho {name}: {actual} (cần {expected})")
        print(f"OK  {name}  {path.stat().st_size} byte  từ {url}")


if __name__ == "__main__":
    main()
