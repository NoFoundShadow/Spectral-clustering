"""Tải lại bộ UCI Optical Recognition of Handwritten Digits (id 80) và kiểm tra SHA256.

Nguồn: file zip chính thức của UCI. Các file .Z (Unix compress) được giải nén
bằng ``gzip -d -k`` (có sẵn trong Git Bash) hoặc 7-Zip nếu không có gzip.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "data" / "raw" / "optdigits"
URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
ZIP_SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"

# File trong zip
ARCHIVE_SHA256 = {
    "optdigits-orig.cv.Z": "54cd619b6a18333416b6e02c21732882e88ea48e3e6d73b6a3f9f4a7564cbff6",
    "optdigits-orig.names": "f59c1a0f3f65e3a121e793a00ff6cdd86d47941719103e03a171f9dbf545311e",
    "optdigits-orig.tra.Z": "8e0688376b62133bf1db0e93e83570d5a81131a29674accd5e9975220bdebbc6",
    "optdigits-orig.wdep.Z": "a00344425906c79e59b9903a738249863805da67cfeeb27b3a2f4125e7c4926f",
    "optdigits-orig.windep.Z": "2f247a4358d6af91988699a23cd452c8d688d94e6cd0b9d993eb34bba898a8ed",
    "optdigits.names": "3e82f7202d72a2b7dbdbc324c8c90fe8853164f5d6ab978a071357ad3de89f02",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "readme.txt": "ae8652d5c2d1e1f5bf41b958c483234559985a7fc7949cebeb67b67e0be2e25e",
}

# File sau khi giải nén .Z
DECOMPRESSED_SHA256 = {
    "optdigits-orig.cv": "686f79818680b16b5f5618e5f9e3dc792adfe7eb7c1d4ca7efa5d2c29aae3b28",
    "optdigits-orig.tra": "b0649058daf39b41da11827b6f9d784333e85e7362539fe7afd26fef517b4a3f",
    "optdigits-orig.wdep": "c2fb3a4024490dc12f07eea2ee4b51c39110ad16c1f908e616ba5c7adce1239c",
    "optdigits-orig.windep": "084b7b5b20a4580fea9e778178c84b93f48d42a9b33671589475d3d430a226fd",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise SystemExit(f"SHA256 sai cho {path.name}: {actual} (cần {expected})")
    print(f"OK  {path.name}  {actual}")


def decompress_z(path: Path) -> None:
    out = path.with_suffix("")
    if shutil.which("gzip"):
        subprocess.run(["gzip", "-d", "-k", "-f", str(path)], check=True)
    elif shutil.which("7z"):
        subprocess.run(["7z", "e", "-y", f"-o{path.parent}", str(path)], check=True)
    else:
        raise SystemExit("Cần gzip (Git Bash) hoặc 7-Zip để giải nén file .Z")
    if not out.exists():
        raise SystemExit(f"Giải nén {path.name} thất bại")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument(
        "--verify-only", action="store_true",
        help="chỉ kiểm tra SHA256 các file đã có, không tải",
    )
    args = parser.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        zip_path = out_dir / "_download.zip"
        print(f"Tải {URL}")
        urllib.request.urlretrieve(URL, zip_path)
        try:
            check(zip_path, ZIP_SHA256)
            with zipfile.ZipFile(zip_path) as archive:
                for name in ARCHIVE_SHA256:
                    (out_dir / name).write_bytes(archive.read(name))
        finally:
            zip_path.unlink(missing_ok=True)
        for name in ARCHIVE_SHA256:
            if name.endswith(".Z"):
                decompress_z(out_dir / name)

    for name, digest in {**ARCHIVE_SHA256, **DECOMPRESSED_SHA256}.items():
        path = out_dir / name
        if not path.exists():
            sys.exit(f"Thiếu {path}")
        check(path, digest)


if __name__ == "__main__":
    main()
