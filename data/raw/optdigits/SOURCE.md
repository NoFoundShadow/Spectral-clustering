# Nguồn dữ liệu: UCI Optical Recognition of Handwritten Digits (id 80)

- Trang dataset: https://archive.ics.uci.edu/dataset/80
- URL đã tải (file zip chính thức của UCI):
  https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip
- Ngày tải: 2026-11-30
- File zip: 591 292 byte, SHA256
  `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`
  (không lưu trong repo; chỉ lưu các file bên trong).

## Danh sách file

| File | Kích thước (byte) | SHA256 | Có trong git |
| --- | ---: | --- | --- |
| `optdigits-orig.tra.Z` | 145 435 | `8e0688376b62133bf1db0e93e83570d5a81131a29674accd5e9975220bdebbc6` | có |
| `optdigits-orig.cv.Z` | 72 777 | `54cd619b6a18333416b6e02c21732882e88ea48e3e6d73b6a3f9f4a7564cbff6` | có |
| `optdigits-orig.wdep.Z` | 72 629 | `a00344425906c79e59b9903a738249863805da67cfeeb27b3a2f4125e7c4926f` | có |
| `optdigits-orig.windep.Z` | 135 091 | `2f247a4358d6af91988699a23cd452c8d688d94e6cd0b9d993eb34bba898a8ed` | có |
| `optdigits-orig.names` | 2 388 | `f59c1a0f3f65e3a121e793a00ff6cdd86d47941719103e03a171f9dbf545311e` | có |
| `optdigits.names` | 2 439 | `3e82f7202d72a2b7dbdbc324c8c90fe8853164f5d6ab978a071357ad3de89f02` | có |
| `optdigits.tra` | 563 639 | `e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd` | có |
| `optdigits.tes` | 264 712 | `6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8` | có |
| `readme.txt` | 296 | `ae8652d5c2d1e1f5bf41b958c483234559985a7fc7949cebeb67b67e0be2e25e` | có |
| `optdigits-orig.tra` | 2 048 418 | `b0649058daf39b41da11827b6f9d784333e85e7362539fe7afd26fef517b4a3f` | không (giải nén) |
| `optdigits-orig.cv` | 1 002 146 | `686f79818680b16b5f5618e5f9e3dc792adfe7eb7c1d4ca7efa5d2c29aae3b28` | không (giải nén) |
| `optdigits-orig.wdep` | 998 974 | `c2fb3a4024490dc12f07eea2ee4b51c39110ad16c1f908e616ba5c7adce1239c` | không (giải nén) |
| `optdigits-orig.windep` | 1 903 350 | `084b7b5b20a4580fea9e778178c84b93f48d42a9b33671589475d3d430a226fd` | không (giải nén) |

Các file trong zip (1 259 406 byte) được commit. Bốn file orig đã giải nén
tổng cộng 5 952 888 byte nên được bỏ qua trong `.gitignore`; chúng được tạo
lại từ file `.Z` và kiểm tra bằng SHA256 ở trên.

## Giải nén

Các file `.Z` dùng định dạng Unix `compress` (LZW). Lệnh đã dùng (gzip 1.14
trong Git Bash):

```bash
cd data/raw/optdigits
for f in *.Z; do gzip -d -k "$f"; done
```

Hoặc tải lại và kiểm tra toàn bộ:

```powershell
.\.venv\Scripts\python.exe scripts\download_raw_digits.py
.\.venv\Scripts\python.exe scripts\download_raw_digits.py --verify-only
```

## Giấy phép và trích dẫn

Giấy phép: Creative Commons Attribution 4.0 International (CC BY 4.0).

> Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten
> Digits [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C50P49
