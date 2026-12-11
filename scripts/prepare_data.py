#!/usr/bin/env python3
"""Chuẩn bị bộ dữ liệu TrashNet cho đề tài phân loại rác trên SageMaker.

- Đọc file dataset-resized.zip của TrashNet (https://github.com/garythung/trashnet, MIT License).
- Giữ 5 lớp: glass, paper, cardboard, plastic, metal (bỏ lớp trash vì chỉ có 137 ảnh).
- Mỗi lớp lấy ngẫu nhiên PER_CLASS ảnh (mặc định 400), chia train/val/test theo 70/15/15.
- Chép ảnh ra OUT_DIR/{train,val,test}/{lớp}/ và ghi file split.csv (split,class,filename).
- Dùng seed cố định để lần chạy nào cũng cho ra đúng cùng một cách chia.

Chỉ dùng thư viện chuẩn của Python, chạy được ngay trên AWS CloudShell.

"""
import argparse
import csv
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

CLASSES = ["glass", "paper", "cardboard", "plastic", "metal"]
SPLITS = ["train", "val", "test"]
ZIP_URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"


def parse_args():
    p = argparse.ArgumentParser(description="Lọc và chia bộ dữ liệu TrashNet")
    p.add_argument("--zip", default="dataset-resized.zip", help="Đường dẫn tới dataset-resized.zip (chưa có thì tự tải)")
    p.add_argument("--out", default="trashnet-5cls", help="Thư mục đầu ra")
    p.add_argument("--per-class", type=int, default=400, help="Số ảnh lấy mỗi lớp")
    p.add_argument("--train", type=float, default=0.70, help="Tỉ lệ tập train")
    p.add_argument("--val", type=float, default=0.15, help="Tỉ lệ tập validation")
    p.add_argument("--seed", type=int, default=42, help="Seed để chia lặp lại được")
    return p.parse_args()


def list_images(zf):
    """Trả về {lớp: [đường dẫn trong zip]} cho các file .jpg, bỏ file rác của macOS."""
    images = defaultdict(list)
    for name in zf.namelist():
        parts = name.split("/")
        if len(parts) != 3 or "__MACOSX" in name or not name.lower().endswith(".jpg"):
            continue
        _, cls, fname = parts
        if cls in CLASSES and not fname.startswith("."):
            images[cls].append(name)
    return images

def main():
    args = parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Thư mục {out} đã có dữ liệu, hãy xóa trước khi chạy lại.")

    zip_path = Path(args.zip)
    if not zip_path.exists():
        print(f"Chưa có {zip_path}, đang tải từ {ZIP_URL} (khoảng 43 MB)...")
        urllib.request.urlretrieve(ZIP_URL, zip_path)
        print("Tải xong.")

    n_train = round(args.per_class * args.train)
    n_val = round(args.per_class * args.val)
    n_test = args.per_class - n_train - n_val

    rng = random.Random(args.seed)
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        images = list_images(zf)
        for cls in CLASSES:
            files = sorted(images[cls])  # sắp xếp trước để kết quả không phụ thuộc thứ tự trong zip
            if len(files) < args.per_class:
                sys.exit(f"Lớp {cls} chỉ có {len(files)} ảnh, không đủ {args.per_class}.")
            chosen = rng.sample(files, args.per_class)
            groups = {
                "train": chosen[:n_train],
                "val": chosen[n_train:n_train + n_val],
                "test": chosen[n_train + n_val:],
            }
            for split, names in groups.items():
                dest = out / split / cls
                dest.mkdir(parents=True, exist_ok=True)
                for name in names:
                    fname = Path(name).name
                    (dest / fname).write_bytes(zf.read(name))
                    rows.append((split, cls, fname))
            print(f"{cls:<10} có {len(files):>3} ảnh, lấy {args.per_class}")

    rows.sort()
    with open(out / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "filename"])
        w.writerows(rows)

    # Kiểm tra: không ảnh nào nằm ở hai tập
    seen = {}
    for split, cls, fname in rows:
        key = (cls, fname)
        if key in seen:
            sys.exit(f"Lỗi: {fname} nằm ở cả {seen[key]} và {split}")
        seen[key] = split

    # Bảng số ảnh theo lớp và tập
    count = defaultdict(int)
    for split, cls, _ in rows:
        count[(split, cls)] += 1
    print()
    print(f"{'Lớp':<10}" + "".join(f"{s:>7}" for s in SPLITS) + f"{'Tổng':>7}")
    for cls in CLASSES:
        vals = [count[(s, cls)] for s in SPLITS]
        print(f"{cls:<10}" + "".join(f"{v:>7}" for v in vals) + f"{sum(vals):>7}")
    totals = [sum(count[(s, c)] for c in CLASSES) for s in SPLITS]
    print(f"{'Tổng':<10}" + "".join(f"{v:>7}" for v in totals) + f"{sum(totals):>7}")
    print(f"\nĐã ghi {len(rows)} ảnh vào {out}/ và danh sách vào {out}/split.csv (seed={args.seed})")


if __name__ == "__main__":
    main()
