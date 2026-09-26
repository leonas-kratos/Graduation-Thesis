"""
make_split.py
=============
Sinh các file phép chia ĐÓNG BĂNG trong ``Data/splits/`` — chạy một lần, rồi
``train_model.py`` và ``compare_models.py`` chỉ việc đọc lại.

    python3 Code/make_split.py

Vì sao cần bước này
-------------------
Đo được rằng kết quả phụ thuộc rất mạnh vào **cách chia** (chia khối 89,08% so
với chia ngẫu nhiên 98,12%), nên phép chia là một phần của kết quả khoa học:
nó phải là tạo tác kiểm chứng được, không phải dòng mã chạy lại mỗi lần.

Chỉ còn HAI chế độ — chế độ chia ngẫu nhiên đã bị loại bỏ vì rò rỉ:

    split_block_phy7.npz                    chia khối liên tục 60/20/20, test là
                                           20% cuối mỗi phiên động
    split_statictest_block_phy7.npz         chia khối 90/10 trên động, test là các
                                           file đo TĨNH (phiên khác hoàn toàn)

Chế độ thứ hai KHÔNG rò rỉ — nó là phép thử khắt khe nhất hiện có: tập test đến
từ một chiến dịch đo khác, không chia sẻ phiên đo nào với tập huấn luyện.

Tên file còn có thẻ số phiên (``_10sessions``) khi một lớp được đo ở nhiều ngày:
bộ Day 1 giữ nguyên tên cũ nên phép chia cũ không bị ghi đè, bộ gộp nhiều ngày sinh
ra file mới.

Đổi cấu hình trong ``split_io.py`` (``PHY_COLS``, ``SPLIT_RATIOS``, ``USE_PHY``, …)
thì PHẢI chạy lại script này.
"""

import sys

import numpy as np

from split_io import (
    SPLIT_DIR, PHY_TAG, N_IN, N_CIR, N_PHY, PHY_COLS, USE_PHY,
    NUM_CLASSES, CLASS_NAMES, SPLIT_RATIOS,
    N_SESSIONS, DATA_FILES, rel_data_path,
    build_split, split_path, save_split,
)

# (split_mode, test_source, mô tả)
# Chỉ dùng "random" (shuffle stratified) — không còn chế độ "block".
# Số ngày được DÒ TỰ ĐỘNG từ Data/: thêm Day 3, Day 4, … chỉ cần đặt file vào
# đúng thư mục rồi chạy lại script này, không cần sửa cấu hình ở đây.
CONFIGS = [
    ("random", "dynamic",
     "shuffle stratified 60/20/20, test = 20% ngẫu nhiên từ các phiên động"),
    ("random", "static",
     "shuffle stratified 90/10 trên động, test = các file đo TĨNH"),
]


def main():
    feat = (f"{N_CIR} mẫu CIR + {N_PHY} đặc trưng kênh = {N_IN} chiều"
            if USE_PHY else f"{N_CIR} mẫu CIR ({N_IN} chiều)")
    print("=" * 78)
    print("SINH FILE PHÉP CHIA ĐÓNG BĂNG")
    print(f"Đặc trưng: {feat}")
    if USE_PHY:
        print(f"Đặc trưng kênh: {', '.join(PHY_COLS)}")
    print(f"{NUM_CLASSES} nhãn: {', '.join(CLASS_NAMES)}")
    # Nhóm phiên đo theo thư mục ngày để dễ đọc
    days_seen: dict = {}
    for p, lab, name in DATA_FILES:
        day = p.parent.name          # "Day 1", "Day 2", …
        days_seen.setdefault(day, []).append((lab, name, rel_data_path(p)))
    print(f"{N_SESSIONS} phiên đo động | {len(days_seen)} ngày: "
          f"{', '.join(sorted(days_seen))}")
    for day in sorted(days_seen):
        print(f"  [{day}]")
        for lab, name, rp in days_seen[day]:
            print(f"      nhãn {lab} ({name.split(': ', 1)[-1]})  {rp}")
    print(f"Thư mục đích: {SPLIT_DIR}")
    print("=" * 78)

    rows = []
    for i, (mode, source, desc) in enumerate(CONFIGS, 1):
        path = split_path(mode, source)
        print(f"\n{'─' * 78}")
        print(f"[{i}/{len(CONFIGS)}] {path.name}")
        print(f"      {desc}")
        print(f"{'─' * 78}")

        payload = build_split(mode, source)
        save_split(path, payload)

        size_mb = path.stat().st_size / 1024 / 1024
        X_tr, X_va, X_te = payload["X_tr"], payload["X_va"], payload["X_te"]
        print(f"\n  Đã ghi {path}")
        print(f"    X_tr {str(X_tr.shape):>14}  y_tr {len(payload['y_tr']):>7,}")
        print(f"    X_va {str(X_va.shape):>14}  y_va {len(payload['y_va']):>7,}")
        print(f"    X_te {str(X_te.shape):>14}  y_te {len(payload['y_te']):>7,}")
        print(f"    Kích thước file: {size_mb:.1f} MB")
        rows.append((path.name, len(payload["y_tr"]), len(payload["y_va"]),
                     len(payload["y_te"]), size_mb))

    print(f"\n{'=' * 78}")
    print("TỔNG HỢP")
    print(f"  {'File':<34}{'Train':>8}{'Val':>8}{'Test':>8}{'MB':>7}")
    for name, ntr, nva, nte, mb in rows:
        print(f"  {name:<34}{ntr:>8,}{nva:>8,}{nte:>8,}{mb:>7.1f}")
    print("=" * 78)
    print("\nXong. Giờ chạy được: python3 Code/train_model.py")
    print("                    python3 Code/compare_models.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[LỖI] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
