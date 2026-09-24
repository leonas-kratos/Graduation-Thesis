#!/usr/bin/env python3
"""
collect_cir_data.py
===================
Thu thập mẫu dữ liệu CIR từ cổng serial (/dev/ttyACM0, baud 921600).
- Nhận đầu vào: Số lượng mẫu mong muốn và Label của tập dữ liệu.
- Lưu toàn bộ các trường: anchor_id, range, 7 features và 50 giá trị CIR raw, kèm cột Label.
- Hiển thị tốc độ thu thập (mẫu/giây - sps) và tiến độ thời gian thực.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time
from collections import Counter
import serial

DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_BAUD = 921600
DEFAULT_N_CIR = 1016


def get_user_inputs():
    """Hỏi thông tin từ người dùng nếu không truyền qua dòng lệnh."""
    print("=" * 60)
    print("      CHƯƠNG TRÌNH THU THẬP DỮ LIỆU CIR (DWM1001)")
    print("=" * 60)

    # 1. Số lượng mẫu
    while True:
        try:
            samples_str = input(">> Nhập số lượng mẫu mong muốn (VD: 1000, 4000): ").strip()
            total_samples = int(samples_str)
            if total_samples > 0:
                break
            print("[!] Số lượng mẫu phải lớn hơn 0.")
        except ValueError:
            print("[!] Vui lòng nhập số nguyên hợp lệ.")

    # 2. Label
    while True:
        label = input(">> Nhập Label cho dữ liệu (VD: 0, 1, 2, 3 hoặc LOS, NLOS): ").strip()
        if label:
            break
        print("[!] Label không được để trống.")

    # 3. File output (tuỳ chọn)
    default_filename = f"cir_data_label_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    out_input = input(f">> Nhập tên file lưu (Enter để mặc định: Data/{default_filename}): ").strip()
    if not out_input:
        output_path = Path("Data") / default_filename
    else:
        output_path = Path(out_input)

    return total_samples, label, str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Thu thập dữ liệu CIR từ serial và lưu CSV kèm Label.")
    parser.add_argument("-n", "--samples", type=int, default=None, help="Số lượng mẫu cần thu thập")
    parser.add_argument("-l", "--label", type=str, default=None, help="Nhãn gán cho dữ liệu (Label)")
    parser.add_argument("-o", "--output", type=str, default=None, help="Đường dẫn file CSV lưu dữ liệu")
    parser.add_argument("--port", type=str, default=DEFAULT_PORT, help=f"Cổng serial (mặc định: {DEFAULT_PORT})")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"Baudrate (mặc định: {DEFAULT_BAUD})")
    parser.add_argument("--n-cir", type=int, default=DEFAULT_N_CIR, help=f"Số lượng mẫu CIR (mặc định: {DEFAULT_N_CIR})")
    parser.add_argument("--save-hex", action="store_true", help="Lưu giá trị CIR ở dạng chuỗi HEX thay vì tự động chuyển sang số thập phân")
    args = parser.parse_args()
    n_cir = args.n_cir

    csv_header = (
        ["LABEL", "anchor_id", "range", "FP_IDX", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE", "CIR_PWR", "MAX_NOISE"]
        + [f"CIR{i}" for i in range(n_cir)]
    )

    # Nếu chưa truyền đủ tham số qua CLI, hỏi tương tác
    if args.samples is None or args.label is None:
        total_samples, label, output_file = get_user_inputs()
    else:
        total_samples = args.samples
        label = str(args.label)
        if args.output:
            output_file = args.output
        else:
            default_filename = f"cir_data_label_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            output_file = str(Path("Data") / default_filename)

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "-" * 60)
    print(f"[*] Cổng kết nối   : {args.port} @ {args.baud} baud")
    print(f"[*] Số mẫu CIR     : {n_cir}")
    print(f"[*] Mục tiêu mẫu   : {total_samples:,} mẫu")
    print(f"[*] Nhãn (Label)   : {label}")
    print(f"[*] File xuất      : {out_path.resolve()}")
    print("-" * 60 + "\n")

    # Mở cổng serial
    try:
        ser = serial.Serial(port=args.port, baudrate=args.baud, timeout=1.0)
        time.sleep(0.3)
        ser.reset_input_buffer()
        print(f"[+] Đã kết nối thành công tới {args.port}!")
    except Exception as e:
        print(f"[-] Lỗi khi mở cổng {args.port}: {e}")
        sys.exit(1)

    # Mở file CSV để ghi dữ liệu
    f = open(out_path, mode="w", newline="", encoding="utf-8")
    writer = csv.writer(f)
    writer.writerow(csv_header)

    collected_count = 0
    anchor_counter = Counter()
    start_time = time.time()
    last_ui_time = start_time
    recent_count = 0
    speed_sps = 0.0

    print("[*] Đang bắt đầu ghi nhận dữ liệu... (Nhấn Ctrl+C để dừng sớm và lưu dữ liệu)\n")

    expected_cols = 1 + 8 + n_cir
    try:
        while collected_count < total_samples:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                continue

            # Làm sạch chuỗi
            clean_line = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]

            # 1 anchor_id + 8 features + N_CIR
            if len(parts) != expected_cols:
                continue

            anchor_id = parts[0].strip().lower()
            if not (anchor_id.startswith("0x") or anchor_id.startswith("0X")):
                continue

            # Ghép cột LABEL ở vị trí đầu tiên
            if not args.save_hex:
                try:
                    cir_vals = [int(x, 16) for x in parts[9:]]
                    row = [label] + parts[:9] + cir_vals
                except ValueError:
                    continue
            else:
                row = [label] + parts

            writer.writerow(row)

            collected_count += 1
            recent_count += 1
            anchor_counter[anchor_id] += 1

            # Cập nhật hiển thị tiến độ mỗi 0.1s
            now = time.time()
            if now - last_ui_time >= 0.1 or collected_count == total_samples:
                elapsed = now - start_time
                dt = now - last_ui_time
                if dt > 0:
                    speed_sps = recent_count / dt
                recent_count = 0
                last_ui_time = now

                progress = (collected_count / total_samples) * 100
                bar_len = 20
                filled = int(bar_len * collected_count / total_samples)
                bar = "█" * filled + "░" * (bar_len - filled)

                eta = (total_samples - collected_count) / speed_sps if speed_sps > 0 else 0
                anchors_stat = " | ".join(f"{k}: {v}" for k, v in sorted(anchor_counter.items()))

                sys.stdout.write(
                    f"\r[{bar}] {collected_count}/{total_samples} ({progress:5.1f}%) "
                    f"| Tốc độ: {speed_sps:5.1f} mẫu/s "
                    f"| Đã chạy: {elapsed:4.1f}s | ETA: {eta:4.1f}s "
                    f"| [{anchors_stat}]"
                )
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n[!] Người dùng đã bấm Ctrl+C để dừng sớm!")
    finally:
        f.flush()
        f.close()
        ser.close()

    total_time = time.time() - start_time
    avg_speed = collected_count / total_time if total_time > 0 else 0

    print("\n\n" + "=" * 60)
    print("                     KẾT QUẢ THU THẬP")
    print("=" * 60)
    print(f"Tổng số mẫu lưu được : {collected_count:,} / {total_samples:,} mẫu")
    print(f"Tổng thời gian       : {total_time:.2f} giây")
    print(f"Tốc độ trung bình    : {avg_speed:.1f} mẫu/giây (sps)")
    print(f"Phân bố theo Anchor  :")
    for aid, cnt in sorted(anchor_counter.items()):
        print(f"  - {aid}: {cnt:,} mẫu ({cnt/collected_count*100:.1f}%)" if collected_count else f"  - {aid}: 0")
    print(f"Đường dẫn file CSV   : {out_path.resolve()}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
