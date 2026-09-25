#!/usr/bin/env python3
"""
eval_ranging_error.py
=====================
Đọc dữ liệu cự ly từ cổng serial (/dev/ttyACM0) cho N mẫu, so sánh với
khoảng cách thực tế (Ground Truth) và tính toán các chỉ số thống kê sai số:
  - Cự ly đo trung bình (Mean Range), Min, Max
  - Sai số hệ thống / Độ lệch trung bình (Mean Error / Bias)
  - Sai số tuyệt đối trung bình (MAE)
  - Phương sai (Sample Variance, ddof=1)
  - Độ lệch chuẩn (Standard Deviation, ddof=1)
  - Căn bậc hai sai số toàn phương trung bình (RMSE)
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import serial

DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_BAUD = 921600


def parse_ground_truth(val_str: str) -> float:
    """Chuyển chuỗi nhập ground truth thành giá trị mm.

    Hỗ trợ:
      - '2500' hoặc '2500mm' -> 2500.0 mm
      - '2.5m' hoặc số thực có dấu chấm '2.5' -> 2500.0 mm
      - '250cm' -> 2500.0 mm
    """
    s = val_str.strip().lower()
    if s.endswith("mm"):
        return float(s[:-2].strip())
    elif s.endswith("cm"):
        return float(s[:-2].strip()) * 10.0
    elif s.endswith("m"):
        return float(s[:-1].strip()) * 1000.0
    
    val = float(s)
    # Nếu nhập số nhỏ hơn 20 (VD: 2.5, 3.8) mà không có đơn vị, tự hiểu là mét
    if 0 < val < 20.0 and "." in s:
        print(f"  [i] Tự động nhận diện {val} là mét -> {val * 1000:.1f} mm")
        return val * 1000.0
    return val


def get_interactive_inputs():
    """Hỏi tương tác nếu người dùng không truyền tham số CLI."""
    print("=" * 66)
    print("   ĐÁNH GIÁ ĐỘ CHÍNH XÁC CỰ LY & TÍNH TOÁN RMSE (DWM1001)")
    print("=" * 66)

    # 1. Số lượng mẫu N
    while True:
        try:
            samples_str = input(">> Nhập số lượng mẫu N cần thu thập (VD: 100, 500, 1000): ").strip()
            total_samples = int(samples_str)
            if total_samples > 0:
                break
            print("[!] Số lượng mẫu N phải lớn hơn 0.")
        except ValueError:
            print("[!] Vui lòng nhập số nguyên hợp lệ.")

    # 2. Ground Truth
    while True:
        try:
            gt_str = input(">> Nhập khoảng cách thực tế Ground Truth (VD: 2500 mm hoặc 2.5 m): ").strip()
            if not gt_str:
                print("[!] Ground Truth không được để trống.")
                continue
            gt_mm = parse_ground_truth(gt_str)
            if gt_mm <= 0:
                print("[!] Khoảng cách Ground Truth phải lớn hơn 0.")
                continue
            break
        except ValueError:
            print("[!] Khoảng cách không hợp lệ. Vui lòng nhập số (VD: 2500 hoặc 2.5m).")

    # 3. Nhãn trạng thái đo (LOS, NLOS, Board, Glass, Table...)
    label = input(">> Nhập nhãn kịch bản đo (Enter để mặc định 'TEST'): ").strip()
    if not label:
        label = "TEST"

    # 4. File lưu CSV
    save_choice = input(">> Bạn có muốn lưu dữ liệu đo chi tiết ra file CSV không? (y/N): ").strip().lower()
    out_file = None
    if save_choice in ("y", "yes"):
        default_name = f"ranging_eval_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        custom_name = input(f"   Nhập tên file (Enter để mặc định: result/{default_name}): ").strip()
        out_file = custom_name if custom_name else f"result/{default_name}"

    return total_samples, gt_mm, label, out_file


def parse_serial_range(line: str):
    """Trích xuất (anchor_id, range_mm) từ dòng serial.

    Chỉ đọc hai trường đầu nên không phụ thuộc số mẫu CIR mà firmware gửi kèm
    (hiện tại 50 mẫu quanh FP → 59 trường; trước đây 1016 mẫu → 1025 trường).
    Hỗ trợ cả gói đầy đủ lẫn gói rút gọn:
      - Line dạng '0x1001, 2214, 744, ...' -> anchor_id='0x1001', range=2214.0
      - Line chỉ có '2214' hoặc '0x1001, 2214'
    """
    clean = line.rstrip("|").strip()
    parts = [p.strip() for p in clean.split(",") if p.strip()]
    if not parts:
        return None, None

    # Trường hợp 1: Phần tử đầu là anchor_id hex (0x1001)
    if parts[0].lower().startswith("0x"):
        if len(parts) >= 2:
            try:
                r_val = float(parts[1])
                return parts[0].lower(), r_val
            except ValueError:
                return None, None
    else:
        # Trường hợp 2: Dòng bắt đầu bằng số range trực tiếp
        try:
            r_val = float(parts[0])
            return "unknown", r_val
        except ValueError:
            return None, None
    return None, None


def main():
    parser = argparse.ArgumentParser(
        description="Thu thập N mẫu cự ly qua ttyACM0, so với Ground Truth và tính RMSE, Variance, StdDev."
    )
    parser.add_argument("-n", "--samples", type=int, default=None, help="Số lượng mẫu N cần đọc")
    parser.add_argument("-g", "--gt", "--ground-truth", dest="gt", type=str, default=None,
                        help="Khoảng cách thực tế Ground Truth (VD: 2500 hoặc 2.5m)")
    parser.add_argument("-l", "--label", type=str, default=None, help="Nhãn kịch bản đo (VD: LOS, Wall, Table)")
    parser.add_argument("-p", "--port", type=str, default=DEFAULT_PORT, help=f"Cổng serial (mặc định: {DEFAULT_PORT})")
    parser.add_argument("-b", "--baud", type=int, default=DEFAULT_BAUD, help=f"Baudrate (mặc định: {DEFAULT_BAUD})")
    parser.add_argument("-o", "--output", type=str, default=None, help="Đường dẫn file CSV lưu chi tiết mẫu đo")
    args = parser.parse_args()

    # Nhận tham số từ CLI hoặc hỏi tương tác
    if args.samples is None or args.gt is None:
        total_samples, gt_mm, label, out_csv = get_interactive_inputs()
    else:
        total_samples = args.samples
        gt_mm = parse_ground_truth(args.gt)
        label = args.label if args.label else "TEST"
        out_csv = args.output

    gt_m = gt_mm / 1000.0

    print("\n" + "─" * 66)
    print(f"[*] Cổng kết nối       : {args.port} @ {args.baud} baud")
    print(f"[*] Số mẫu cần đọc (N) : {total_samples:,} mẫu")
    print(f"[*] Ground Truth (GT)  : {gt_mm:,.1f} mm  ({gt_m:.4f} m)")
    print(f"[*] Kịch bản / Nhãn    : {label}")
    if out_csv:
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[*] File CSV đầu ra    : {out_path.resolve()}")
    else:
        out_path = None
    print("─" * 66 + "\n")

    # Mở cổng serial
    try:
        ser = serial.Serial(port=args.port, baudrate=args.baud, timeout=1.0)
        time.sleep(0.2)
        ser.reset_input_buffer()
        # Đọc bỏ dòng đầu tiên để tránh gói tin bị cắt dở
        _ = ser.readline()
        print(f"[+] Đã mở thành công cổng {args.port}!")
    except Exception as e:
        print(f"[-] LỖI: Không thể mở cổng serial {args.port}: {e}")
        print("    Gợi ý: Kiểm tra cáp USB hoặc phân quyền user trong group uucp/dialout.")
        sys.exit(1)

    csv_writer = None
    csv_file = None
    if out_path:
        csv_file = open(out_path, mode="w", newline="", encoding="utf-8-sig")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["sample_idx", "timestamp", "anchor_id", "range_mm", "gt_mm", "error_mm", "label"])

    collected_ranges = []
    anchor_set = set()
    start_time = time.time()
    last_ui_time = start_time
    recent_cnt = 0
    speed_sps = 0.0

    print("[*] Đang bắt đầu đọc dữ liệu... (Nhấn Ctrl+C để dừng sớm và tính toán)\n")

    try:
        while len(collected_ranges) < total_samples:
            raw = ser.readline().decode("utf-8", errors="ignore")
            if not raw:
                continue

            aid, r_val = parse_serial_range(raw)
            if r_val is None or r_val <= 0:
                continue

            idx = len(collected_ranges) + 1
            err = r_val - gt_mm
            collected_ranges.append(r_val)
            anchor_set.add(aid)
            recent_cnt += 1

            if csv_writer:
                csv_writer.writerow([
                    idx,
                    datetime.now().isoformat(timespec="milliseconds"),
                    aid,
                    round(r_val, 2),
                    round(gt_mm, 2),
                    round(err, 2),
                    label
                ])

            # Cập nhật hiển thị tiến độ mỗi 0.08 giây
            now = time.time()
            if now - last_ui_time >= 0.08 or len(collected_ranges) == total_samples:
                dt = now - last_ui_time
                if dt > 0:
                    speed_sps = recent_cnt / dt
                recent_cnt = 0
                last_ui_time = now

                cur_cnt = len(collected_ranges)
                progress = (cur_cnt / total_samples) * 100
                bar_len = 20
                filled = int(bar_len * cur_cnt / total_samples)
                bar = "█" * filled + "░" * (bar_len - filled)

                # Sai số tức thời của mẫu gần nhất
                sign = "+" if err >= 0 else ""
                sys.stdout.write(
                    f"\r[{bar}] {cur_cnt}/{total_samples} ({progress:5.1f}%) "
                    f"| R: {r_val:6.1f} mm (Err: {sign}{err:5.1f} mm) "
                    f"| {speed_sps:5.1f} sps"
                )
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n[!] Đã nhận tín hiệu dừng sớm (Ctrl+C). Tiến hành tính toán thống kê...")
    finally:
        if csv_file:
            csv_file.flush()
            csv_file.close()
        ser.close()

    total_time = time.time() - start_time
    n = len(collected_ranges)

    if n == 0:
        print("\n[!] Không thu thập được mẫu dữ liệu hợp lệ nào.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    # TÍNH TOÁN THỐNG KÊ
    # ══════════════════════════════════════════════════════════════════════════
    ranges = np.array(collected_ranges, dtype=np.float64)
    errors = ranges - gt_mm   # e_i = r_i - GT

    # 1. Cự ly đo
    mean_r   = float(np.mean(ranges))
    min_r    = float(np.min(ranges))
    max_r    = float(np.max(ranges))
    median_r = float(np.median(ranges))

    # 2. Sai số trung bình (Mean Error / Bias)
    bias = float(np.mean(errors))

    # 3. Sai số tuyệt đối trung bình (MAE) và Max
    mae     = float(np.mean(np.abs(errors)))
    max_err = float(np.max(np.abs(errors)))

    # 4. Phương sai mẫu (Variance, ddof=1)
    variance_mm2 = float(np.var(ranges, ddof=1)) if n > 1 else 0.0

    # 5. Độ lệch chuẩn mẫu (Standard Deviation, ddof=1)
    std_mm = float(np.std(ranges, ddof=1)) if n > 1 else 0.0

    # 6. RMSE (Root Mean Square Error)
    rmse_mm = float(np.sqrt(np.mean(errors ** 2)))

    # Đổi sang mét
    mean_r_m = mean_r / 1000.0
    min_r_m  = min_r  / 1000.0
    max_r_m  = max_r  / 1000.0
    bias_m   = bias   / 1000.0
    mae_m    = mae    / 1000.0
    std_m    = std_mm / 1000.0
    rmse_m   = rmse_mm / 1000.0
    var_m2   = variance_mm2 / 1_000_000.0

    # % Sai số RMSE so với Ground Truth
    pct_rmse = (rmse_mm / gt_mm) * 100.0

    # In kết quả
    print("\n\n" + "=" * 68)
    print("                    KẾT QUẢ ĐO VÀ ĐÁNH GIÁ SAI SỐ")
    print("=" * 68)
    print(f" Kịch bản / Nhãn        : {label}")
    print(f" Cổng serial             : {args.port} (Baud {args.baud})")
    print(f" Anchor ID phát hiện     : {', '.join(sorted(anchor_set)) if anchor_set else 'None'}")
    print(f" Số mẫu thu thập được   : {n:,} / {total_samples:,} mẫu ({n/total_samples*100:.1f}%)")
    print(f" Thời gian thực hiện    : {total_time:.2f} s  ({n/total_time:.1f} mẫu/giây)")
    print(f" Khoảng cách thực (GT)  : {gt_mm:>10,.2f} mm   |   {gt_m:>8.4f} m")
    print("-" * 68)
    print(f" {'Chỉ số':<26} | {'Đơn vị (mm)':>16} | {'Đơn vị (m)':>16}")
    print("-" * 68)
    print(f" {'Cự ly đo trung bình':<26} | {mean_r:>16.2f} | {mean_r_m:>16.4f}")
    print(f" {'Cự ly Min / Max':<26} | {f'{min_r:.1f} / {max_r:.1f}':>16} | {f'{min_r_m:.3f} / {max_r_m:.3f}':>16}")
    print(f" {'Cự ly Median':<26} | {median_r:>16.2f} | {median_r/1000:>16.4f}")
    print(f" {'Độ lệch trung bình (Bias)':<26} | {f'{bias:+.2f}':>16} | {f'{bias_m:+.4f}':>16}")
    print(f" {'Sai số tuyệt đối TB (MAE)':<26} | {mae:>16.2f} | {mae_m:>16.4f}")
    print(f" {'Sai số lớn nhất (Max Err)':<26} | {max_err:>16.2f} | {max_err/1000:>16.4f}")
    print(f" {'Phương sai (Variance s²)':<26} | {variance_mm2:>16.2f} | {var_m2:>16.6f}")
    print(f" {'Độ lệch chuẩn (Std Dev σ)':<26} | {std_mm:>16.2f} | {std_m:>16.4f}")
    print(f" {'RMSE':<26} | {rmse_mm:>16.2f} | {rmse_m:>16.4f}")
    print("-" * 68)
    print(f" Tỉ lệ sai số RMSE/GT   : {pct_rmse:.2f}%")
    print("=" * 68)

    # Phân tích quan hệ sai số hệ thống vs ngẫu nhiên
    print("\n[Phân tích thành phần sai số]:")
    print(f"  • Sai số hệ thống (Bias²)  : {bias**2:>12.2f} mm²  ({(bias**2)/(rmse_mm**2)*100 if rmse_mm else 0:5.1f}%)")
    print(f"  • Sai số ngẫu nhiên (Var)  : {variance_mm2:>12.2f} mm²  ({variance_mm2/(rmse_mm**2)*100 if rmse_mm else 0:5.1f}%)")
    print(f"  • Tổng sai số (RMSE²)      : {rmse_mm**2:>12.2f} mm²  (100.0%)")

    if out_path:
        print(f"\n[+] Đã lưu dữ liệu {n:,} mẫu chi tiết vào:")
        print(f"    {out_path.resolve()}")
    print()


if __name__ == "__main__":
    main()
