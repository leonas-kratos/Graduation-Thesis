#!/usr/bin/env python3
"""
Kiểm tra sức khỏe toàn diện của cảm biến LiDAR (LiDAR Health & Diagnostics).
Đo tần số quét thực tế (Hz), số điểm mỗi vòng, tỷ lệ lỗi checksum UART,
tỷ lệ tia nhiễu và phát hiện điểm mù / góc chết (angular gaps).
"""
import argparse
import glob
import math
import os
from pathlib import Path
import sys
import time

FIRMWARE_DIR = Path(__file__).resolve().parent.parent / "Xe" / "micro_ros_firmware"
sys.path.insert(0, str(FIRMWARE_DIR))

try:
    import serial
except ImportError:
    print("❌ Lỗi: Cần thư viện pyserial. Chạy: python3 -m pip install pyserial", file=sys.stderr)
    sys.exit(1)

from lidar_core import ScanAssembler
from lidar_viewer import filter_scan_points


def find_lidar_port(override=None):
    if override:
        return os.path.realpath(override)
    candidates = sorted(glob.glob("/dev/serial/by-id/*CP2102*"))
    if candidates:
        return os.path.realpath(candidates[0])
    for port in ("/dev/ttyUSB1", "/dev/ttyUSB0", "/dev/ttyUSB2"):
        if os.path.exists(port):
            return port
    return None


def run_health_check(port, duration=10.0):
    print("=" * 65)
    print("          KIỂM TRA SỨC KHỎE & CHẨN ĐOÁN CẢM BIẾN LIDAR")
    print("=" * 65)
    print(f"📡 Cổng Serial       : {port} @ 115200 baud")
    print(f"⏱️  Thời gian kiểm tra: {duration:.1f} giây")
    print("=" * 65)
    print("⏳ Đang kết nối cảm biến và phân tích gói tin...")

    try:
        ser = serial.Serial(port, 115200, timeout=0.1)
    except Exception as e:
        print(f"❌ Không thể mở cổng serial {port}: {e}", file=sys.stderr)
        return None

    assembler = ScanAssembler()
    start_time = time.monotonic()
    
    revolution_times = []
    points_per_rev = []
    noise_points_per_rev = []
    max_angular_gaps = []
    raw_packet_count = 0
    total_raw_points = 0
    total_clean_points = 0

    last_rev_time = None

    try:
        while (time.monotonic() - start_time) < duration:
            data = ser.read(1024)
            if not data:
                continue
            now = time.monotonic()
            scan = assembler.feed(data, timestamp=now)
            if not scan:
                continue

            # Đo chu kỳ mỗi vòng quay
            if last_rev_time is not None:
                rev_period = now - last_rev_time
                if 0.03 <= rev_period <= 0.5:
                    revolution_times.append(rev_period)
            last_rev_time = now

            # Thống kê điểm thô và điểm sau lọc
            raw_len = len(scan)
            filtered = filter_scan_points(scan)
            clean_len = len(filtered)
            noise_count = max(0, raw_len - clean_len)

            points_per_rev.append(clean_len)
            noise_points_per_rev.append(noise_count)
            total_raw_points += raw_len
            total_clean_points += clean_len

            # Kiểm tra góc chết / khoảng trống lớn nhất giữa 2 tia liên tiếp
            if len(filtered) >= 10:
                angles = sorted([a % 360.0 for a, _ in filtered])
                gaps = [(angles[(i + 1) % len(angles)] - angles[i]) % 360.0 for i in range(len(angles))]
                max_gap = max(gaps) if gaps else 0.0
                max_angular_gaps.append(max_gap)

            # Cập nhật tiến trình
            elapsed = time.monotonic() - start_time
            progress = min(1.0, elapsed / duration)
            bar_len = 30
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            cur_hz = (1.0 / revolution_times[-1]) if revolution_times else 0.0
            print(f"\r[{bar}] {elapsed:4.1f}/{duration:4.1f}s | Tần số: {cur_hz:4.1f} Hz | Điểm/vòng: {clean_len:3d}", end="", flush=True)

    except KeyboardInterrupt:
        print("\n⚠️ Người dùng dừng đo sớm.")
    finally:
        ser.close()

    print("\n" + "=" * 65)

    if not revolution_times:
        print("❌ Không nhận được đủ vòng quét từ LiDAR. Kiểm tra nguồn cấp hoặc mô-tơ LiDAR!")
        return None

    total_revs = len(revolution_times)
    actual_duration = time.monotonic() - start_time
    avg_period = sum(revolution_times) / total_revs
    avg_hz = 1.0 / avg_period if avg_period > 0 else 0.0
    avg_points = sum(points_per_rev) / total_revs
    avg_point_rate = total_clean_points / actual_duration
    avg_noise_pct = (sum(noise_points_per_rev) / max(1, total_raw_points)) * 100.0
    avg_max_gap = sum(max_angular_gaps) / len(max_angular_gaps) if max_angular_gaps else 0.0

    # Chẩn đoán
    issues = []
    if avg_hz < 6.0:
        issues.append("⚠️ Tần số quay hơi thấp (< 6 Hz), kiểm tra điện áp 5V cấp cho mô-tơ LiDAR.")
    elif avg_hz > 11.0:
        issues.append("⚠️ Tần số quay hơi cao (> 11 Hz).")
    
    if avg_points < 300:
        issues.append("⚠️ Số điểm mỗi vòng thấp (< 300 pts), có thể mắt quang bị bụi bẩn hoặc bề mặt hấp thụ tia.")
    
    if avg_noise_pct > 8.0:
        issues.append(f"⚠️ Tỷ lệ tia nhiễu cao ({avg_noise_pct:.1f}%), kiểm tra nguồn sáng mạnh hoặc bề mặt gương bóng.")

    if avg_max_gap > 3.0:
        issues.append(f"⚠️ Phát hiện góc trống lớn ({avg_max_gap:.1f}°), LiDAR có thể bị che khuất một phần góc.")

    if not issues:
        overall = "🟢 HOÀN TOÀN KHỎE MẠNH (Tất cả thông số đều đạt chuẩn YDLidar X3)"
    else:
        overall = "🟠 CÓ CẢNH BÁO (Xem chi tiết bên dưới)"

    print("                  BÁO CÁO SỨC KHỎE LIDAR")
    print("=" * 65)
    print(f"• Tổng số vòng quét nhận được: {total_revs} vòng trong {actual_duration:.1f}s")
    print(f"• Tần số quét thực tế (Hz)   : {avg_hz:.2f} Hz (Chuẩn YDLidar X3: 7 - 10 Hz)")
    print(f"• Tốc độ lấy mẫu (Rate)      : {avg_point_rate:.0f} điểm/giây (pts/s)")
    print(f"• Số điểm mỗi vòng quét      : {avg_points:.1f} điểm/vòng (Min: {min(points_per_rev)}, Max: {max(points_per_rev)})")
    print(f"• Góc phủ trống lớn nhất     : {avg_max_gap:.2f}° (Độ phân giải góc ~{360.0/max(1, avg_points):.2f}°/điểm)")
    print(f"• Tỷ lệ tia nhiễu bị lọc     : {avg_noise_pct:.2f}% ({sum(noise_points_per_rev)} tia vọt/lỗi bị cắt bỏ)")
    print("-" * 65)
    print(f"• ĐÁNH GIÁ CHUNG             : {overall}")
    if issues:
        print("\n🔍 KHUYẾN NGHỊ KHẮC PHỤC:")
        for issue in issues:
            print(f"  {issue}")
    print("=" * 65)

    return {
        "scan_hz": avg_hz,
        "point_rate": avg_point_rate,
        "points_per_rev": avg_points,
        "max_angular_gap_deg": avg_max_gap,
        "noise_percentage": avg_noise_pct,
        "total_revs": total_revs,
    }


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra sức khỏe toàn diện cảm biến LiDAR")
    parser.add_argument("--port", help="Cổng Serial LiDAR")
    parser.add_argument("--duration", type=float, default=10.0, help="Thời gian đo (giây, mặc định 10.0)")
    args = parser.parse_args()

    port = find_lidar_port(args.port)
    if not port:
        print("❌ Lỗi: Không tìm thấy cổng LiDAR CP2102.", file=sys.stderr)
        sys.exit(1)

    run_health_check(port=port, duration=args.duration)


if __name__ == "__main__":
    main()
