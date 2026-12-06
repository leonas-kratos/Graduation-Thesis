#!/usr/bin/env python3
"""
Bộ đo sai số khoảng cách và độ rung tĩnh của LiDAR (Range Accuracy & Jitter Test).
Đo khoảng cách tới bức tường phẳng cố định và so sánh với giá trị thực tế đo bằng thước.
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path
import sys
import time

# Thêm đường dẫn tới firmware để tái sử dụng decoder của YDLidar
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


def run_range_test(port, ref_distance, target_angle=0.0, angle_window=3.0, samples=100, max_duration=20.0):
    print("=" * 65)
    print("       KIỂM TRA SAI SỐ KHOẢNG CÁCH & ĐỘ RUNG TĨNH CỦA LIDAR")
    print("=" * 65)
    print(f"📡 Cổng LiDAR       : {port}")
    print(f"🎯 Khoảng cách chuẩn : {ref_distance:.3f} m ({ref_distance * 100:.1f} cm)")
    print(f"📐 Góc mục tiêu     : {target_angle:.1f}° (Dải quét: ±{angle_window:.1f}°)")
    print(f"📊 Số vòng lấy mẫu  : {samples} vòng (hoặc tối đa {max_duration}s)")
    print("=" * 65)
    print("⏳ Đang kết nối cảm biến và đọc dữ liệu...")

    try:
        ser = serial.Serial(port, 115200, timeout=0.1)
    except Exception as e:
        print(f"❌ Không thể mở cổng serial {port}: {e}", file=sys.stderr)
        return None

    assembler = ScanAssembler()
    start_time = time.monotonic()
    collected_points = []
    scans_received = 0

    try:
        while scans_received < samples and (time.monotonic() - start_time) < max_duration:
            data = ser.read(1024)
            if not data:
                continue
            scan = assembler.feed(data, timestamp=time.monotonic())
            if not scan:
                continue

            scans_received += 1
            filtered = filter_scan_points(scan)

            # Lọc các tia nằm trong dải góc mục tiêu (mặc định chính diện 0° ± 3°)
            target_hits = []
            for angle, dist in filtered:
                ang_diff = abs(angle - target_angle)
                if ang_diff > 180.0:
                    ang_diff = 360.0 - ang_diff
                if ang_diff <= angle_window and 0.08 <= dist <= 10.0:
                    target_hits.append(dist)

            if target_hits:
                # Lấy trung bình tia trong góc quét của vòng này
                mean_hit = sum(target_hits) / len(target_hits)
                collected_points.append(mean_hit)

            # Thanh tiến trình
            progress = min(1.0, scans_received / samples)
            bar_len = 30
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            latest = f"{collected_points[-1]:.3f} m" if collected_points else "Đang tìm..."
            print(f"\r[{bar}] {scans_received}/{samples} ({progress*100:5.1f}%) | Hiện tại: {latest}", end="", flush=True)

    except KeyboardInterrupt:
        print("\n⚠️ Người dùng đã dừng quá trình lấy mẫu sớm.")
    finally:
        ser.close()

    print("\n" + "=" * 65)

    if not collected_points:
        print("❌ Không thu được mẫu hợp lệ nào trong góc mục tiêu. Hãy kiểm tra lại vật cản phía trước!")
        return None

    # Thống kê toán học
    n = len(collected_points)
    mean_dist = sum(collected_points) / n
    variance = sum((x - mean_dist) ** 2 for x in collected_points) / max(1, n - 1)
    std_dev = math.sqrt(variance)
    min_dist = min(collected_points)
    max_dist = max(collected_points)
    spread = max_dist - min_dist

    # Tính sai số so với khoảng cách thực tế (Ground Truth)
    abs_error = mean_dist - ref_distance
    rel_error = (abs(abs_error) / ref_distance) * 100.0

    # Đánh giá chất lượng
    if rel_error <= 1.5 and std_dev <= 0.02:
        rating = "🟢 RẤT XUẤT SẮC (Sai số cực thấp, độ ổn định cao)"
    elif rel_error <= 3.0 and std_dev <= 0.035:
        rating = "🟡 TỐT (Đạt chuẩn định vị AGV công nghiệp)"
    elif rel_error <= 5.0:
        rating = "🟠 TRUNG BÌNH (Có thể do góc nghiêng tường hoặc bề mặt bóng)"
    else:
        rating = "🔴 KÉM (Sai số cao, cần kiểm tra hiệu chuẩn hoặc vật cản)"

    # In kết quả
    print("                       KẾT QUẢ ĐO KIỂM")
    print("=" * 65)
    print(f"• Số mẫu hợp lệ thu thập     : {n} / {scans_received} vòng quét")
    print(f"• Khoảng cách thực tế (Ref)  : {ref_distance:.4f} m ({ref_distance*100:.2f} cm)")
    print(f"• Khoảng cách LiDAR đo được  : {mean_dist:.4f} m ({mean_dist*100:.2f} cm)")
    print("-" * 65)
    print(f"• Sai số tuyệt đối (Error)   : {abs_error:+.4f} m ({abs_error*100:+.2f} cm / {abs_error*1000:+.1f} mm)")
    print(f"• Sai số tương đối (Rel Err) : {rel_error:.2f} %")
    print(f"• Độ rung / Nhiễu (Std Dev σ): ±{std_dev*1000:.1f} mm (±{std_dev*100:.2f} cm)")
    print(f"• Dải giá trị (Min - Max)    : {min_dist:.4f} m -> {max_dist:.4f} m (Biên độ: {spread*1000:.1f} mm)")
    print("-" * 65)
    print(f"• Đánh giá chất lượng        : {rating}")
    print("=" * 65)

    return {
        "reference_distance_m": ref_distance,
        "measured_mean_m": mean_dist,
        "absolute_error_m": abs_error,
        "relative_error_pct": rel_error,
        "std_dev_m": std_dev,
        "min_m": min_dist,
        "max_m": max_dist,
        "samples_count": n,
        "target_angle_deg": target_angle,
        "timestamp": time.time(),
    }


def main():
    parser = argparse.ArgumentParser(description="Đo sai số khoảng cách & độ rung tĩnh của LiDAR")
    parser.add_argument("--port", help="Cổng Serial LiDAR (mặc định tự nhận diện CP2102)")
    parser.add_argument("--ref", type=float, help="Khoảng cách thực tế đo bằng thước (mét, ví dụ 1.0 hoặc 2.0)")
    parser.add_argument("--angle", type=float, default=0.0, help="Góc mục tiêu chiếu vào tường (mặc định: 0.0° chính diện)")
    parser.add_argument("--window", type=float, default=3.0, help="Dải góc lân cận (± độ, mặc định: 3.0°)")
    parser.add_argument("--samples", type=int, default=100, help="Số vòng quét lấy mẫu (mặc định: 100 vòng)")
    parser.add_argument("--save", help="Tên file JSON lưu kết quả (tùy chọn)")
    args = parser.parse_args()

    port = find_lidar_port(args.port)
    if not port:
        print("❌ Lỗi: Không tìm thấy cổng LiDAR CP2102. Hãy kiểm tra kết nối cáp USB!", file=sys.stderr)
        sys.exit(1)

    ref = args.ref
    if ref is None:
        try:
            val = input("👉 Nhập khoảng cách thực tế từ LiDAR tới tường (mét, ví dụ 1.0, 1.5, 2.0): ").strip()
            ref = float(val) if val else 1.0
        except (ValueError, EOFError):
            ref = 1.0

    if ref <= 0.1 or ref > 12.0:
        print(f"❌ Khoảng cách {ref}m không hợp lệ cho LiDAR 2D (khuyến nghị 0.2m - 8.0m).", file=sys.stderr)
        sys.exit(1)

    result = run_range_test(
        port=port,
        ref_distance=ref,
        target_angle=args.angle,
        angle_window=args.window,
        samples=args.samples,
    )

    if result and args.save:
        save_path = Path(args.save)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"💾 Đã lưu kết quả đo vào file: {save_path.resolve()}")


if __name__ == "__main__":
    main()
