#!/usr/bin/env python3
"""Script đọc và lấy mẫu dữ liệu IMU / Telemetry trực tiếp từ xe qua UART."""
import argparse
import csv
import glob
import math
import os
import sys
import time

try:
    import serial
except ImportError:
    print("Lỗi: Cần cài đặt pyserial (pip3 install pyserial)")
    sys.exit(1)


def find_serial_port(requested_port=None):
    if requested_port and os.path.exists(requested_port):
        return requested_port
    if os.path.exists("/dev/stm32"):
        return "/dev/stm32"
    for pattern in ("/dev/serial/by-id/*1a86*", "/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0"):
        matches = glob.glob(pattern)
        if matches:
            return matches[0]
    return "/dev/ttyUSB0"


def main():
    parser = argparse.ArgumentParser(description="Đọc realtime góc IMU Yaw và Telemetry xe")
    parser.add_argument("--port", "-p", default=None, help="Cổng serial (mặc định tự dò /dev/stm32 hoặc /dev/ttyUSB0)")
    parser.add_argument("--baud", "-b", type=int, default=1500000, help="Tốc độ Baud (mặc định 1500000)")
    parser.add_argument("--csv", "-c", nargs="?", const="imu_samples.csv", default=None, help="Lưu dữ liệu ra file CSV (mặc định imu_samples.csv)")
    args = parser.parse_args()

    port = find_serial_port(args.port)
    print(f"=== ĐANG KẾT NỐI XE TẠI {port} @ {args.baud} BAUD ===")

    try:
        ser = serial.Serial(port=None, baudrate=args.baud, timeout=0.1)
        ser.dtr = False
        ser.rts = False
        ser.port = port
        ser.open()
    except Exception as e:
        print(f"Lỗi không mở được cổng {port}: {e}")
        print("Gợi ý: Kiểm tra cáp USB hoặc chạy: sudo chmod 666 {port}")
        return

    csv_writer = None
    csv_file = None
    if args.csv:
        csv_file = open(args.csv, mode="w", newline="", buffering=1)
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["timestamp", "uptime_ms", "yaw_deg", "v_left_m_s", "v_right_m_s", "v_avg_m_s", "battery_v", "imu_ready"])
        print(f"[LƯU MẪU] Đang ghi dữ liệu vào: {args.csv}")

    print("Nhấn Ctrl+C để dừng...\n")
    imu_ready = 0
    uptime = 0
    count = 0

    try:
        while True:
            line = ser.readline().decode("ascii", errors="ignore").strip()
            if not line:
                continue

            if line.startswith("$STATE,"):
                parts = line.split(",")
                if len(parts) >= 10:
                    imu_ready = int(parts[8]) if parts[8].isdigit() else 0
                    uptime = int(parts[9]) if parts[9].isdigit() else 0

            elif line.startswith("$TEL,"):
                parts = line.split(",")
                if len(parts) >= 5:
                    count += 1
                    vl = float(parts[1])
                    vr = float(parts[2])
                    yaw = float(parts[3])
                    vbat = float(parts[4])
                    now = time.time()
                    v_avg = (vl + vr) / 2.0

                    status = "READY" if imu_ready else "INIT/OFF"
                    print(
                        f"\r[{count:05d}] IMU Yaw: {yaw:+6.2f}° | "
                        f"V: {v_avg:+.3f} m/s (L: {vl:+.3f}, R: {vr:+.3f}) | "
                        f"Pin: {vbat:.2f}V | IMU: {status}   ",
                        end="",
                        flush=True,
                    )

                    if csv_writer:
                        csv_writer.writerow([f"{now:.3f}", uptime, f"{yaw:.2f}", f"{vl:.3f}", f"{vr:.3f}", f"{v_avg:.3f}", f"{vbat:.2f}", imu_ready])

    except KeyboardInterrupt:
        print("\n\nĐã dừng đọc!")
    finally:
        ser.close()
        if csv_file:
            csv_file.close()
            print(f"Đã lưu thành công các mẫu vào: {args.csv}")


if __name__ == "__main__":
    main()
