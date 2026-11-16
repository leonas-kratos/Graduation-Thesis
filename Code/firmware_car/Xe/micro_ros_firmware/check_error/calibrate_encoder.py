#!/usr/bin/env python3
"""
Tool hiệu chỉnh Encoder và Vận tốc xe:
- Chế độ 1: Quay tay bánh xe N vòng (hoặc đẩy xe 1m) để đếm xung thực tế (tính CPR chuẩn).
- Chế độ 2: Xe tự chạy thử theo cự ly/thời gian và đo số xung, tính ra CPR hoặc Scale factor.
- Chế độ 3: Giám sát trực tiếp Realtime ($ENC, $TEL, $IMU).
"""
import argparse
import glob
import math
import os
import sys
import time

try:
    import serial
except ImportError:
    print("❌ Lỗi: Cần pyserial (python3 -m pip install pyserial)", file=sys.stderr)
    sys.exit(1)

WHEEL_RADIUS = 0.034  # m (34 mm)
WHEEL_CIRCUMFERENCE = 2 * math.pi * WHEEL_RADIUS  # ~ 0.2136 m

def find_robot_port(override=None):
    if override and os.path.exists(override):
        return override
    for p in ["/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0"]:
        if os.path.exists(p):
            return p
    return "/dev/ttyUSB0"

def monitor_stream(port, baud=1500000):
    print(f"📡 Đang kết nối tới xe qua {port} @ {baud}...")
    ser = serial.Serial(port, baudrate=baud, timeout=0.1)
    time.sleep(0.2)
    ser.reset_input_buffer()
    
    total_l = 0
    total_r = 0
    print("\n" + "="*70)
    print(" CHẾ ĐỘ GIÁM SÁT XUNG & VẬN TỐC THEO THỜI GIAN THỰC")
    print(" Hãy quay tay bánh xe hoặc đẩy xe đi 1 đoạn (bấm Ctrl+C để kết thúc)")
    print("="*70)
    print(f"{'V_L (m/s)':>10} | {'V_R (m/s)':>10} | {'V_IMU (mm/s)':>12} | {'Δ_L':>8} | {'Δ_R':>8} | {'TỔNG_L':>10} | {'TỔNG_R':>10}")
    print("-" * 75)
    
    try:
        while True:
            line = ser.readline().decode('ascii', errors='ignore').strip()
            if not line:
                continue
            if line.startswith("$ENC,"):
                parts = line.split(",")
                if len(parts) >= 3:
                    try:
                        dl, dr = int(parts[1]), int(parts[2])
                        total_l += dl
                        total_r += dr
                    except ValueError:
                        pass
            elif line.startswith("$TEL,"):
                parts = line.split(",")
                if len(parts) >= 3:
                    try:
                        vl, vr = float(parts[1]), float(parts[2])
                        v_mm = (vl + vr) * 500
                        print(f"{vl:>10.3f} | {vr:>10.3f} | {v_mm:>12.1f} | {dl:>8d} | {dr:>8d} | {total_l:>10d} | {total_r:>10d}", end="\r")
                    except Exception:
                        pass
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print(" KẾT QUẢ TỔNG HỢP SAU KHI DỪNG:")
        print(f" - Tổng số xung bánh trái: {total_l}")
        print(f" - Tổng số xung bánh phải: {total_r}")
        print("="*70)
        user_input = input("Nhập khoảng cách thực tế xe vừa đi được (mét), hoặc số vòng quay (v): ").strip().lower()
        if user_input.endswith('v'):
            try:
                revs = float(user_input[:-1].strip())
                if revs > 0:
                    cpr_l = abs(total_l) / revs
                    cpr_r = abs(total_r) / revs
                    cpr_avg = (cpr_l + cpr_r) / 2.0
                    print(f"➡️ Số vòng quay nhập vào: {revs:.3f} vòng")
                    print(f"🎯 CPR đo được: Bánh trái = {cpr_l:.1f} | Bánh phải = {cpr_r:.1f} | Trung bình = {cpr_avg:.1f}")
            except ValueError:
                print("❌ Giá trị số vòng quay không hợp lệ!")
        elif user_input:
            clean_str = user_input.replace('m', '').strip()
            try:
                dist = float(clean_str)
                if dist > 0:
                    revs = dist / WHEEL_CIRCUMFERENCE
                    cpr_l = abs(total_l) / revs
                    cpr_r = abs(total_r) / revs
                    cpr_avg = (cpr_l + cpr_r) / 2.0
                    print(f"➡️ Khoảng cách: {dist:.3f} m (Chu vi bánh: {WHEEL_CIRCUMFERENCE*1000:.1f} mm -> {revs:.3f} vòng)")
                    print(f"🎯 CPR đo được: Bánh trái = {cpr_l:.1f} | Bánh phải = {cpr_r:.1f} | Trung bình = {cpr_avg:.1f}")
                    print(f"💡 CPR khuyến nghị cấu hình: {round(cpr_avg)}")
            except ValueError:
                print("❌ Giá trị khoảng cách không hợp lệ!")
    finally:
        ser.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Hiệu chỉnh Encoder cho Robot AGV")
    parser.add_argument("--port", default=None, help="Cổng Serial STM32")
    parser.add_argument("--baud", type=int, default=1500000, help="Baudrate")
    args = parser.parse_args()
    port = find_robot_port(args.port)
    monitor_stream(port, args.baud)
