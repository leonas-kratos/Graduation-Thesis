#!/usr/bin/env python3
"""
Menu tương tác trung tâm kiểm tra sai số LiDAR và đánh giá SLAM xe AGV.
"""
import os
from pathlib import Path
import subprocess
import sys

DIR = Path(__file__).resolve().parent


def clear_screen():
    os.system("clear" if os.name == "posix" else "cls")


def print_banner():
    print("=" * 68)
    print("       BỘ CÔNG CỤ ĐO KIỂM SAI SỐ LIDAR & ĐÁNH GIÁ CHẤT LƯỢNG SLAM")
    print("=" * 68)
    print(" 1. 🎯 Đo sai số khoảng cách & độ rung tĩnh (Range Accuracy & Jitter)")
    print(" 2. 🩺 Kiểm tra sức khỏe toàn diện cảm biến LiDAR (LiDAR Health Check)")
    print(" 3. 🚗 Đo sai số trôi dạt khép vòng khi lái xe (Loop Closure Drift)")
    print(" 4. 📐 Đo sai số tỷ lệ kích thước bản đồ (Map Scale & Dimensions)")
    print(" 5. 🔄 Lái xe đi & Xe tự quay về vị trí/hướng cũ (Auto-Return Path Tracking)")
    print(" 6. 📝 Lái xe & Ghi dữ liệu hành trình ra file CSV (Record Trajectory CSV) [hoặc /boost]")
    print(" 7. ⚙️ Hiệu chỉnh Encoder & CPR xe (Calibrate Encoder / Wheel)")
    print(" 8. ❌ Thoát")
    print("=" * 68)


def main():
    # Hỗ trợ truyền tham số trực tiếp từ dòng lệnh (VD: python3 menu.py /boost)
    if len(sys.argv) > 1:
        arg = sys.argv[1].strip()
        if arg in ("view-log", "--view-log", "log", "/log", "/boost --view"):
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "record_trajectory.py"), "--view-log"])
            return
        elif arg == "6" or "boost" in arg.lower() or arg.startswith("6 "):
            clear_screen()
            extra = ["--boost"] if ("boost" in arg.lower()) else []
            subprocess.run([sys.executable, str(DIR / "record_trajectory.py")] + extra)
            return

    while True:
        clear_screen()
        print_banner()
        choice = input("👉 Chọn chức năng [1 - 7 hoặc /boost]: ").strip()

        if choice == "1":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "check_range_accuracy.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice == "2":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "check_lidar_health.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice == "3":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "check_loop_drift.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice == "4":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "check_map_scale.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice == "5":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "auto_return.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice in ("view-log", "--view-log", "log", "/log", "/boost --view"):
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "record_trajectory.py"), "--view-log"])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice == "6" or "boost" in choice.lower() or choice.startswith("6 "):
            clear_screen()
            extra = ["--boost"] if ("boost" in choice.lower()) else []
            subprocess.run([sys.executable, str(DIR / "record_trajectory.py")] + extra)
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice == "7":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "calibrate_encoder.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice in ("8", "q", "exit"):
            print("\n👋 Đã thoát bộ công cụ đo kiểm.")
            break
        else:
            print("⚠️ Lựa chọn không hợp lệ, vui lòng chọn từ 1 đến 7 hoặc /boost.")
            input("\n[Nhấn ENTER để thử lại]")


if __name__ == "__main__":
    main()
