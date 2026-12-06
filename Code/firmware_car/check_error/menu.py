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
    print(" 6. 📝 Lái xe & Ghi dữ liệu hành trình ra file CSV (Record Trajectory CSV)")
    print(" 7. ❌ Thoát")
    print("=" * 68)


def main():
    while True:
        clear_screen()
        print_banner()
        choice = input("👉 Chọn chức năng [1 - 7]: ").strip()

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
        elif choice == "6":
            clear_screen()
            subprocess.run([sys.executable, str(DIR / "record_trajectory.py")])
            input("\n[Nhấn ENTER để quay lại Menu]")
        elif choice in ("7", "q", "exit"):
            print("\n👋 Đã thoát bộ công cụ đo kiểm.")
            break
        else:
            print("⚠️ Lựa chọn không hợp lệ, vui lòng chọn từ 1 đến 7.")


if __name__ == "__main__":
    main()
