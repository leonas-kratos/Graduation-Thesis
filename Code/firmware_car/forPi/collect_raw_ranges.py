#!/usr/bin/env python3
"""
collect_raw_ranges.py
=====================
Thu thập dữ liệu thuần khoảng cách UWB, timestamp và odometry/IMU xe (nếu có kết nối robot).
Lưu file CSV phục vụ cho việc tuning offline thuật toán SF-MCC-UKF, EKF, LSE,...

Dữ liệu output:
timestamp, elapsed_sec, anchor_id, range_raw_3d, range_proj_2d, robot_v, robot_deg
(hoặc thêm CIR/PHY nếu bật flag --full)
"""

import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
from queue import Queue, Empty
import re
import sys
import threading
import time

from uwb_common import (
    load_anchor_setup, auto_detect_ports,
    RobotReader, CirReader, KeyboardTeleop,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS
)

def main():
    parser = argparse.ArgumentParser(description="Thu thập thuần dữ liệu khoảng cách UWB và timestamp.")
    parser.add_argument("--cir-port", default=None, help=f"Cổng CIR DWM1001 (mặc định: {DEFAULT_CIR_PORT})")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD)
    parser.add_argument("--robot-port", default=None, help=f"Cổng Robot STM32 (mặc định: {DEFAULT_ROBOT_PORT})")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD)
    parser.add_argument("--setup", default="setup.txt", help="File tọa độ Anchor (mặc định: setup.txt)")
    parser.add_argument("--height", type=float, default=1200.0, help="Độ cao chênh lệch Tag - Anchor (mm)")
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED, help="Vận tốc điều khiển xe (m/s)")
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN, help="Vận tốc góc quay (rad/s)")
    parser.add_argument("--out", default=None, help="Tên file CSV output")
    parser.add_argument("--full", action="store_true", help="Ghi thêm 50 CIR + 9 PHY metadata vào CSV")
    parser.add_argument("--no-robot", action="store_true", help="Chỉ thu UWB, không kết nối robot")
    args = parser.parse_args()

    # 1. Tọa độ Anchor
    setup_path = Path(args.setup)
    if not setup_path.exists():
        setup_path = Path(__file__).resolve().parent / args.setup
    anchors = load_anchor_setup(str(setup_path)) if setup_path.exists() else {}
    print("=" * 65)
    print("      THU THẬP DỮ LIỆU KHOẢNG CÁCH UWB & TIMESTAMP")
    print("=" * 65)
    if anchors:
        print(f"📍 Đã tải {len(anchors)} Anchors: {list(anchors.keys())}")
    else:
        print("⚠️ Cảnh báo: Không tìm thấy file tọa độ setup.txt (vẫn ghi range 3D bình thường)")

    # 2. Cổng Serial
    cir_port, robot_port = auto_detect_ports(args.cir_port, args.robot_port)
    if args.no_robot:
        robot_port = None

    stop_event = threading.Event()

    # 3. Kết nối DWM1001 UWB
    cir_q = Queue(maxsize=1000)
    print(f"🔌 Kết nối UWB Tag: {cir_port} @ {args.cir_baud}")
    cir_reader = CirReader(cir_port, args.cir_baud, cir_q, stop_event)
    cir_reader.start()

    # 4. Kết nối Robot STM32 (Teleop)
    robot_reader = None
    kb_teleop = None
    if robot_port:
        try:
            print(f"🚗 Kết nối Robot: {robot_port} @ {args.robot_baud}")
            robot_reader = RobotReader(port=robot_port, baud=args.robot_baud, stop_event=stop_event)
            robot_reader.start()
            kb_teleop = KeyboardTeleop(robot_reader, stop_event, speed=args.speed, turn=args.turn)
            kb_teleop.start()
        except Exception as e:
            print(f"⚠️ Không thể khởi động robot reader: {e}")
            robot_reader = None

    # 5. File CSV Output
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = args.out if args.out else f"raw_ranges_{ts_str}.csv"
    
    headers = ["timestamp", "elapsed_sec", "anchor_id", "range_raw_3d", "range_proj_2d", "robot_v", "robot_deg"]
    if args.full:
        headers += [f"cir_{i}" for i in range(N_CIR)] + [f"phy_{i}" for i in range(N_META_FIELDS)]

    f_out = open(out_csv, "w", newline="")
    writer = csv.writer(f_out)
    writer.writerow(headers)
    f_out.flush()

    print(f"💾 File lưu dữ liệu: {out_csv}")
    print("\n🎮 HƯỚNG DẪN ĐIỀU KHIỂN XE (nếu kết nối robot):")
    print("   [↑] / [W]: Tiến   | [↓] / [S]: Lùi")
    print("   [←] / [A]: Trái   | [→] / [D]: Phải")
    print("   [Space]: Dừng     | [Q]: Thoát & Lưu file\n")
    print(f"{'Thời gian':>8} | {'Anchor':>8} | {'Range 3D (mm)':>14} | {'Range 2D (mm)':>14} | {'V (m/s)':>8} | {'Góc (°)':>8}")
    print("-" * 75)

    start_time = None
    sample_count = 0
    anchor_stats = {}

    h_sq = args.height ** 2

    try:
        while not stop_event.is_set():
            try:
                recv_time, raw_line = cir_q.get(timeout=0.1)
            except Empty:
                continue

            clean = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean.split(",") if p.strip()]
            if len(parts) < 2:
                continue

            raw_aid = parts[0].strip().lower()
            m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
            if not m:
                continue
            aid = m.group(1)

            try:
                r3d = float(parts[1])
            except (ValueError, TypeError):
                continue

            if r3d <= 0.0:
                continue

            ts = recv_time
            if start_time is None:
                start_time = ts
            elapsed = ts - start_time

            # Hạ phẳng 2D theo chiều cao h
            r2d = math.sqrt(max(10.0, r3d * r3d - h_sq))

            # Lấy thông số xe
            v_robot = 0.0
            deg_robot = 0.0
            if robot_reader:
                v_robot, deg_robot, _ = robot_reader.get_latest()
                if v_robot is None: v_robot = 0.0
                if deg_robot is None: deg_robot = 0.0

            row = [f"{ts:.4f}", f"{elapsed:.4f}", aid, f"{r3d:.1f}", f"{r2d:.1f}", f"{v_robot:.2f}", f"{deg_robot:.2f}"]

            if args.full:
                meta_vals = parts[:N_META_FIELDS]
                cir_vals = parts[N_META_FIELDS:N_META_FIELDS + N_CIR]
                if len(cir_vals) < N_CIR:
                    cir_vals += ["0"] * (N_CIR - len(cir_vals))
                row += cir_vals
                row += meta_vals

            writer.writerow(row)
            sample_count += 1
            anchor_stats[aid] = anchor_stats.get(aid, 0) + 1

            if sample_count % 5 == 0:
                f_out.flush()
                print(f"{elapsed:>8.2f}s | {aid:>8} | {r3d:>14.1f} | {r2d:>14.1f} | {v_robot:>8.2f} | {deg_robot:>8.1f}", end="\r")

    except KeyboardInterrupt:
        print("\n\n🛑 Nhận tín hiệu dừng từ bàn phím...")
    finally:
        stop_event.set()
        f_out.flush()
        f_out.close()
        if kb_teleop:
            kb_teleop.stop()
        if robot_reader:
            robot_reader.send_stop()
        print("\n" + "=" * 65)
        print(f"✅ Đã thu thập xong {sample_count} mẫu!")
        print(f"📁 Dữ liệu đã lưu tại: {out_csv}")
        print("📊 Thống kê số mẫu theo từng Anchor:")
        for a, cnt in sorted(anchor_stats.items()):
            print(f"   - {a}: {cnt} mẫu")
        print("=" * 65)

if __name__ == "__main__":
    main()
