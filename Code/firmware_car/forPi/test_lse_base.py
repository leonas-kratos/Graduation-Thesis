#!/usr/bin/env python3
"""
realtime_lse.py
===============
Định vị thời gian thực thuần LSE từ cự ly UWB 4 anchor chiếu xuống 2D.
Odometry và IMU chỉ được ghi log; không tham gia ước lượng vị trí.
Có điều khiển bàn phím, replay CSV và lưu quỹ đạo.
Bộ lọc EKF riêng nằm trong realtime_ekf.py.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
import re
import signal
import sys
import threading
import time

import numpy as np

from uwb_common import (
    load_anchor_setup, auto_detect_ports, resolve_file,
    RobotReader, CirReader, SimReaderThread, KeyboardTeleop, KeyboardListener,
    solve_linear_lse_4anchors, solve_lse_full,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS
)


class RealtimePureLSETracker:
    """Bộ định vị thuần hình học LSE (4-Anchor Multilateration từ cự ly UWB thô)."""
    def __init__(self, anchors, anchor_height: float = 1200.0):
        self.anchors = anchors
        self.anchor_keys = sorted(list(anchors.keys()))
        self.h = float(anchor_height)
        self.state = None
        self.initialized = False

    def project_3d_to_2d(self, r3d: float) -> float:
        r2 = r3d * r3d - self.h * self.h
        return float(np.sqrt(max(10.0, r2)))

    def process_cycle(self, cycle_t, v, deg, cycle_ranges_3d):
        raw_ranges_2d = {}
        for aid in self.anchor_keys:
            if aid not in cycle_ranges_3d:
                continue
            raw_ranges_2d[aid] = self.project_3d_to_2d(cycle_ranges_3d[aid])

        pos_lse = solve_lse_full(self.anchor_keys, self.anchors, raw_ranges_2d, init_pos=self.state)
        if pos_lse is not None:
            self.state = pos_lse.copy()
            self.initialized = True
        return self.state, self.state, raw_ranges_2d


def main():
    parser = argparse.ArgumentParser(
        description="Định vị thời gian thực thuần LSE (UWB thô, không lọc EKF)."
    )
    parser.add_argument("--cir-port", type=str, default=None, help=f"Cổng Serial UWB CIR (mặc định: {DEFAULT_CIR_PORT})")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD, help=f"Baudrate CIR ({DEFAULT_CIR_BAUD})")
    parser.add_argument("--robot-port", type=str, default=None, help=f"Cổng Robot STM32 (mặc định: {DEFAULT_ROBOT_PORT})")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD, help=f"Baudrate Robot ({DEFAULT_ROBOT_BAUD})")
    parser.add_argument("--no-robot", action="store_true", help="Chạy chế độ UWB độc lập (không cần xe robot)")
    parser.add_argument("--setup", type=str, default="setup.txt", help="File tọa độ Anchor (setup.txt)")
    parser.add_argument("--height", "-H", type=float, default=1200.0, help="Độ cao của các anchor so với Tag H (mm, mặc định 1200.0mm)")
    parser.add_argument("-o", "--output", type=str, default=None, help="Tên file CSV lưu kết quả tọa độ")
    parser.add_argument("--sim", type=str, default=None, help="File CSV để replay giả lập")
    parser.add_argument("--sim-fps", type=float, default=20.0, help="Tốc độ replay giả lập (Hz)")
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED, help=f"Vận tốc lái xe tiến/lùi (m/s, mặc định: {DEFAULT_TELEOP_SPEED})")
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN, help=f"Vận tốc lái xe xoay (rad/s, mặc định: {DEFAULT_TELEOP_TURN})")
    parser.add_argument("--no-teleop", action="store_true", help="Tắt tính năng điều khiển xe bằng bàn phím")
    args = parser.parse_args()

    if args.output:
        out_filename = args.output
    else:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_filename = f"lse_realtime_{timestamp_str}.csv"

    print("=" * 72)
    print("      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: THUẦN LSE")
    print(f"      📐 Độ cao Anchor Tag H : {args.height:.1f} mm | UWB thô + LSE hình học")
    print("=" * 72)

    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(list(anchors.keys()))
    print("[*] Tọa độ Anchor hệ quy chiếu:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: X = {p[0]:8.1f} mm ({p[0]/1000:5.2f} m), Y = {p[1]:8.1f} mm ({p[1]/1000:5.2f} m)")

    stop_event = threading.Event()
    cir_queue = Queue()

    sim_reader = None
    robot_reader = None
    cir_reader = None
    kb_teleop = None

    if args.sim:
        print(f"[*] Chế độ GIẢ LẬP: Replay từ {args.sim} ({args.sim_fps} Hz)...")
        sim_reader = SimReaderThread(args.sim, args.sim_fps, cir_queue, stop_event)
        sim_reader.start()
        time.sleep(0.3)
    else:
        if not args.no_robot:
            cir_port, robot_port = auto_detect_ports(args.cir_port, args.robot_port)
        else:
            cir_port = args.cir_port or DEFAULT_CIR_PORT
            robot_port = None

        cir_reader = CirReader(cir_port, args.cir_baud, cir_queue, stop_event)
        cir_reader.start()
        time.sleep(0.3)
        if not cir_reader.connected:
            print(f"❌ Lỗi mở cổng UWB CIR {cir_port}: {cir_reader.last_error}")
            sys.exit(1)
        print(f"✅ Đã kết nối UWB CIR   : {cir_port} @ {args.cir_baud} baud")

        if not args.no_robot and robot_port:
            robot_reader = RobotReader(robot_port, args.robot_baud, stop_event)
            robot_reader.start()
            time.sleep(0.3)
            if robot_reader.connected:
                print(f"✅ Đã kết nối Robot STM32: {robot_port} @ {args.robot_baud} baud")
                if not args.no_teleop:
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event, speed=args.speed, turn=args.turn)
                    robot_reader.kb_listener = kb_teleop
                    kb_teleop.start()
            else:
                print(f"⚠️ Không nhận được phản hồi từ Robot {robot_port}; chạy chế độ UWB độc lập.")
                robot_reader = None

    try:
        log_file = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        header = [
            "timestamp", "elapsed_sec",
            "X_LSE_mm", "Y_LSE_mm", "X_LSE_m", "Y_LSE_m",
            "robot_v", "robot_deg",
            "anchor_id", "range_raw_3d", "range_proj_2d"
        ] + [f"cir_{i}" for i in range(N_CIR)]
        csv_writer.writerow(header)
        log_file.flush()
        print(f"📁 Tệp CSV lưu dữ liệu  : {Path(out_filename).resolve()}")
    except Exception as e:
        print(f"❌ Không thể tạo file CSV: {e}")
        sys.exit(1)

    tracker = RealtimePureLSETracker(anchors, anchor_height=args.height)

    print("⏳ Đang nhận tín hiệu 4 Anchor để khóa vị trí ban đầu bằng 4-Anchor LSE (lấy mẫu trung bình)...")
    warmup_samples = {k: [] for k in anchor_keys}
    warmup_cycles_target = 15
    warmup_deadline = time.monotonic() + 4.0

    while time.monotonic() < warmup_deadline and not stop_event.is_set():
        try:
            recv_time, raw_line = cir_queue.get(timeout=0.1)
        except Empty:
            continue
        clean_line = raw_line.rstrip("|").strip()
        parts = [p.strip() for p in clean_line.split(",") if p.strip()]
        if len(parts) < 2:
            continue
        aid = parts[0].strip().lower()
        if aid not in anchors:
            continue
        try:
            rng_raw = float(parts[1])
            if 100.0 <= rng_raw <= 30000.0:
                warmup_samples[aid].append(rng_raw)
        except Exception:
            continue

        if all(len(warmup_samples[k]) >= warmup_cycles_target for k in anchor_keys):
            break

    avg_warmup_ranges = {k: float(np.mean(warmup_samples[k])) for k in anchor_keys if warmup_samples[k]}

    cur_pos, cur_lse, _ = tracker.process_cycle(
        cycle_t=time.time(),
        v=0.0,
        deg=0.0,
        cycle_ranges_3d=avg_warmup_ranges
    )
    print(f"🎯 ĐÃ KHÓA VỊ TRÍ XUẤT PHÁT (4-Anchor LSE): X = {cur_pos[0]:.1f} mm ({cur_pos[0]/1000.0:.3f} m), Y = {cur_pos[1]:.1f} mm ({cur_pos[1]/1000.0:.3f} m)")

    print("-" * 72)
    print("▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME: THUẦN LSE")
    if kb_teleop and kb_teleop.enabled:
        print("🕹️ ĐIỀU KHIỂN XE BẰNG BÀN PHÍM:")
        print(f"   [↑] / [W]: Tiến ({args.speed:.2f} m/s)   | [↓] / [S]: Lùi (-{args.speed:.2f} m/s)")
        print(f"   [←] / [A]: Xoay trái ({args.turn:.2f} rad/s) | [→] / [D]: Xoay phải (-{args.turn:.2f} rad/s)")
        print("   [+] / [-]: Tăng/Giảm tốc độ (±0.04) | [Space]: Phanh dừng khẩn cấp")
        print("   [Q] / [Ctrl+C]: Dừng xe và lưu file")
        print("   * Giữ phím để lái xe; thả phím xe tự hãm dừng sau 0.45s.")
    else:
        print("   Nhấn [Ctrl + C] bất kỳ lúc nào để dừng và lưu dữ liệu.")
    print("-" * 72)

    total_records = 0
    cycle_count = 0
    start_time = time.time()
    last_print = start_time

    curr_cycle_ranges = {}
    anchors_in_cycle = set()

    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Tín hiệu từ Robot: Đã hoàn thành lộ trình ($DONE)!")
                break

            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
                while cir_queue.qsize() > 8:
                    try:
                        recv_time, raw_line = cir_queue.get_nowait()
                    except Empty:
                        break
            except Empty:
                continue

            clean_line = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]
            if len(parts) < 2:
                continue

            raw_aid = parts[0].strip().lower()
            m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
            if not m:
                continue
            aid = m.group(1)
            if aid not in anchors:
                continue

            try:
                rng_raw = float(parts[1])
                if not (100.0 <= rng_raw <= 30000.0):
                    continue
                cir_vals = [0.0] * N_CIR
                if len(parts) >= N_META_FIELDS + N_CIR:
                    parsed_cir = []
                    for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                        try:
                            parsed_cir.append(float(int(x.rstrip("|").strip(), 16)))
                        except Exception:
                            parsed_cir.append(0.0)
                    cir_vals = parsed_cir
            except (ValueError, TypeError):
                continue

            cur_v, cur_deg = 0.0, 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            r2d = tracker.project_3d_to_2d(rng_raw)
            curr_cycle_ranges[aid] = rng_raw
            anchors_in_cycle.add(aid)

            if len(anchors_in_cycle) >= len(anchors):
                cur_pos, cur_lse, _ = tracker.process_cycle(
                    cycle_t=recv_time,
                    v=cur_v,
                    deg=cur_deg,
                    cycle_ranges_3d=curr_cycle_ranges
                )
                anchors_in_cycle.clear()
            elif cur_pos is None:
                cur_pos = tracker.state.copy()

            total_records += 1
            now = time.time()
            elapsed_sec = round(now - start_time, 4)

            lse_x = cur_lse[0] if cur_lse is not None else cur_pos[0]
            lse_y = cur_lse[1] if cur_lse is not None else cur_pos[1]

            row = [
                f"{recv_time:.4f}",
                f"{elapsed_sec:.4f}",
                f"{cur_pos[0]:.2f}",
                f"{cur_pos[1]:.2f}",
                f"{cur_pos[0]/1000.0:.4f}",
                f"{cur_pos[1]/1000.0:.4f}",
                f"{cur_v:.2f}",
                f"{cur_deg:.2f}",
                aid,
                f"{rng_raw:.1f}",
                f"{r2d:.1f}"
            ] + [int(round(c)) for c in cir_vals[:N_CIR]]
            csv_writer.writerow(row)

            if total_records % 10 == 0:
                log_file.flush()

            if now - last_print >= 0.2:
                last_print = now
                cycle_count += 1
                fps = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]

                x_mm = cur_pos[0]
                y_mm = cur_pos[1]
                x_m = x_mm / 1000.0
                y_m = y_mm / 1000.0

                lx_m = lse_x / 1000.0
                ly_m = lse_y / 1000.0

                teleop_tag = f"[{kb_teleop.get_status_str():^9}] " if kb_teleop and kb_teleop.enabled else ""

                print(
                    f"\r[{t_str}] [LSE #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
                    f"X: {x_mm:7.1f} mm ({x_m:5.2f} m)  |  "
                    f"Y: {y_mm:7.1f} mm ({y_m:5.2f} m)  |  "
                    f"LSE: ({lx_m:4.2f}m, {ly_m:4.2f}m)  |  "
                    f"V: {cur_v:4.1f}  Yaw: {cur_deg:5.1f}°  | Ghi: {total_records} mẫu ",
                    end="",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⚠️ Đã nhận tín hiệu dừng từ người dùng (Ctrl + C)...")
    except Exception as e:
        print(f"\n\n❌ Lỗi trong quá trình hoạt động: {e}", file=sys.stderr)
    finally:
        stop_event.set()
        if kb_teleop:
            try:
                kb_teleop.stop()
            except Exception:
                pass
        if robot_reader:
            try:
                robot_reader.send_stop()
                robot_reader.join(timeout=0.5)
            except Exception:
                pass
        if cir_reader:
            try:
                cir_reader.join(timeout=0.5)
            except Exception:
                pass
        if sim_reader:
            try:
                sim_reader.join(timeout=0.5)
            except Exception:
                pass

        if log_file:
            log_file.flush()
            log_file.close()

        duration = time.time() - start_time
        print("=" * 72)
        print("              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU ĐỊNH VỊ BASELINE PURE LSE")
        print("=" * 72)
        print(f"• Đường dẫn file CSV       : {Path(out_filename).resolve()}")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {duration:.2f} giây ({total_records/max(0.1, duration):.1f} Hz)")
        print(f"• Tọa độ LSE kết thúc      : X = {cur_pos[0]:+.1f} mm ({cur_pos[0]/1000.0:+.3f} m)")
        print(f"                             Y = {cur_pos[1]:+.1f} mm ({cur_pos[1]/1000.0:+.3f} m)")
        if cur_lse is not None:
            print(f"• Tọa độ LSE (4-Anchor)    : X = {cur_lse[0]:+.1f} mm ({cur_lse[0]/1000.0:+.3f} m)")
            print(f"                             Y = {cur_lse[1]:+.1f} mm ({cur_lse[1]/1000.0:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
