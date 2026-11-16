#!/usr/bin/env python3
"""
realtime_lse.py  –  LSE thuần hình học, cập nhật từng measurement
==================================================================
Mỗi khi nhận được khoảng cách từ BẤT KỲ anchor nào, LSE được giải lại
bằng tất cả khoảng cách đã có (window mới nhất cho mỗi anchor).

Không còn "chờ đủ 4 anchor" mới cập nhật:
  - Khởi động nhanh hơn (chỉ cần ≥ 3 anchor).
  - Vị trí cập nhật liên tục ở tốc độ UWB đầy đủ (~4 Hz × N_anchors).

Không có tham số Q / R nào cần chỉnh.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
import re
import sys
import threading
import time

import numpy as np

from uwb_common import (
    load_anchor_setup, auto_detect_ports, resolve_file,
    RobotReader, CirReader, SimReaderThread, KeyboardTeleop,
    solve_linear_lse_4anchors, solve_lse_full,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS
)

# ───────────────────────────────────────────────────────────────────────────
#  LSE Tracker – cập nhật mỗi measurement, không batch theo chu kỳ
# ───────────────────────────────────────────────────────────────────────────
class RealtimePureLSETracker:
    """
    Multilateration thuần LSE, cập nhật mỗi khi có 1 khoảng cách mới.

    Luồng xử lý:
      1. Nhận r_3d từ anchor i  →  chiếu xuống r_2d (loại bỏ độ cao h).
      2. Lưu r_2d vào bảng latest_r2d[anchor_id].
      3. Nếu ≥ min_anchors anchor đã có dữ liệu → giải Linear LSE + GN refine.
      4. Trả về ước lượng X, Y mới nhất.

    Không có Q, R, không có trạng thái ẩn – hoàn toàn hình học.
    """

    def __init__(self, anchors: dict, anchor_height: float = 1200.0,
                 min_anchors: int = 3):
        self.anchors = anchors
        self.anchor_keys = sorted(anchors.keys())
        self.h = float(anchor_height)
        self.min_anchors = max(2, min_anchors)

        # Bảng lưu khoảng cách 2D mới nhất cho mỗi anchor
        self.latest_r2d: dict[str, float] = {}

        self.state: np.ndarray | None = None   # [X, Y] mm
        self.initialized = False

    # ------------------------------------------------------------------
    def project_3d_to_2d(self, r3d: float) -> float:
        """r_3D → r_2D bằng cách loại bỏ thành phần độ cao h."""
        r2 = r3d * r3d - self.h * self.h
        return float(np.sqrt(max(1.0, r2)))   # floor 1 mm tránh sqrt âm

    # ------------------------------------------------------------------
    def process_measurement(self, timestamp: float, aid: str,
                            r3d: float, v: float = 0.0, deg: float = 0.0):
        """
        Xử lý MỘT khoảng cách mới từ anchor `aid`.

        Parameters
        ----------
        timestamp : thời điểm đo (giây, epoch)
        aid       : anchor ID (vd "0x1001")
        r3d       : khoảng cách 3D thô từ UWB (mm)
        v, deg    : odometry / IMU – không dùng trong LSE, chỉ log

        Returns
        -------
        pos       : np.ndarray [X, Y] mm hoặc None nếu chưa đủ anchor
        r2d       : float – khoảng cách 2D vừa chiếu
        ranges_2d : dict {aid: r2d} toàn bộ bảng hiện có
        """
        r2d = self.project_3d_to_2d(r3d)
        self.latest_r2d[aid] = r2d

        available = {k: v for k, v in self.latest_r2d.items() if k in self.anchors}
        if len(available) < self.min_anchors:
            return self.state, r2d, dict(self.latest_r2d)

        # Giải LSE với tất cả anchor đã có
        pos = solve_lse_full(
            self.anchor_keys, self.anchors, available,
            init_pos=self.state
        )

        if pos is not None and np.isfinite(pos).all():
            self.state = pos.copy()
            self.initialized = True

        return self.state, r2d, dict(self.latest_r2d)


# ───────────────────────────────────────────────────────────────────────────
#  MAIN
# ───────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Định vị realtime LSE – cập nhật mỗi measurement, không batch."
    )
    parser.add_argument("--cir-port",   type=str, default=None)
    parser.add_argument("--cir-baud",   type=int, default=DEFAULT_CIR_BAUD)
    parser.add_argument("--robot-port", type=str, default=None)
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD)
    parser.add_argument("--no-robot",   action="store_true")
    parser.add_argument("--setup",      type=str, default="setup.txt")
    parser.add_argument("--height", "-H", type=float, default=1200.0,
                        help="Độ cao anchor so với tag (mm)")
    parser.add_argument("--min-anchors", type=int, default=3,
                        help="Số anchor tối thiểu để giải LSE (mặc định 3)")
    parser.add_argument("-o", "--output", type=str, default=None)
    parser.add_argument("--sim",        type=str, default=None)
    parser.add_argument("--sim-fps",    type=float, default=20.0)
    parser.add_argument("--speed",      type=float, default=DEFAULT_TELEOP_SPEED)
    parser.add_argument("--turn",       type=float, default=DEFAULT_TELEOP_TURN)
    parser.add_argument("--no-teleop",  action="store_true")
    args = parser.parse_args()

    out_filename = args.output or f"lse_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    print("=" * 72)
    print("      🚀 ĐỊNH VỊ REALTIME: THUẦN LSE (per-measurement)")
    print(f"      📐 H = {args.height:.0f} mm | Min anchors = {args.min_anchors}")
    print("      ℹ️  Không có tham số Q/R – hoàn toàn hình học")
    print("=" * 72)

    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(anchors.keys())
    print("[*] Anchor:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: ({p[0]/1000:.2f} m, {p[1]/1000:.2f} m)")

    stop_event = threading.Event()
    cir_queue  = Queue()

    sim_reader = robot_reader = cir_reader = kb_teleop = None

    if args.sim:
        print(f"[*] GIẢ LẬP từ {args.sim} @ {args.sim_fps} Hz")
        sim_reader = SimReaderThread(args.sim, args.sim_fps, cir_queue, stop_event)
        sim_reader.start()
        time.sleep(0.3)
    else:
        if args.no_robot:
            cir_port  = args.cir_port or DEFAULT_CIR_PORT
            robot_port = None
        else:
            cir_port, robot_port = auto_detect_ports(args.cir_port, args.robot_port)

        cir_reader = CirReader(cir_port, args.cir_baud, cir_queue, stop_event)
        cir_reader.start()
        time.sleep(0.3)
        if not cir_reader.connected:
            print(f"❌ Lỗi mở cổng CIR {cir_port}: {cir_reader.last_error}")
            sys.exit(1)
        print(f"✅ UWB CIR: {cir_port} @ {args.cir_baud}")

        if robot_port:
            robot_reader = RobotReader(robot_port, args.robot_baud, stop_event)
            robot_reader.start()
            time.sleep(0.3)
            if robot_reader.connected:
                print(f"✅ Robot  : {robot_port} @ {args.robot_baud}")
                if not args.no_teleop:
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event,
                                               speed=args.speed, turn=args.turn)
                    robot_reader.kb_listener = kb_teleop
                    kb_teleop.start()
            else:
                print(f"⚠️  Robot không phản hồi – chạy UWB độc lập.")
                robot_reader = None

    # CSV
    try:
        log_file   = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        csv_writer.writerow([
            "timestamp", "elapsed_sec",
            "X_LSE_mm", "Y_LSE_mm", "X_LSE_m", "Y_LSE_m",
            "robot_v", "robot_deg",
            "anchor_id", "range_raw_3d", "range_proj_2d",
            "n_anchors_used",
        ] + [f"cir_{i}" for i in range(N_CIR)])
        log_file.flush()
        print(f"📁 CSV: {Path(out_filename).resolve()}")
    except Exception as e:
        print(f"❌ Không tạo được CSV: {e}")
        sys.exit(1)

    tracker = RealtimePureLSETracker(
        anchors, anchor_height=args.height, min_anchors=args.min_anchors
    )

    print("-" * 72)
    print("▶️  BẮT ĐẦU – cập nhật vị trí mỗi khi nhận 1 khoảng cách")
    if kb_teleop and kb_teleop.enabled:
        print("🕹️  W/S: tiến/lùi  A/D: xoay  Space: dừng  Q/Ctrl+C: thoát")
    else:
        print("   Ctrl+C để dừng.")
    print("-" * 72)

    total_records = 0
    start_time    = time.time()
    last_print    = start_time

    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Robot báo hoàn thành lộ trình.")
                break

            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
            except Empty:
                continue

            # ── Phân tích frame ──────────────────────────────────────────
            clean = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean.split(",") if p.strip()]
            if len(parts) != N_META_FIELDS + N_CIR:
                continue

            m = re.search(r"(0x[0-9a-f]{4})$", parts[0].strip().lower())
            if not m:
                continue
            aid = m.group(1)
            if aid not in anchors:
                continue

            try:
                rng_raw = float(parts[1])
                if not (100.0 <= rng_raw <= 30000.0):
                    continue
                cir_vals = []
                ok = True
                for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                    hx = x.rstrip("|").strip()
                    if len(hx) > 4:
                        ok = False; break
                    try:
                        v = int(hx, 16)
                        if not (0 <= v <= 65535):
                            ok = False; break
                        cir_vals.append(float(v))
                    except ValueError:
                        ok = False; break
                if not ok or len(cir_vals) != N_CIR:
                    continue
            except (ValueError, TypeError):
                continue

            cur_v = cur_deg = 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            # ── Cập nhật LSE ─────────────────────────────────────────────
            pos, r2d, ranges_2d = tracker.process_measurement(
                recv_time, aid, rng_raw, cur_v, cur_deg
            )

            total_records += 1
            now        = time.time()
            elapsed    = round(now - start_time, 4)

            # Ghi CSV dù chưa có pos (ghi NaN để không mất dữ liệu raw)
            x_mm = pos[0] if pos is not None else float("nan")
            y_mm = pos[1] if pos is not None else float("nan")
            csv_writer.writerow([
                f"{recv_time:.4f}", f"{elapsed:.4f}",
                f"{x_mm:.2f}", f"{y_mm:.2f}",
                f"{x_mm/1000:.4f}", f"{y_mm/1000:.4f}",
                f"{cur_v:.2f}", f"{cur_deg:.2f}",
                aid, f"{rng_raw:.1f}", f"{r2d:.1f}",
                len(ranges_2d),
            ] + [int(round(c)) for c in cir_vals])

            if total_records % 10 == 0:
                log_file.flush()

            if now - last_print >= 0.2:
                last_print = now
                fps = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]
                n_a   = len(tracker.latest_r2d)
                init  = "✓" if tracker.initialized else "…"

                teleop = (f"[{kb_teleop.get_status_str():^9}] "
                          if kb_teleop and kb_teleop.enabled else "")

                x_str = f"{x_mm:7.1f} mm ({x_mm/1000:5.3f} m)" if pos is not None else "       ---"
                y_str = f"{y_mm:7.1f} mm ({y_mm/1000:5.3f} m)" if pos is not None else "       ---"

                print(
                    f"\r[{t_str}] {init} [{fps:4.1f}Hz] {teleop}"
                    f"X:{x_str}  Y:{y_str}  "
                    f"anchors:{n_a}/{len(anchor_keys)}  #{total_records}",
                    end="", flush=True
                )

    except KeyboardInterrupt:
        print("\n⚠️  Ctrl+C – dừng.")
    except Exception as e:
        print(f"\n❌ Lỗi: {e}", file=sys.stderr)
    finally:
        stop_event.set()
        for obj in (kb_teleop, robot_reader, cir_reader, sim_reader):
            if obj is None:
                continue
            try:
                if hasattr(obj, "stop"):
                    obj.stop()
                if hasattr(obj, "send_stop"):
                    obj.send_stop()
                obj.join(timeout=0.5)
            except Exception:
                pass
        log_file.flush()
        log_file.close()

        dur = time.time() - start_time
        pos = tracker.state
        print("=" * 72)
        print("              🎉 HOÀN THÀNH – THUẦN LSE (per-measurement)")
        print("=" * 72)
        print(f"• CSV          : {Path(out_filename).resolve()}")
        print(f"• Tổng mẫu     : {total_records}  |  Thời gian: {dur:.1f}s  ({total_records/max(0.1,dur):.1f} Hz)")
        if pos is not None:
            print(f"• Vị trí cuối  : X={pos[0]:+.1f} mm  Y={pos[1]:+.1f} mm")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
