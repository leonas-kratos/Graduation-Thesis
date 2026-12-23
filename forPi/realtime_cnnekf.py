#!/usr/bin/env python3
"""
realtime_cnnekf.py
==================
Chương trình định vị thời gian thực bằng phương pháp đối chuẩn CNN-EKF:
  (Tiny 1D-CNN Range Bias Correction + Consensus Adaptive Covariance + EKF)
  - Đầu vào: Đặc trưng 57D (50 CIR + 7 PHY) từ DWM1001 UWB + Odometry/IMU từ STM32.
  - Chiếu Pythagoras 2D: h = 1200mm (r_2D = sqrt(max(10, r_3D^2 - h^2))).
  - Khởi tạo tức thì: Linear LSE 4 Anchor (đối xứng C(4,2) = 6 pt) + tinh chỉnh phi tuyến,
    khóa vị trí ban đầu ngay tại chu kỳ đầu tiên (không độ trễ, không trôi ở tâm phòng).
  - Tầng AI: Pure NumPy Tiny 1D-CNN (57D) ước lượng Range Bias b̂_i và phân loại p_LOS.
  - Tầng Covariance: Ma trận phương sai đo thích nghi:
      R_ik = R_base * γ_LOS * γ_GDOP * γ_NIS
  - Tầng Sensor Fusion: EKF kết hợp Odometry bánh xe (robot_V) + góc IMU (robot_deg).
  - Không có tầng tối ưu đồ thị nhân tố FGO cửa sổ trượt (để đối chuẩn với FGO-EKF).
  - Đầu ra: In nổi bật X: ... mm, Y: ... mm theo thời gian thực.
  - Tự động lưu toàn bộ dữ liệu vào file CSV đến khi người dùng ấn Ctrl+C để dừng thu mẫu.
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
    TinyCNNNumpyEngine, compute_gdop,
    solve_linear_lse_4anchors, solve_lse_full,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS, CLASS_NAMES
)


class RealtimeCNNEKFTracker:
    """Bộ lọc định vị CNN-EKF thời gian thực (Tiny 1D-CNN + Adaptive EKF)."""
    def __init__(self, anchors, anchor_height: float = 1200.0, use_classification: bool = True):
        self.anchors = anchors
        self.anchor_keys = sorted(list(anchors.keys()))
        self.anchor_height = float(anchor_height)
        self.use_classification = bool(use_classification)
        self.state = np.mean(list(anchors.values()), axis=0).astype(np.float64)
        self.P = np.eye(2) * 200.0
        self.Q_base = np.eye(2) * 10.0
        self.R_base = 120.0 ** 2
        self.last_ts = None
        self.initialized = False

    def initialize(self, init_pos: np.ndarray, timestamp: float = None):
        """Khóa vị trí ban đầu bằng nghiệm LSE 4-Anchor ngay lập tức."""
        self.state = np.array(init_pos, dtype=np.float64).copy()
        self.P = np.eye(2) * 200.0
        self.last_ts = timestamp if timestamp is not None else time.time()
        self.initialized = True

    def project_3d_to_2d(self, r_3d: float) -> float:
        """Hạ cự ly đo 3D về mặt phẳng ngang 2D theo chiều cao anchor h (Pythagoras)."""
        r2d_sq = float(r_3d) ** 2 - self.anchor_height ** 2
        return float(np.sqrt(max(10.0, r2d_sq)))

    def predict(self, v, deg, now=None):
        if now is None:
            now = time.time()
        dt = np.clip(now - self.last_ts, 0.005, 0.5) if self.last_ts else 0.05
        self.last_ts = now

        if v is not None and deg is not None and abs(v) > 0.05:
            theta = np.radians(deg)
            dx = v * np.cos(theta) * dt
            dy = v * np.sin(theta) * dt
            self.state = self.state + np.array([dx, dy])
            v_scale = 1.0 + (v / 100.0) ** 2
            Q_k = self.Q_base * v_scale * (dt / 0.05)
        else:
            Q_k = self.Q_base * 4.0 * (dt / 0.05)

        self.P = self.P + Q_k
        return self.state.copy(), self.P.copy()

    def update_sequential(self, corr_ranges_2d, plos_dict, gdop):
        """Cập nhật EKF tuần tự trên từng anchor với phương sai thích nghi."""
        chi2_thresh = 3.841
        c_weights = {}

        # 1. Tính trọng số kiểm định độ dư (NIS Gating)
        for aid in self.anchor_keys:
            if aid not in corr_ranges_2d:
                continue
            r_corr = corr_ranges_2d[aid]
            pa = self.anchors[aid]
            diff = self.state - pa
            d = float(np.linalg.norm(diff))
            if d < 1e-4:
                c_weights[aid] = 1.0
                continue
            H = (diff / d).reshape(1, 2)
            y_res = r_corr - d
            S_sc = float((H @ self.P @ H.T + self.R_base)[0, 0])
            nis = (y_res ** 2) / max(1e-4, S_sc)
            c_factor = 1.0 if nis <= chi2_thresh else (chi2_thresh / nis)
            c_weights[aid] = float(np.clip(c_factor, 0.02, 1.0))

        # 2. Cập nhật theo thứ tự ưu tiên độ tin cậy đồng thuận cao nhất
        sorted_aids = sorted([a for a in self.anchor_keys if a in corr_ranges_2d],
                             key=lambda a: c_weights.get(a, 0.5), reverse=True)

        for aid in sorted_aids:
            pa = self.anchors[aid]
            diff = self.state - pa
            d = float(np.linalg.norm(diff))
            if d < 1e-4:
                continue

            H = (diff / d).reshape(1, 2)
            z = corr_ranges_2d[aid]
            y_res = z - d

            # Phương sai đo thích nghi chuẩn Luận văn (Chi-square NIS Consensus + NLOS Classification)
            c_factor = c_weights.get(aid, 1.0)
            if self.use_classification:
                p_los = float(plos_dict.get(aid, 0.5))
                gamma_los = 1.0 + 3.0 * (1.0 - p_los)
            else:
                gamma_los = 1.0
            R_k = self.R_base * gamma_los / max(1e-3, c_factor)

            S = H @ self.P @ H.T + R_k
            K = self.P @ H.T / max(1e-4, S[0, 0])

            self.state = self.state + (K * y_res).flatten()
            self.P = (np.eye(2) - K @ H) @ self.P

        return self.state.copy()

    def process_cycle(self, cycle_t, v, deg, cycle_ranges_3d, cycle_biases, cycle_plos):
        """Xử lý 1 chu kỳ UWB qua CNN-EKF."""
        raw_ranges_2d = {}
        corr_ranges_2d = {}
        for aid in self.anchor_keys:
            if aid not in cycle_ranges_3d:
                continue
            r3d = cycle_ranges_3d[aid]
            r2d = self.project_3d_to_2d(r3d)
            raw_ranges_2d[aid] = r2d
            b_hat = cycle_biases.get(aid, 0.0)
            corr_ranges_2d[aid] = max(10.0, r2d - b_hat)

        # Giải LSE với cự ly đã hiệu chỉnh bias CNN (CNN-corrected ranges)
        pos_lse = solve_lse_full(self.anchor_keys, self.anchors, corr_ranges_2d)

        if not self.initialized:
            if pos_lse is not None:
                self.initialize(pos_lse, timestamp=cycle_t)
            return self.state.copy(), pos_lse, corr_ranges_2d

        # 1. Dự báo EKF
        self.predict(v, deg, now=cycle_t)

        # 2. Tính GDOP
        gdop = compute_gdop(self.state, self.anchor_keys, self.anchors)

        # 3. Cập nhật EKF
        pos_cnn = self.update_sequential(corr_ranges_2d, cycle_plos, gdop)

        return pos_cnn, pos_lse, corr_ranges_2d


def main():
    parser = argparse.ArgumentParser(
        description="Định vị thời gian thực CNN-EKF (Tiny 1D-CNN + 4-Anchor LSE + Sensor Fusion EKF)."
    )
    parser.add_argument("--cir-port", type=str, default=None, help=f"Cổng Serial UWB CIR (mặc định: {DEFAULT_CIR_PORT})")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD, help=f"Baudrate CIR ({DEFAULT_CIR_BAUD})")
    parser.add_argument("--robot-port", type=str, default=None, help=f"Cổng Robot STM32 (mặc định: {DEFAULT_ROBOT_PORT})")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD, help=f"Baudrate Robot ({DEFAULT_ROBOT_BAUD})")
    parser.add_argument("--no-robot", action="store_true", help="Chạy chế độ UWB độc lập (không cần xe robot)")
    parser.add_argument("--model", type=str, default="fgo_ekf_weights_numpy_2head_frozen.npz", help="File trọng số Tiny CNN 2 nhánh (.npz)")
    parser.add_argument("--setup", type=str, default="setup.txt", help="File tọa độ Anchor (setup.txt)")
    parser.add_argument("--height", "-H", type=float, default=1200.0, help="Độ cao của các anchor so với Tag H (mm, mặc định 1200.0mm)")
    parser.add_argument("-o", "--output", type=str, default=None, help="Tên file CSV lưu kết quả tọa độ")
    parser.add_argument("--sim", type=str, default=None, help="File CSV để replay giả lập")
    parser.add_argument("--sim-fps", type=float, default=20.0, help="Tốc độ replay giả lập (Hz)")
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED, help=f"Vận tốc lái xe tiến/lùi (m/s, mặc định: {DEFAULT_TELEOP_SPEED})")
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN, help=f"Vận tốc lái xe xoay (rad/s, mặc định: {DEFAULT_TELEOP_TURN})")
    parser.add_argument("--turn-pulse", type=float, default=0.65, help="Thời lượng giữ lệnh xoay (giây, mặc định 0.65s giống make terminal)")
    parser.add_argument("--no-teleop", action="store_true", help="Tắt tính năng điều khiển xe bằng bàn phím")
    parser.add_argument("--no-classify", action="store_true", help="Chạy chế độ chỉ hồi quy Bias (Regression Only), bỏ qua nhánh phân loại NLOS (Ablation w/o Classification)")
    parser.add_argument("--ui-telemetry-host", type=str, default="100.68.95.86", help="IP máy tính nhận Telemetry UDP (mặc định: 100.68.95.86)")
    parser.add_argument("--ui-telemetry-port", type=int, default=9876, help="Port UDP máy tính nhận Telemetry (mặc định: 9876)")
    args = parser.parse_args()

    if args.output:
        out_filename = args.output
    else:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_filename = f"cnn_ekf_realtime_{timestamp_str}.csv"

    print("=" * 72)
    print("      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: CNN-EKF (TINY 1D-CNN + SF-EKF)")
    print(f"      📐 Độ cao Anchor Tag H : {args.height:.1f} mm | Model: {args.model}")
    print("=" * 72)

    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(list(anchors.keys()))
    print("[*] Tọa độ Anchor hệ quy chiếu:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: X = {p[0]:8.1f} mm ({p[0]/1000:5.2f} m), Y = {p[1]:8.1f} mm ({p[1]/1000:5.2f} m)")

    print("[*] Đang nạp mô hình Tiny 1D-CNN (Pure NumPy Engine)...")
    try:
        model_path = resolve_file(args.model)
        ai_engine = TinyCNNNumpyEngine(model_path)
        print(f"[+] Mô hình Tiny 1D-CNN sẵn sàng từ: {model_path} (Inference ~0.05ms, RAM < 20MB).")
    except Exception as e:
        print(f"[-] Lỗi nạp mô hình Tiny CNN: {e}")
        sys.exit(1)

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
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event, speed=args.speed, turn=args.turn, turn_pulse_duration=args.turn_pulse)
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
            "X_CNNEKF_mm", "Y_CNNEKF_mm", "X_CNNEKF_m", "Y_CNNEKF_m",
            "X_LSE_mm", "Y_LSE_mm",
            "robot_v", "robot_deg",
            "anchor_id", "range_raw_3d", "range_proj_2d", "bias_hat", "range_corr_2d",
            "p_los", "class_pred"
        ] + [f"cir_{i}" for i in range(N_CIR)]
        csv_writer.writerow(header)
        log_file.flush()
        print(f"📁 Tệp CSV lưu dữ liệu  : {Path(out_filename).resolve()}")
    except Exception as e:
        print(f"❌ Không thể tạo file CSV: {e}")
        sys.exit(1)

    tracker = RealtimeCNNEKFTracker(anchors, anchor_height=args.height, use_classification=not args.no_classify)

    print("⏳ Đang nhận tín hiệu 4 Anchor để khóa vị trí ban đầu bằng 4-Anchor LSE...")
    warmup_ranges = {}
    warmup_biases = {}
    warmup_plos = {}
    warmup_deadline = time.monotonic() + 5.0

    while time.monotonic() < warmup_deadline and not stop_event.is_set():
        try:
            recv_time, raw_line = cir_queue.get(timeout=0.1)
        except Empty:
            continue
        clean_line = raw_line.rstrip("|").strip()
        parts = [p.strip() for p in clean_line.split(",") if p.strip()]
        if len(parts) < N_META_FIELDS:
            continue
        aid = parts[0].strip().lower()
        if aid not in anchors:
            continue
        try:
            rng_raw = float(parts[1])
            fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
            std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
            cir_vals = [float(int(x.rstrip("|").strip(), 16)) if x.rstrip("|").strip() else 0.0
                        for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]]
            if len(cir_vals) < N_CIR:
                cir_vals.extend([0.0] * (N_CIR - len(cir_vals)))
            feat = np.array(cir_vals[:N_CIR] + [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw], dtype=np.float32)
            bias_hat, probs = ai_engine.predict(feat)
            if not np.isfinite(bias_hat): bias_hat = 0.0
            bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))
            if probs is not None:
                p_los = float(probs[0])
            else:
                z_bias = float(np.clip((bias_hat - 200.0) / 75.0, -15.0, 15.0))
                p_los = float(np.clip(1.0 / (1.0 + np.exp(z_bias)), 0.05, 0.95))
            warmup_ranges[aid] = rng_raw
            warmup_biases[aid] = bias_hat
            warmup_plos[aid] = p_los
        except Exception:
            continue

        if len(warmup_ranges) >= len(anchor_keys):
            break

    cur_pos, cur_lse, _ = tracker.process_cycle(
        cycle_t=time.time(),
        v=0.0,
        deg=0.0,
        cycle_ranges_3d=warmup_ranges,
        cycle_biases=warmup_biases,
        cycle_plos=warmup_plos
    )
    if robot_reader:
        robot_reader.reset_yaw_zero()
    print(f"🎯 ĐÃ KHÓA VỊ TRÍ XUẤT PHÁT (4-Anchor LSE): X = {cur_pos[0]:.1f} mm ({cur_pos[0]/1000.0:.3f} m), Y = {cur_pos[1]:.1f} mm ({cur_pos[1]/1000.0:.3f} m)")
    print("🧭 ĐÃ RESET GÓC HƯỚNG YAW VỀ 0.0° (Khóa mốc hướng xuất phát theo bản đồ)")

    print("-" * 72)
    print("▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME: CNN-EKF")
    if kb_teleop and kb_teleop.enabled:
        print("🕹️ ĐIỀU KHIỂN XE BẰNG BÀN PHÍM:")
        print(f"   [↑] / [W]: Tiến ({kb_teleop.speed:.2f} m/s)   | [↓] / [S]: Lùi (-{kb_teleop.speed:.2f} m/s)")
        print(f"   [←] / [A]: Xoay trái nhấp ({kb_teleop.turn_pulse_duration*1000:.0f}ms/nhịp) | [→] / [D]: Xoay phải nhấp")
        print("   [+] / [-]: Tăng/Giảm tốc độ tiến (±0.04) | [[] / []]: Tăng/Giảm nhịp xoay (±20ms)")
        print("   [Z] / [0]: Reset góc Yaw về 0.0° | [Space]: Phanh dừng khẩn cấp")
        print("   [Q] / [Ctrl+C]: Dừng xe và lưu file")
        print("   * Giữ phím để lái; nhấp phím [A]/[D] để xoay từng góc nhỏ căn hướng chuẩn xác.")
    else:
        print("   Nhấn [Ctrl + C] bất kỳ lúc nào để dừng và lưu dữ liệu.")
    print("-" * 72)

    total_records = 0
    cycle_count = 0
    start_time = time.time()
    last_print = start_time

    total_ai_time_ms = 0.0
    total_sample_time_ms = 0.0
    ekf_cycles_count = 0
    total_ekf_time_ms = 0.0

    curr_cycle_ranges = {}
    curr_cycle_biases = {}
    curr_cycle_plos = {}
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
            if len(parts) != N_META_FIELDS + N_CIR:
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
                fp_idx = float(parts[2])
                fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
                std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
                cir_vals = []
                is_valid = True
                for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                    clean_hex = x.rstrip("|").strip()
                    if len(clean_hex) > 4:
                        is_valid = False
                        break
                    try:
                        val = int(clean_hex, 16)
                        if not (0 <= val <= 65535):
                            is_valid = False
                            break
                        cir_vals.append(float(val))
                    except ValueError:
                        is_valid = False
                        break
                if not is_valid or len(cir_vals) != N_CIR:
                    continue
            except (ValueError, TypeError):
                continue

            cur_v, cur_deg = 0.0, 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            phy_vec = [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw]
            feat_57d = np.array(cir_vals[:N_CIR] + phy_vec, dtype=np.float32)

            t_sample_start = time.perf_counter()

            t_ai_0 = time.perf_counter()
            bias_hat, probs = ai_engine.predict(feat_57d)
            t_ai_1 = time.perf_counter()
            t_ai_ms = (t_ai_1 - t_ai_0) * 1000.0

            if not np.isfinite(bias_hat):
                bias_hat = 0.0
            bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))
            if probs is not None:
                cls_idx = int(np.argmax(probs))
                p_los = float(probs[0])
                state_str = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"Class_{cls_idx}"
            else:
                # Tính xác suất LOS động dựa trên độ lớn Bias ước lượng từ Tiny CNN:
                z_bias = float(np.clip((bias_hat - 200.0) / 75.0, -15.0, 15.0))
                p_los = float(np.clip(1.0 / (1.0 + np.exp(z_bias)), 0.05, 0.95))
                if p_los >= 0.70:
                    state_str = "LOS"
                elif p_los >= 0.35:
                    state_str = "NLOS (Board)"
                else:
                    state_str = "NLOS (Table)"

            r2d = tracker.project_3d_to_2d(rng_raw)
            rng_corr_2d = max(10.0, r2d - bias_hat)

            curr_cycle_ranges[aid] = rng_raw
            curr_cycle_biases[aid] = bias_hat
            curr_cycle_plos[aid] = p_los
            anchors_in_cycle.add(aid)

            t_ekf_ms = 0.0
            if len(anchors_in_cycle) >= len(anchors):
                t_ekf_0 = time.perf_counter()
                cur_pos, cur_lse, _ = tracker.process_cycle(
                    cycle_t=recv_time,
                    v=cur_v,
                    deg=cur_deg,
                    cycle_ranges_3d=curr_cycle_ranges,
                    cycle_biases=curr_cycle_biases,
                    cycle_plos=curr_cycle_plos
                )
                t_ekf_1 = time.perf_counter()
                t_ekf_ms = (t_ekf_1 - t_ekf_0) * 1000.0
                total_ekf_time_ms += t_ekf_ms
                ekf_cycles_count += 1
                anchors_in_cycle.clear()
            elif cur_pos is None:
                cur_pos = tracker.state.copy()

            t_sample_ms = (time.perf_counter() - t_sample_start) * 1000.0
            total_ai_time_ms += t_ai_ms
            total_sample_time_ms += t_sample_ms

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
                f"{lse_x:.2f}",
                f"{lse_y:.2f}",
                f"{cur_v:.2f}",
                f"{cur_deg:.2f}",
                aid,
                f"{rng_raw:.1f}",
                f"{r2d:.1f}",
                f"{bias_hat:.2f}",
                f"{rng_corr_2d:.1f}",
                f"{p_los:.3f}",
                state_str
            ] + [int(round(c)) for c in cir_vals[:N_CIR]]
            csv_writer.writerow(row)

            if total_records % 10 == 0:
                log_file.flush()

            if now - last_print >= 0.2:
                last_print = now
                cycle_count += 1
                fps = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]

                if args.ui_telemetry_host:
                    try:
                        import json, socket
                        if not hasattr(main, "_telem_sock"):
                            main._telem_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        telem_data = {
                            "t": now,
                            "x": float(cur_pos[0]),
                            "y": float(cur_pos[1]),
                            "lse_x": float(lse_x),
                            "lse_y": float(lse_y),
                            "v": float(cur_v),
                            "yaw": float(cur_deg),
                            "nav_status": "REALTIME_TRACKING"
                        }
                        main._telem_sock.sendto(
                            json.dumps(telem_data).encode("utf-8"),
                            (args.ui_telemetry_host, args.ui_telemetry_port)
                        )
                    except Exception:
                        pass

                x_mm = cur_pos[0]
                y_mm = cur_pos[1]
                x_m = x_mm / 1000.0
                y_m = y_mm / 1000.0

                lx_m = lse_x / 1000.0
                ly_m = lse_y / 1000.0

                teleop_tag = f"[{kb_teleop.get_status_str():^9}] " if kb_teleop and kb_teleop.enabled else ""

                print(
                    f"\r[{t_str}] [CNN-EKF #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
                    f"X: {x_mm:7.1f} mm ({x_m:5.2f} m)  |  "
                    f"Y: {y_mm:7.1f} mm ({y_m:5.2f} m)  |  "
                    f"Latency: {t_sample_ms:4.2f}ms (AI:{t_ai_ms:4.2f}ms)  |  "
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
        avg_sample_ms = (total_sample_time_ms / total_records) if total_records > 0 else 0.0
        avg_ai_ms = (total_ai_time_ms / total_records) if total_records > 0 else 0.0
        avg_ekf_ms = (total_ekf_time_ms / ekf_cycles_count) if ekf_cycles_count > 0 else 0.0

        print("=" * 72)
        print("              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU ĐỊNH VỊ CNN-EKF")
        print("=" * 72)
        print(f"• Đường dẫn file CSV       : {Path(out_filename).resolve()}")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {duration:.2f} giây ({total_records/max(0.1, duration):.1f} Hz)")
        print(f"• Thời gian xử lý trung bình: {avg_sample_ms:.3f} ms/mẫu (AI: {avg_ai_ms:.3f} ms | EKF chu kỳ: {avg_ekf_ms:.3f} ms)")
        print(f"• Tọa độ CNN-EKF kết thúc  : X = {cur_pos[0]:+.1f} mm ({cur_pos[0]/1000.0:+.3f} m)")
        print(f"                             Y = {cur_pos[1]:+.1f} mm ({cur_pos[1]/1000.0:+.3f} m)")
        if cur_lse is not None:
            print(f"• Tọa độ LSE (4-Anchor)    : X = {cur_lse[0]:+.1f} mm ({cur_lse[0]/1000.0:+.3f} m)")
            print(f"                             Y = {cur_lse[1]:+.1f} mm ({cur_lse[1]/1000.0:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
