#!/usr/bin/env python3
"""
realtime_cnnfgo.py
===================
Chương trình định vị thời gian thực CNN-FGO (Pure-FGO / Không EKF):
- Dùng mạng Tiny 1D-CNN trích xuất CIR bù bias cự ly & phân loại kênh LOS/NLOS.
- Dùng Odometry & IMU liên kết các pose kế tiếp trong cửa sổ trượt Sliding Window W=4.
- Tối ưu hóa đồ thị nhân tố thuần túy (Gauss-Newton), HOÀN TOÀN KHÔNG DÙNG BỘ LỌC KALMAN EKF.
- Hỗ trợ điều khiển xe tốc độ cao bằng bàn phím.
"""

import os, sys, time, re, csv, argparse, threading
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from uwb_common import (
    auto_detect_ports,
    RobotReader, CirReader, SimReaderThread, KeyboardTeleop, KeyboardListener,
    compute_gdop, solve_linear_lse_4anchors, solve_lse_full,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS
)
import realtime_fgoekf

class RealtimePureFGOTracker:
    """Bộ định vị CNN-FGO thời gian thực (Thuần FGO, Không EKF)."""
    def __init__(self, anchors, anchor_height: float = 1200.0, window_size: int = 4):
        self.anchors = anchors
        self.anchor_keys = sorted(list(anchors.keys()))
        self.anchor_height = float(anchor_height)
        self.window_size = window_size
        self.state = None
        self.initialized = False

        self.buf_cycles = []
        self.buf_poses = []
        self.buf_corr_r = []
        self.buf_cw = []
        self.buf_plos = []
        self.buf_gdop = []

        self.Q_base = np.eye(2) * 45.0
        self.R_base = 120.0 ** 2

    def project_3d_to_2d(self, r_3d: float) -> float:
        r2d_sq = float(r_3d) ** 2 - self.anchor_height ** 2
        return float(np.sqrt(max(10.0, r2d_sq)))

    def initialize(self, init_pos):
        self.state = np.array(init_pos, dtype=np.float64).copy()
        self.initialized = True

    def process_cycle(self, cycle_t, v, deg, cycle_ranges_3d, cycle_biases, cycle_plos):
        raw_ranges_2d = {}
        corr_ranges_2d = {}
        for aid in self.anchor_keys:
            if aid not in cycle_ranges_3d: continue
            r3d = cycle_ranges_3d[aid]
            r2d = self.project_3d_to_2d(r3d)
            raw_ranges_2d[aid] = r2d
            b_hat = cycle_biases.get(aid, 0.0)
            corr_ranges_2d[aid] = max(10.0, r2d - b_hat)

        pos_lse = solve_lse_full(self.anchor_keys, self.anchors, raw_ranges_2d, init_pos=self.state)

        if not self.initialized:
            if pos_lse is not None:
                self.initialize(pos_lse)
            return self.state.copy(), pos_lse, corr_ranges_2d

        # 1. Dự đoán bằng Odometry thuần (Không EKF covariance)
        dt = 0.05
        if self.buf_cycles:
            dt = float(np.clip(cycle_t - self.buf_cycles[-1]["t"], 0.005, 0.5))
        theta = -np.radians(deg)
        dx = v * np.cos(theta) * dt if abs(v) > 0.05 else 0.0
        dy = v * np.sin(theta) * dt if abs(v) > 0.05 else 0.0
        next_pose = self.state + np.array([dx, dy])

        # 2. GDOP & NIS weights
        gdop = compute_gdop(next_pose, self.anchor_keys, self.anchors)
        c_weights = {}
        chi2_thresh = 3.841
        for aid in self.anchor_keys:
            if aid not in corr_ranges_2d: continue
            pa = self.anchors[aid]
            dist = float(np.linalg.norm(next_pose - pa))
            if dist < 1e-4: c_weights[aid] = 1.0; continue
            y_res = corr_ranges_2d[aid] - dist
            nis = (y_res ** 2) / max(1e-4, self.R_base)
            c_factor = 1.0 if nis <= chi2_thresh else (chi2_thresh / nis)
            c_weights[aid] = float(np.clip(c_factor, 0.02, 1.0))

        # 3. Đẩy vào buffer
        self.buf_cycles.append({"t": cycle_t, "v": v, "deg": deg})
        self.buf_poses.append(next_pose)
        self.buf_corr_r.append(corr_ranges_2d)
        self.buf_cw.append(c_weights)
        self.buf_plos.append(cycle_plos)
        self.buf_gdop.append(gdop)

        if len(self.buf_cycles) > self.window_size:
            self.buf_cycles.pop(0)
            self.buf_poses.pop(0)
            self.buf_corr_r.pop(0)
            self.buf_cw.pop(0)
            self.buf_plos.pop(0)
            self.buf_gdop.pop(0)

        # 4. Giải Pure-FGO (Gauss-Newton)
        W = len(self.buf_cycles)
        if W == 1:
            self.state = self.buf_poses[0].copy()
            return self.state.copy(), pos_lse, corr_ranges_2d

        Q_inv = np.linalg.inv(self.Q_base + np.eye(2) * 1e-6)
        x = np.array(self.buf_poses, dtype=np.float64).flatten()
        prior_omega = np.eye(2) * (1.0 / 225.0)  # Ghim neo nút đầu cửa sổ

        for _iter in range(4):
            dim = 2 * W
            JtJ = np.zeros((dim, dim))
            g = np.zeros(dim)

            # Factor 1: Prior neo nút đầu cửa sổ (Marginalized Prior)
            e_prior = x[0:2] - self.buf_poses[0]
            JtJ[0:2, 0:2] += prior_omega
            g[0:2] += prior_omega @ e_prior

            # Factor 2: Odometry nối các nút liên tiếp
            for k in range(W - 1):
                c = self.buf_cycles[k]
                c1 = self.buf_cycles[k + 1]
                dt_k = float(np.clip(c1["t"] - c["t"], 0.01, 0.5))
                v_k = float(c.get("v", 0.0))
                deg_k = float(c.get("deg", 0.0))
                th_k = -np.radians(deg_k)
                delta = np.array([v_k * np.cos(th_k) * dt_k, v_k * np.sin(th_k) * dt_k])

                pos_k = x[2*k : 2*k+2]
                pos_k1 = x[2*(k+1) : 2*(k+1)+2]
                s = slice(2*k, 2*k+2)
                s1 = slice(2*(k+1), 2*(k+1)+2)

                v_scale = 1.0 + (v_k / 100.0) ** 2
                Qk_inv = Q_inv / v_scale
                e_odom = pos_k1 - (pos_k + delta)

                JtJ[s, s] += Qk_inv
                JtJ[s1, s1] += Qk_inv
                JtJ[s, s1] -= Qk_inv
                JtJ[s1, s] -= Qk_inv
                g[s] -= Qk_inv @ e_odom
                g[s1] += Qk_inv @ e_odom

            # Factor 3: Ranging cự ly UWB 2D sau bù CNN
            for k in range(W):
                pos_k = x[2*k : 2*k+2]
                s = slice(2*k, 2*k+2)
                corr_r = self.buf_corr_r[k]
                cw_d = self.buf_cw[k]
                plos_d = self.buf_plos[k]
                gdop_k = self.buf_gdop[k]

                for aid in self.anchor_keys:
                    if aid not in corr_r: continue
                    pa = self.anchors[aid]
                    diff = pos_k - pa
                    d = float(np.linalg.norm(diff))
                    if d < 1e-4: continue
                    h_vec = diff / d
                    e_r = d - corr_r[aid]

                    p_los = float(plos_d.get(aid, 0.5))
                    gamma_los = 1.0 / max(0.05, p_los) ** 2
                    gamma_gdop = max(1.0, gdop_k / 1.5) ** 2
                    gamma_nis = 1.0 / max(0.02, cw_d.get(aid, 1.0))
                    R_ik = self.R_base * gamma_los * gamma_gdop * gamma_nis
                    R_ik = min(R_ik, self.R_base * 400.0)

                    omega_r = 1.0 / R_ik
                    JtJ[s, s] += omega_r * np.outer(h_vec, h_vec)
                    g[s] += omega_r * e_r * h_vec

            JtJ += np.eye(dim) * 1e-6
            try:
                dx = np.linalg.solve(JtJ, -g)
            except np.linalg.LinAlgError:
                dx = np.zeros(dim)

            step_norm = float(np.linalg.norm(dx))
            if step_norm > 500.0: dx *= 500.0 / step_norm
            x += dx
            if step_norm < 0.05: break

        poses = x.reshape(W, 2)
        self.state = poses[-1].copy()
        for k in range(W): self.buf_poses[k] = poses[k].copy()
        return self.state.copy(), pos_lse, corr_ranges_2d


def main():
    parser = argparse.ArgumentParser(description="Định vị realtime CNN-FGO (Pure-FGO không EKF).")
    parser.add_argument("-o", "--output", default=None, help="Tên file CSV lưu kết quả")
    parser.add_argument("--height", type=float, default=1200.0, help="Chiều cao Anchor Tag (mm)")
    parser.add_argument("--cir-port", default=None, help="Cổng serial UWB Tag CIR")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD)
    parser.add_argument("--robot-port", default=None, help="Cổng serial STM32 Robot")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD)
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED)
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN)
    parser.add_argument("--window", type=int, default=4, help="Kích thước cửa sổ trượt FGO")
    parser.add_argument("--sim", default=None, help="Chạy giả lập từ file CSV")
    parser.add_argument("--sim-fps", type=float, default=70.0)
    parser.add_argument("--no-teleop", action="store_true", help="Tắt điều khiển bàn phím")
    args = parser.parse_args()

    anchors = {
        "0x1001": np.array([0.0, 0.0]),
        "0x1002": np.array([0.0, 5909.0]),
        "0x1003": np.array([10236.0, 5909.0]),
        "0x1004": np.array([10236.0, 0.0])
    }
    out_filename = args.output or f"realtime_cnnfgo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    cir_port = args.cir_port
    robot_port = args.robot_port
    if not args.sim and (cir_port is None or robot_port is None):
        print("[*] Đang nhận diện cổng serial phần cứng...")
        d_cir, d_robot = auto_detect_ports()
        if cir_port is None: cir_port = d_cir
        if robot_port is None: robot_port = d_robot

    print("=" * 72)
    print("      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: CNN-FGO (PURE FGO - KHÔNG EKF)")
    print(f"      📐 H = {args.height:.1f} mm | Cửa sổ trượt W = {args.window} | Tiny 1D-CNN")
    print("=" * 72)

        # Nạp mô hình AI Tiny 1D-CNN (Pure NumPy Engine)
    from uwb_common import TinyCNNNumpyEngine, resolve_file
    try:
        model_path = resolve_file("models/fgo_ekf_weights_numpy.npz")
        ai_engine = TinyCNNNumpyEngine(model_path)
        print(f"[+] Mô hình Tiny 1D-CNN sẵn sàng từ: {model_path} (Inference ~0.05ms, RAM < 20MB).")
    except Exception as e:
        print(f"[-] Lỗi nạp mô hình Tiny CNN: {e}")
        sys.exit(1)

    stop_event = threading.Event()

    cir_queue = Queue()
    sim_reader = None
    cir_reader = None
    robot_reader = None
    kb_teleop = None

    if args.sim:
        sim_reader = SimReaderThread(args.sim, args.sim_fps, cir_queue, stop_event)
        sim_reader.start()
    else:
        cir_reader = CirReader(cir_port, args.cir_baud, cir_queue, stop_event)
        cir_reader.start()
        time.sleep(0.3)
        if cir_reader.connected:
            print(f"✅ Đã kết nối UWB CIR   : {cir_port} @ {args.cir_baud} baud")
        else:
            print(f"❌ Lỗi kết nối UWB CIR: {cir_reader.last_error}")
            sys.exit(1)

        if robot_port:
            robot_reader = RobotReader(robot_port, args.robot_baud, stop_event)
            robot_reader.start()
            time.sleep(0.3)
            if robot_reader.connected:
                print(f"✅ Đã kết nối Robot STM32: {robot_port} @ {args.robot_baud} baud")
                if not args.no_teleop:
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event, speed=args.speed, turn=args.turn)
                    robot_reader.kb_listener = kb_teleop
                    kb_teleop.start()

    try:
        log_file = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        header = [
            "timestamp", "elapsed_sec",
            "X_CNNFGO_mm", "Y_CNNFGO_mm", "X_CNNFGO_m", "Y_CNNFGO_m",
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

    tracker = RealtimePureFGOTracker(anchors, anchor_height=args.height, window_size=args.window)

    print("⏳ Đang khóa vị trí ban đầu bằng 4-Anchor LSE...")
    warmup_ranges = {}
    warmup_deadline = time.monotonic() + 5.0
    while time.monotonic() < warmup_deadline and not stop_event.is_set():
        try:
            recv_time, raw_line = cir_queue.get(timeout=0.1)
        except Empty: continue
        clean_line = raw_line.rstrip("|").strip()
        parts = [p.strip() for p in clean_line.split(",") if p.strip()]
        if len(parts) < N_META_FIELDS: continue
        aid = parts[0].strip().lower()
        if aid in anchors:
            try: warmup_ranges[aid] = float(parts[1])
            except ValueError: pass
        if len(warmup_ranges) >= len(anchors): break

    cur_pos, cur_lse, _ = tracker.process_cycle(time.time(), 0.0, 0.0, warmup_ranges, {}, {})
    if cur_pos is None: cur_pos = np.array([500.0, 800.0])
    print(f"🎯 ĐÃ KHÓA VỊ TRÍ XUẤT PHÁT (4-Anchor LSE): X = {cur_pos[0]:.1f} mm, Y = {cur_pos[1]:.1f} mm")

    print("-" * 72)
    print("▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME (CNN-FGO)")
    if kb_teleop and kb_teleop.enabled:
        print("🕹️ ĐIỀU KHIỂN BÀN PHÍM: [W/A/S/D] Tiến/Quay, [Space] Phanh, [Q] Dừng")
    print("-" * 72)

    total_records = 0
    cycle_count = 0
    start_time = time.time()
    last_print = start_time
    curr_cycle_ranges = {}
    curr_cycle_biases = {}
    curr_cycle_plos = {}
    anchors_in_cycle = set()

    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Tín hiệu từ Robot: Đã hoàn thành lộ trình ()!")
                break

            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
                while cir_queue.qsize() > 8:
                    try: recv_time, raw_line = cir_queue.get_nowait()
                    except Empty: break
            except Empty: continue

            clean_line = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]
            if len(parts) != N_META_FIELDS + N_CIR: continue

            raw_aid = parts[0].strip().lower()
            m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
            if not m: continue
            aid = m.group(1)
            if aid not in anchors: continue

            try:
                rng_raw = float(parts[1])
                if not (100.0 <= rng_raw <= 30000.0): continue
                fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
                std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
                cir_vals = []
                is_valid = True
                for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                    clean_hex = x.rstrip("|").strip()
                    if len(clean_hex) > 4: is_valid = False; break
                    val = int(clean_hex, 16)
                    cir_vals.append(float(val))
                if not is_valid or len(cir_vals) != N_CIR: continue
            except (ValueError, TypeError): continue

            cur_v, cur_deg = 0.0, 0.0
            if robot_reader: cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader: cur_v, cur_deg, _ = sim_reader.get_latest()

            feat_57d = np.array(cir_vals[:N_CIR] + [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw], dtype=np.float32)
            bias_hat, probs = ai_engine.predict(feat_57d)
            if not np.isfinite(bias_hat): bias_hat = 0.0
            bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))

            if probs is not None:
                p_los = float(probs[0])
            else:
                z_bias = float(np.clip((bias_hat - 200.0) / 75.0, -15.0, 15.0))
                p_los = float(np.clip(1.0 / (1.0 + np.exp(z_bias)), 0.05, 0.95))

            state_str = "LOS" if p_los >= 0.70 else ("NLOS (Board)" if p_los >= 0.35 else "NLOS (Table)")
            r2d = tracker.project_3d_to_2d(rng_raw)
            rng_corr_2d = max(10.0, r2d - bias_hat)

            curr_cycle_ranges[aid] = rng_raw
            curr_cycle_biases[aid] = bias_hat
            curr_cycle_plos[aid] = p_los
            anchors_in_cycle.add(aid)

            if len(anchors_in_cycle) >= len(anchors):
                cur_pos, cur_lse, _ = tracker.process_cycle(recv_time, cur_v, cur_deg, curr_cycle_ranges, curr_cycle_biases, curr_cycle_plos)
                anchors_in_cycle.clear()

            total_records += 1
            now = time.time()
            elapsed_sec = round(now - start_time, 4)
            lse_x = cur_lse[0] if cur_lse is not None else cur_pos[0]
            lse_y = cur_lse[1] if cur_lse is not None else cur_pos[1]

            row = [
                f"{recv_time:.4f}", f"{elapsed_sec:.4f}",
                f"{cur_pos[0]:.2f}", f"{cur_pos[1]:.2f}",
                f"{cur_pos[0]/1000.0:.4f}", f"{cur_pos[1]/1000.0:.4f}",
                f"{lse_x:.2f}", f"{lse_y:.2f}",
                f"{cur_v:.2f}", f"{cur_deg:.2f}",
                aid, f"{rng_raw:.1f}", f"{r2d:.1f}", f"{bias_hat:.2f}", f"{rng_corr_2d:.1f}",
                f"{p_los:.3f}", state_str
            ] + [int(round(c)) for c in cir_vals[:N_CIR]]
            csv_writer.writerow(row)

            if total_records % 10 == 0: log_file.flush()

            if now - last_print >= 0.2:
                last_print = now
                cycle_count += 1
                fps = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]
                teleop_tag = f"[{kb_teleop.get_status_str():^9}] " if kb_teleop and kb_teleop.enabled else ""
                print(
                    f"\r[{t_str}] [CNN-FGO #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
                    f"X: {cur_pos[0]:7.1f} mm ({cur_pos[0]/1000.0:5.2f} m)  |  "
                    f"Y: {cur_pos[1]:7.1f} mm ({cur_pos[1]/1000.0:5.2f} m)  |  "
                    f"V: {cur_v:4.1f}  Yaw: {cur_deg:5.1f}°  | Ghi: {total_records} ",
                    end="", flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⚠️ Đã nhận tín hiệu dừng từ người dùng (Ctrl + C)...")
    finally:
        stop_event.set()
        if kb_teleop:
            try: kb_teleop.stop()
            except Exception: pass
        if robot_reader:
            try:
                robot_reader.send_stop()
                robot_reader.join(timeout=0.5)
            except Exception: pass
        if cir_reader:
            try: cir_reader.join(timeout=0.5)
            except Exception: pass
        if sim_reader:
            try: sim_reader.join(timeout=0.5)
            except Exception: pass
        if log_file:
            log_file.flush()
            log_file.close()

        duration = time.time() - start_time
        print("=" * 72)
        print("              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU ĐỊNH VỊ CNN-FGO")
        print("=" * 72)
        print(f"• Đường dẫn file CSV       : {Path(out_filename).resolve()}")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi ({duration:.2f} s)")
        print(f"• Tọa độ CNN-FGO kết thúc  : X = {cur_pos[0]:+.1f} mm, Y = {cur_pos[1]:+.1f} mm")
        print("=" * 72)

if __name__ == "__main__":
    main()
