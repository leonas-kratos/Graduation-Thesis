#!/usr/bin/env python3
"""
realtime_fgoekf.py
=================
Chương trình định vị thời gian thực bằng thuật toán đề xuất FGO-EKF trong KLTN:
  (Factor Graph Optimization + Extended Kalman Filter)
  - Đầu vào: Đặc trưng 57D (50 CIR + 7 PHY) từ DWM1001 UWB + Odometry/IMU từ STM32.
  - Hạ chiều cao Anchor: h = 1200mm chiếu Pythagoras r_2D = sqrt(max(10, r_3D^2 - h^2)).
  - Khởi tạo vị trí tức thì: Linear LSE đối xứng đủ 4 anchor (C(4,2) = 6 pt) + tinh chỉnh phi tuyến,
    khóa vị trí xuất phát ngay lập tức (0s độ trễ, không bị khởi tạo lệch ở tâm phòng).
  - Tầng AI: Pure NumPy Tiny 1D-CNN (57D) ước lượng Range Bias b̂_i và phân loại kênh (p_LOS).
  - Tầng Covariance: Ma trận phương sai đo thích nghi ba tầng:
      R_ik = R_base * γ_LOS * γ_GDOP * γ_NIS
  - Tầng Sensor Fusion: EKF kết hợp Odometry bánh xe (robot_V) + góc IMU (robot_deg).
  - Tầng Factor Graph Optimization (FGO):
      Cửa sổ trượt W bước (mặc định W=4, ~0.2s), neo EKF tại nút gốc, giải bằng Gauss-Newton.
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
    load_anchor_setup, auto_detect_ports, resolve_file, normalize_anchor_id,
    RobotReader, CirReader, SimReaderThread, KeyboardTeleop, KeyboardListener,
    TinyCNNNumpyEngine, compute_gdop,
    solve_linear_lse_4anchors, solve_lse_full,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS, CLASS_NAMES
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Tối ưu đồ thị nhân tố FGO (Gauss-Newton trên cửa sổ trượt W bước)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_last_block_cov(JtJ: np.ndarray, W: int) -> np.ndarray:
    """Trích block (2x2) cuối của Hessian^-1 làm covariance cho pose cuối window."""
    if JtJ is None or W <= 0:
        return np.eye(2) * 400.0
    try:
        dim = JtJ.shape[0]
        full_inv = np.linalg.inv(JtJ)
        P_last = full_inv[dim - 2:, dim - 2:]
        eigvals, eigvecs = np.linalg.eigh(P_last)
        eigvals = np.maximum(eigvals, 1e-4)
        return eigvecs @ np.diag(eigvals) @ eigvecs.T
    except Exception:
        return np.eye(2) * 400.0


def solve_sliding_fgo(
    window_cycles,
    window_priors,
    window_P_preds,
    anchor_keys,
    anchors,
    corrected_ranges_list,
    c_weights_list,
    ai_plos_list,
    Q_odom: np.ndarray,
    R_base: float = 14400.0,
    gdop_list=None,
    n_iter: int = 4,
) -> tuple:
    """
    Gauss-Newton tối ưu hóa đồ thị nhân tố trên cửa sổ trượt W bước (KLTN Eq. 2.15).
    Convention:
      - Factor 1 (Prior neo EKF): e_prior = x_k - x_prior, Ω_prior = P_k^-1
      - Factor 2 (Odometry):       e_odom  = x_{k+1} - (x_k + δ_k), Ω_odom = Q_k^-1
      - Factor 3 (Ranging UWB):    e_r     = ||x_k - a_i|| - z_ik,  Ω_r = R_ik^-1
    """
    W = len(window_cycles)
    if W == 0:
        return np.array(window_priors), np.eye(2) * 400.0
    if W == 1:
        return np.array(window_priors), window_P_preds[0]

    Q_inv = np.linalg.inv(Q_odom + np.eye(2) * 1e-6)
    x = np.array(window_priors, dtype=np.float64).flatten()  # (2W,)
    JtJ_final = None

    for _iter in range(n_iter):
        dim = 2 * W
        JtJ = np.zeros((dim, dim))
        g = np.zeros(dim)

        for k in range(W):
            pos_k = x[2 * k: 2 * k + 2]
            gdop_k = gdop_list[k] if gdop_list else 1.5
            s = slice(2 * k, 2 * k + 2)

            # ── Factor 1: Prior (Neo hậu nghiệm EKF) ──────────────────────
            P_k = window_P_preds[k]
            Omega_prior = np.linalg.inv(P_k + np.eye(2) * 1e-8)
            e_prior = pos_k - window_priors[k]
            JtJ[s, s] += Omega_prior
            g[s] += Omega_prior @ e_prior

            # ── Factor 2: Odometry nối các bước liên tiếp ─────────────────
            if k < W - 1:
                c = window_cycles[k]
                c1 = window_cycles[k + 1]
                dt = c1.get("t", 0.0) - c.get("t", 0.0)
                if not (0.01 <= dt <= 0.5):
                    dt = 0.05

                v = float(c.get("v", 0.0))
                deg = float(c.get("deg", 0.0))
                theta = -np.radians(deg)
                delta = np.array([v * np.cos(theta) * dt, v * np.sin(theta) * dt])

                pos_k1 = x[2 * (k + 1): 2 * (k + 1) + 2]
                s1 = slice(2 * (k + 1), 2 * (k + 1) + 2)

                v_scale = 1.0 + (v / 100.0) ** 2
                Qk_inv = Q_inv / max(0.1, v_scale)

                e_odom = pos_k1 - (pos_k + delta)
                JtJ[s, s] += Qk_inv
                JtJ[s1, s1] += Qk_inv
                JtJ[s, s1] -= Qk_inv
                JtJ[s1, s] -= Qk_inv
                g[s] -= Qk_inv @ e_odom
                g[s1] += Qk_inv @ e_odom

            # ── Factor 3: Ranging cự ly UWB 2D sau bù AI ─────────────────
            corr_ranges = corrected_ranges_list[k]
            cw_dict = c_weights_list[k]
            plos_dict = ai_plos_list[k]

            for aid in anchor_keys:
                if aid not in corr_ranges:
                    continue
                pa = anchors[aid]
                diff = pos_k - pa
                d = float(np.linalg.norm(diff))
                if d < 1e-4:
                    continue

                h_vec = diff / d
                z = corr_ranges[aid]
                e_r = d - z

                # Phương sai thích nghi ba tầng chuẩn offline: γ_LOS * γ_GDOP * γ_NIS
                p_los = float(plos_dict.get(aid, 0.5))
                los_factor = 1.0 / max(0.05, p_los)
                gdop_fac = max(1.0, gdop_k) ** 2
                nis_scale = 1.0 / max(0.02, cw_dict.get(aid, 1.0))
                R_ik = R_base * los_factor * gdop_fac * nis_scale
                R_ik = min(R_ik, R_base * 400.0)

                omega_r = 1.0 / max(1.0, R_ik)
                JtJ[s, s] += omega_r * np.outer(h_vec, h_vec)
                g[s] += omega_r * e_r * h_vec

        JtJ += np.eye(dim) * 1e-6
        JtJ_final = JtJ.copy()

        try:
            dx = np.linalg.solve(JtJ, -g)
        except np.linalg.LinAlgError:
            dx = np.zeros(dim)

        step_norm = float(np.linalg.norm(dx))
        if step_norm > 500.0:
            dx *= 500.0 / step_norm
        x += dx

        if step_norm < 0.05:
            break

    P_last = _extract_last_block_cov(JtJ_final, W)
    return x.reshape(W, 2), P_last


# ─────────────────────────────────────────────────────────────────────────────
# 2. Bộ lọc FGO-EKF Tracker hoàn chỉnh tích hợp LSE 4 Anchor & h = 1200mm
# ─────────────────────────────────────────────────────────────────────────────

class RealtimeFGOEKFTracker:
    """Bộ lọc định vị FGO-EKF thời gian thực tích hợp LSE 4-Anchor, Tiny 1D-CNN và cửa sổ trượt."""
    def __init__(self, anchors, anchor_height: float = 1200.0, window_size: int = 4):
        self.anchors = anchors
        self.anchor_keys = sorted(list(anchors.keys()))
        self.anchor_height = float(anchor_height)
        self.window_size = window_size
        self.state = np.mean(list(anchors.values()), axis=0).astype(np.float64)
        self.P = np.eye(2) * 200.0
        self.Q_base = np.eye(2) * 45.0
        self.R_base = 120.0 ** 2
        self.last_ts = None
        self.initialized = False

        # Sliding window buffers
        self.buf_cycles = []
        self.buf_priors = []
        self.buf_P_preds = []
        self.buf_corr_r = []
        self.buf_cw = []
        self.buf_plos = []
        self.buf_gdop = []

    def initialize(self, init_pos: np.ndarray, timestamp: float = None):
        """Khóa vị trí ban đầu bằng nghiệm LSE 4-Anchor ngay lập tức (triệt tiêu sai số khởi tạo)."""
        self.state = np.array(init_pos, dtype=np.float64).copy()
        self.P = np.eye(2) * 200.0
        self.last_ts = timestamp if timestamp is not None else time.time()
        self.buf_cycles.clear()
        self.buf_priors.clear()
        self.buf_P_preds.clear()
        self.buf_corr_r.clear()
        self.buf_cw.clear()
        self.buf_plos.clear()
        self.buf_gdop.clear()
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
            theta = -np.radians(deg)
            dx = v * np.cos(theta) * dt
            dy = v * np.sin(theta) * dt
            self.state = self.state + np.array([dx, dy])
            v_scale = 1.0 + (v / 100.0) ** 2
            Q_k = self.Q_base * v_scale * (dt / 0.05)
        else:
            Q_k = self.Q_base * 4.0 * (dt / 0.05)

        self.P = self.P + Q_k
        return self.state.copy(), self.P.copy(), Q_k.copy()

    def process_cycle(self, cycle_t, v, deg, cycle_ranges_3d, cycle_biases, cycle_plos):
        """
        Xử lý 1 chu kỳ UWB hoàn chỉnh (gồm đủ các anchor):
          1. Chiếu 3D -> 2D theo h=1200mm.
          2. Bù bias AI -> cự ly 2D hiệu chỉnh.
          3. Nếu chưa khởi tạo: Dùng LSE 4-Anchor khóa ngay vị trí ban đầu (0s chờ).
          4. Dự báo EKF + Tính GDOP + NIS Gating.
          5. Tối ưu đồ thị nhân tố FGO cửa sổ trượt W bước.
        """
        # 1. Chiếu 3D -> 2D (cự ly thô không bù AI)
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

        # Giải LSE thô 4 anchor (chuẩn Baseline không AI) làm tham chiếu độc lập
        pos_lse = solve_lse_full(self.anchor_keys, self.anchors, raw_ranges_2d)

        # 3. Khóa vị trí tức thì bằng LSE 4 anchor ngay từ chu kỳ đầu tiên
        if not self.initialized:
            if pos_lse is not None:
                self.initialize(pos_lse, timestamp=cycle_t)
            return self.state.copy(), pos_lse, corr_ranges_2d

        # 4. Dự báo EKF từ trạng thái đã khóa chính xác
        x_pred, P_pred, Q_k = self.predict(v, deg, now=cycle_t)

        # Tính GDOP tại vị trí dự báo
        gdop = compute_gdop(x_pred, self.anchor_keys, self.anchors)

        # Kiểm định Chi-bình phương (NIS Gating)
        c_weights = {}
        chi2_thresh = 3.841

        for aid in self.anchor_keys:
            if aid not in corr_ranges_2d:
                continue
            r_corr = corr_ranges_2d[aid]
            pa = self.anchors[aid]
            diff = x_pred - pa
            pred_d = float(np.linalg.norm(diff))
            y_res = r_corr - pred_d
            H = (diff / pred_d).reshape(1, 2) if pred_d > 1e-4 else np.zeros((1, 2))
            S_scalar = float((H @ P_pred @ H.T + self.R_base)[0, 0])
            nis = (y_res ** 2) / max(1e-4, S_scalar)

            c_factor = 1.0 if nis <= chi2_thresh else (chi2_thresh / nis)
            c_weights[aid] = float(np.clip(c_factor, 0.02, 1.0))

        # 5. Đẩy vào sliding window buffer
        self.buf_cycles.append({"t": cycle_t, "v": v, "deg": deg})
        self.buf_priors.append(x_pred)
        self.buf_P_preds.append(P_pred)
        self.buf_corr_r.append(corr_ranges_2d)
        self.buf_cw.append(c_weights)
        self.buf_plos.append(cycle_plos)
        self.buf_gdop.append(gdop)

        # Giới hạn kích thước cửa sổ trượt W
        if len(self.buf_cycles) > self.window_size:
            self.buf_cycles.pop(0)
            self.buf_priors.pop(0)
            self.buf_P_preds.pop(0)
            self.buf_corr_r.pop(0)
            self.buf_cw.pop(0)
            self.buf_plos.pop(0)
            self.buf_gdop.pop(0)

        # 6. Tối ưu đồ thị nhân tố FGO trên cửa sổ trượt
        poses, P_last = solve_sliding_fgo(
            self.buf_cycles,
            self.buf_priors,
            self.buf_P_preds,
            self.anchor_keys,
            self.anchors,
            self.buf_corr_r,
            self.buf_cw,
            self.buf_plos,
            Q_odom=Q_k,
            R_base=self.R_base,
            gdop_list=self.buf_gdop,
            n_iter=4
        )

        self.state = poses[-1].copy()
        self.P = P_last.copy()

        return self.state.copy(), pos_lse, corr_ranges_2d


# ─────────────────────────────────────────────────────────────────────────────
# 3. Hàm chính chạy Realtime và Ghi File CSV
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Định vị thời gian thực FGO-EKF (Tiny 1D-CNN + 4-Anchor LSE + FGO Sliding Window)."
    )
    parser.add_argument("--cir-port", type=str, default=None, help=f"Cổng Serial UWB CIR (mặc định: {DEFAULT_CIR_PORT})")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD, help=f"Baudrate CIR ({DEFAULT_CIR_BAUD})")
    parser.add_argument("--robot-port", type=str, default=None, help=f"Cổng Robot STM32 (mặc định: {DEFAULT_ROBOT_PORT})")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD, help=f"Baudrate Robot ({DEFAULT_ROBOT_BAUD})")
    parser.add_argument("--no-robot", action="store_true", help="Chạy chế độ UWB độc lập (không cần xe robot)")
    parser.add_argument("--model", type=str, default="fgo_ekf_weights_numpy.npz", help="File trọng số Tiny CNN (.npz)")
    parser.add_argument("--setup", type=str, default="setup.txt", help="File tọa độ Anchor (setup.txt)")
    parser.add_argument("--height", "-H", type=float, default=1200.0, help="Độ cao của các anchor so với Tag H (mm, mặc định 1200.0mm)")
    parser.add_argument("--window", type=int, default=4, help="Kích thước cửa sổ trượt FGO (mặc định N=4 theo chuẩn Luận văn)")
    parser.add_argument("-o", "--output", type=str, default=None, help="Tên file CSV lưu kết quả tọa độ")
    parser.add_argument("--sim", type=str, default=None, help="File CSV để replay giả lập")
    parser.add_argument("--sim-fps", type=float, default=20.0, help="Tốc độ replay giả lập (Hz)")
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED, help=f"Vận tốc lái xe tiến/lùi (m/s, mặc định: {DEFAULT_TELEOP_SPEED})")
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN, help=f"Vận tốc lái xe xoay (rad/s, mặc định: {DEFAULT_TELEOP_TURN})")
    parser.add_argument("--turn-pulse", type=float, default=0.10, help="Thời lượng một nhịp xung xoay (giây, mặc định 0.10s = 100ms)")
    parser.add_argument("--no-teleop", action="store_true", help="Tắt tính năng điều khiển xe bằng bàn phím")
    args = parser.parse_args()

    # Tên file CSV kết quả
    if args.output:
        out_filename = args.output
    else:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_filename = f"fgo_ekf_realtime_{timestamp_str}.csv"

    print("=" * 72)
    print("      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: FGO-EKF (KLTN PROPOSED)")
    print(f"      📐 Độ cao Anchor Tag H : {args.height:.1f} mm | Cửa sổ FGO: N = {args.window}")
    print("=" * 72)

    # Nạp tọa độ Anchor
    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(list(anchors.keys()))
    print("[*] Tọa độ Anchor hệ quy chiếu:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: X = {p[0]:8.1f} mm ({p[0]/1000:5.2f} m), Y = {p[1]:8.1f} mm ({p[1]/1000:5.2f} m)")

    # Khởi tạo AI Engine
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

    # Khởi tạo file CSV
    try:
        log_file = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        header = [
            "timestamp", "elapsed_sec",
            "X_FGOEKF_mm", "Y_FGOEKF_mm", "X_FGOEKF_m", "Y_FGOEKF_m",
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

    tracker = RealtimeFGOEKFTracker(anchors, anchor_height=args.height, window_size=args.window)

    # ── BƯỚC KHÓA VỊ TRÍ BAN ĐẦU: Thu thập đủ 4 Anchor để giải LSE trước khi in ─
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
        aid = normalize_anchor_id(parts[0])
        if aid not in anchors:
            continue
        try:
            rng_raw = float(parts[1])
            fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
            std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
            cir_vals = []
            for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                clean_str = x.rstrip("|").strip()
                try:
                    if clean_str.startswith("0x") or clean_str.startswith("0X") or any(ch in "abcdefABCDEF" for ch in clean_str):
                        val = float(int(clean_str, 16))
                    else:
                        val = float(clean_str)
                    cir_vals.append(float(np.clip(val, 0, 65535)))
                except (ValueError, TypeError):
                    cir_vals.append(0.0)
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

    # Khóa ngay vị trí xuất phát chính xác
    if len(warmup_ranges) >= 3:
        cur_pos, cur_lse, _ = tracker.process_cycle(
            cycle_t=time.time(),
            v=0.0,
            deg=0.0,
            cycle_ranges_3d=warmup_ranges,
            cycle_biases=warmup_biases,
            cycle_plos=warmup_plos
        )
        print(f"🎯 ĐÃ KHÓA VỊ TRÍ XUẤT PHÁT: X = {cur_pos[0]:.1f} mm ({cur_pos[0]/1000.0:.3f} m), Y = {cur_pos[1]:.1f} mm ({cur_pos[1]/1000.0:.3f} m)")
    else:
        print("⚠️ Đang chờ tín hiệu UWB để khóa vị trí ban đầu...")
    print("🧭 ĐÃ RESET GÓC HƯỚNG YAW VỀ 0.0° (Khóa mốc hướng xuất phát theo bản đồ)")

    print("-" * 72)
    print("▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME")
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

    # Dữ liệu tích lũy của 1 chu kỳ quét anchor
    curr_cycle_ranges = {}
    curr_cycle_biases = {}
    curr_cycle_plos = {}
    anchors_in_cycle = set()
    cycle_buffered_rows = []

    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Tín hiệu từ Robot: Đã hoàn thành lộ trình ($DONE)!")
                break

            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
                # Chống trễ hàng đợi (Lag Queue Prevention): Nếu hàng đợi bị ứ đọng > 8 gói,
                # xả nhanh các gói cũ để luôn bám sát thời gian thực tức thì (< 0.05s).
                while cir_queue.qsize() > 8:
                    try:
                        recv_time, raw_line = cir_queue.get_nowait()
                    except Empty:
                        break
            except Empty:
                continue

            clean_line = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]
            if len(parts) < N_META_FIELDS:
                continue

            aid = normalize_anchor_id(parts[0])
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
                for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                    clean_str = x.rstrip("|").strip()
                    try:
                        if clean_str.startswith("0x") or clean_str.startswith("0X") or any(ch in "abcdefABCDEF" for ch in clean_str):
                            val = float(int(clean_str, 16))
                        else:
                            val = float(clean_str)
                        cir_vals.append(float(np.clip(val, 0, 65535)))
                    except (ValueError, TypeError):
                        cir_vals.append(0.0)
                if len(cir_vals) < N_CIR:
                    cir_vals.extend([0.0] * (N_CIR - len(cir_vals)))
            except (ValueError, TypeError):
                continue

            # Lấy thông tin tốc độ và hướng xe hiện tại
            cur_v, cur_deg = 0.0, 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            # Vector 57D: 50 CIR + 7 PHY (dùng cự ly 3D thô theo tập huấn luyện)
            phy_vec = [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw]
            feat_57d = np.array(cir_vals[:N_CIR] + phy_vec, dtype=np.float32)

            # Dự đoán bias và trạng thái kênh qua Tiny 1D-CNN
            bias_hat, probs = ai_engine.predict(feat_57d)
            if not np.isfinite(bias_hat):
                bias_hat = 0.0
            bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))
            if probs is not None:
                cls_idx = int(np.argmax(probs))
                p_los = float(probs[0])
                state_str = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"Class_{cls_idx}"
            else:
                # Tính xác suất LOS động dựa trên độ lớn Bias ước lượng từ Tiny CNN:
                # Bias nhỏ (< 150mm): Kênh thoáng LOS (P_LOS cao ~ 80-95%)
                # Bias trung bình (150-300mm): Che chắn nhẹ (P_LOS ~ 40-70%)
                # Bias lớn (> 350mm): Xung trễ NLOS mạnh (P_LOS < 20%)
                z_bias = float(np.clip((bias_hat - 200.0) / 75.0, -15.0, 15.0))
                p_los = float(np.clip(1.0 / (1.0 + np.exp(z_bias)), 0.05, 0.95))
                if p_los >= 0.70:
                    state_str = "LOS"
                elif p_los >= 0.35:
                    state_str = "NLOS (Board)"
                else:
                    state_str = "NLOS (Table)"

            # Hạ 3D về 2D với h = 1200mm
            r2d = tracker.project_3d_to_2d(rng_raw)
            rng_corr_2d = max(10.0, r2d - bias_hat)

            # Nếu anchor này đã có trong chu kỳ hiện tại -> chu kỳ cũ kết thúc, xử lý ngay nếu đủ >= 3 anchor
            if aid in anchors_in_cycle and len(anchors_in_cycle) >= 3:
                cur_pos, cur_lse, _ = tracker.process_cycle(
                    cycle_t=recv_time,
                    v=cur_v,
                    deg=cur_deg,
                    cycle_ranges_3d=curr_cycle_ranges,
                    cycle_biases=curr_cycle_biases,
                    cycle_plos=curr_cycle_plos
                )
                curr_cycle_ranges.clear()
                curr_cycle_biases.clear()
                curr_cycle_plos.clear()
                anchors_in_cycle.clear()

                now = time.time()
                elapsed_sec = round(now - start_time, 4)
                lse_x = cur_lse[0] if cur_lse is not None else cur_pos[0]
                lse_y = cur_lse[1] if cur_lse is not None else cur_pos[1]

                for item in cycle_buffered_rows:
                    total_records += 1
                    row = [
                        f"{item['recv_time']:.4f}",
                        f"{elapsed_sec:.4f}",
                        f"{cur_pos[0]:.2f}",
                        f"{cur_pos[1]:.2f}",
                        f"{cur_pos[0]/1000.0:.4f}",
                        f"{cur_pos[1]/1000.0:.4f}",
                        f"{lse_x:.2f}",
                        f"{lse_y:.2f}",
                        f"{item['cur_v']:.2f}",
                        f"{item['cur_deg']:.2f}",
                        item["aid"],
                        f"{item['rng_raw']:.1f}",
                        f"{item['r2d']:.1f}",
                        f"{item['bias_hat']:.2f}",
                        f"{item['rng_corr_2d']:.1f}",
                        f"{item['p_los']:.3f}",
                        item["state_str"]
                    ] + [int(round(c)) for c in item["cir_vals"]]
                    csv_writer.writerow(row)

                cycle_buffered_rows.clear()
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
                        f"\r[{t_str}] [FGO-EKF #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
                        f"X: {x_mm:7.1f} mm ({x_m:5.2f} m)  |  "
                        f"Y: {y_mm:7.1f} mm ({y_m:5.2f} m)  |  "
                        f"LSE: ({lx_m:4.2f}m, {ly_m:4.2f}m)  |  "
                        f"V: {cur_v:4.1f}  Yaw: {cur_deg:5.1f}°  | Ghi: {total_records} mẫu ",
                        end="",
                        flush=True
                    )

            curr_cycle_ranges[aid] = rng_raw
            curr_cycle_biases[aid] = bias_hat
            curr_cycle_plos[aid] = p_los
            anchors_in_cycle.add(aid)

            # Thu thập dữ liệu CIR của từng anchor trong chu kỳ quét
            cycle_buffered_rows.append({
                "recv_time": recv_time,
                "cur_v": cur_v,
                "cur_deg": cur_deg,
                "aid": aid,
                "rng_raw": rng_raw,
                "r2d": r2d,
                "bias_hat": bias_hat,
                "rng_corr_2d": rng_corr_2d,
                "p_los": p_los,
                "state_str": state_str,
                "cir_vals": cir_vals[:N_CIR]
            })

            # CHỈ KHI NHẬN ĐỦ 4 ANCHOR MỚI CHẠY THUẬT TOÁN ĐỊNH VỊ VÀ GHI DỮ LIỆU
            if len(anchors_in_cycle) >= len(anchors):
                cur_pos, cur_lse, _ = tracker.process_cycle(
                    cycle_t=recv_time,
                    v=cur_v,
                    deg=cur_deg,
                    cycle_ranges_3d=curr_cycle_ranges,
                    cycle_biases=curr_cycle_biases,
                    cycle_plos=curr_cycle_plos
                )
                curr_cycle_ranges.clear()
                curr_cycle_biases.clear()
                curr_cycle_plos.clear()
                anchors_in_cycle.clear()

                now = time.time()
                elapsed_sec = round(now - start_time, 4)
                lse_x = cur_lse[0] if cur_lse is not None else cur_pos[0]
                lse_y = cur_lse[1] if cur_lse is not None else cur_pos[1]

                for item in cycle_buffered_rows:
                    total_records += 1
                    row = [
                        f"{item['recv_time']:.4f}",
                        f"{elapsed_sec:.4f}",
                        f"{cur_pos[0]:.2f}",
                        f"{cur_pos[1]:.2f}",
                        f"{cur_pos[0]/1000.0:.4f}",
                        f"{cur_pos[1]/1000.0:.4f}",
                        f"{lse_x:.2f}",
                        f"{lse_y:.2f}",
                        f"{item['cur_v']:.2f}",
                        f"{item['cur_deg']:.2f}",
                        item["aid"],
                        f"{item['rng_raw']:.1f}",
                        f"{item['r2d']:.1f}",
                        f"{item['bias_hat']:.2f}",
                        f"{item['rng_corr_2d']:.1f}",
                        f"{item['p_los']:.3f}",
                        item["state_str"]
                    ] + [int(round(c)) for c in item["cir_vals"]]
                    csv_writer.writerow(row)

                cycle_buffered_rows.clear()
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
                        f"\r[{t_str}] [FGO-EKF #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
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
        print("              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU ĐỊNH VỊ")
        print("=" * 72)
        print(f"• Đường dẫn file CSV       : {Path(out_filename).resolve()}")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {duration:.2f} giây ({total_records/max(0.1, duration):.1f} Hz)")
        print(f"• Tọa độ FGO-EKF kết thúc  : X = {cur_pos[0]:+.1f} mm ({cur_pos[0]/1000.0:+.3f} m)")
        print(f"                             Y = {cur_pos[1]:+.1f} mm ({cur_pos[1]/1000.0:+.3f} m)")
        if cur_lse is not None:
            print(f"• Tọa độ LSE (4-Anchor)    : X = {cur_lse[0]:+.1f} mm ({cur_lse[0]/1000.0:+.3f} m)")
            print(f"                             Y = {cur_lse[1]:+.1f} mm ({cur_lse[1]/1000.0:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
