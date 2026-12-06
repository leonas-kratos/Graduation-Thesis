#!/usr/bin/env python3
"""
realtime_pc_ukf.py
==================
Định vị thời gian thực: PC-SF-MCCUKF / PC-UKF / SF-MCCUKF.
Kế thừa nguyên bản 100% cấu trúc thực thi, kết nối phần cứng và luồng điều khiển của realtime_lse.py.
"""

import argparse
import csv
from datetime import datetime
import math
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

# Tham số mặc định
DEFAULT_PC_Q_XY      = 5.0       # mm^2
DEFAULT_PC_R_BASE    = 3000.0    # mm^2
DEFAULT_PC_R_SCALE   = 80.0
DEFAULT_CONSENSUS_GATE = 2.2     # Ngưỡng đồng thuận theo số lần độ lệch chuẩn sigma
DEFAULT_MCC_BW       = 250.0     # mm (Correntropy bandwidth)
DEFAULT_HEIGHT       = 1200.0    # mm


# ========================================================================
#  KERNELS THUẬN TÚY NUMPY CHO THUẬT TOÁN
# ========================================================================
def _pc_scores_v3_nb(innov, pzz_diag, gate=DEFAULT_CONSENSUS_GATE):
    """
    Cơ chế đồng thuận theo chuẩn đo lường (Pairwise Mahalanobis Consensus Gate):
    - Khắc phục triệt để lỗi kẹt ở Score ~ 0.5 của Student-t + MAD cũ.
    - Chuẩn hóa chênh lệch theo hiệp phương sai đổi mới sqrt(sigma_i^2 + sigma_j^2).
    - Inlier đồng thuận được Score ~ 1.0 (R = R_base).
    - Outlier mâu thuẫn bị phạt giảm Score -> 0.0 (R = R_base * (1 + R_scale)).
    """
    n = len(innov)
    scores = np.zeros(n)
    for i in range(n):
        s = 0.0
        for j in range(n):
            if i != j:
                sigma_ij = math.sqrt(max(pzz_diag[i] + pzz_diag[j], 1e-6))
                delta = abs(innov[i] - innov[j]) / sigma_ij
                if delta <= gate:
                    aff = 1.0
                else:
                    aff = math.exp(-0.5 * ((delta - gate) ** 2))
                s += aff
        scores[i] = s / (n - 1)
    return scores

def pc_ukf_cycle_step(x, P, z_raw, anchors, q_xy, r_base, r_scale, ah):
    n = 2
    alpha = 1e-3; beta = 2.0; kappa = 0.0
    lam = alpha**2 * (n + kappa) - n
    c = n + lam
    wm = np.full(2*n + 1, 0.5 / c)
    wc = wm.copy()
    wm[0] = lam / c
    wc[0] = lam / c + (1.0 - alpha**2 + beta)
    
    P[0, 0] += q_xy
    P[1, 1] += q_xy
    
    L = np.linalg.cholesky(c * ((P + P.T) / 2.0 + np.eye(n) * 1e-9))
    sp = np.empty((2*n + 1, n))
    sp[0] = x
    for j in range(n):
        sp[j+1] = x + L[:, j]
        sp[n+j+1] = x - L[:, j]
        
    z_sp = np.empty((2*n + 1, 4))
    for j in range(2*n + 1):
        for a in range(4):
            dx = sp[j, 0] - anchors[a, 0]
            dy = sp[j, 1] - anchors[a, 1]
            z_sp[j, a] = math.sqrt(dx*dx + dy*dy + ah*ah)
    z_hat = wm @ z_sp
    
    pzz_diag = np.full(4, r_base)
    for j in range(2*n + 1):
        dz = z_sp[j] - z_hat
        pzz_diag += wc[j] * dz**2
        
    innov = z_raw - z_hat
    scores = _pc_scores_v3_nb(innov, pzz_diag)
    
    R_mat = np.zeros((4, 4))
    for a in range(4):
        R_mat[a, a] = r_base * (1.0 + r_scale * (1.0 - scores[a]))
        
    Pzz = R_mat.copy()
    Pxz = np.zeros((n, 4))
    for j in range(2*n + 1):
        dz = z_sp[j] - z_hat
        dx = sp[j] - x
        Pzz += wc[j] * np.outer(dz, dz)
        Pxz += wc[j] * np.outer(dx, dz)
        
    K = Pxz @ np.linalg.inv(Pzz)
    x += K @ innov
    P -= K @ Pzz @ K.T
    P = (P + P.T) / 2.0 + np.eye(n) * 1e-9
    return x, P, scores

def hybrid_pc_sf_mccukf_step(x, P, z_raw, dt, v, theta, anchors, q_xy, r_base, r_scale, bw):
    n = 4
    alpha = 1e-3; beta = 2.0; kappa = 0.0
    lam = alpha**2 * (n + kappa) - n
    wm = np.full(2*n + 1, 0.5 / (n + lam))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = lam / (n + lam) + (1.0 - alpha**2 + beta)
    
    # 1. Predict
    x[0] += v * math.cos(theta) * dt
    x[1] += v * math.sin(theta) * dt
    x[2] = v
    x[3] = theta
    
    P[0, 0] += q_xy
    P[1, 1] += q_xy
    P[2, 2] += 10.0**2
    P[3, 3] += (1.0 * math.pi / 180.0)**2
    
    # 2. Sigma points
    c = n + lam
    P_sym = (P + P.T) / 2.0 + np.eye(n) * 1e-9
    L = np.linalg.cholesky(c * P_sym)
    sp = np.empty((2*n + 1, n))
    sp[0] = x
    for j in range(n):
        sp[j+1] = x + L[:, j]
        sp[n+j+1] = x - L[:, j]
        
    z_sp = np.empty((2*n + 1, 4))
    for j in range(2*n + 1):
        for a in range(4):
            dx = sp[j, 0] - anchors[a, 0]
            dy = sp[j, 1] - anchors[a, 1]
            z_sp[j, a] = math.sqrt(dx*dx + dy*dy) + 1e-9
    z_hat = wm @ z_sp
    
    pzz_diag = np.full(4, r_base)
    for j in range(2*n + 1):
        dz = z_sp[j] - z_hat
        pzz_diag += wc[j] * dz**2
        
    innov = z_raw - z_hat
    scores = _pc_scores_v3_nb(innov, pzz_diag)
    
    for a in range(4):
        ax = anchors[a, 0]
        ay = anchors[a, 1]
        r2d = z_raw[a]
        sc = scores[a]
        
        P_sym_a = (P + P.T) / 2.0 + np.eye(n) * 1e-9
        L_a = np.linalg.cholesky(c * P_sym_a)
        sp[0] = x
        for j in range(n):
            sp[j+1] = x + L_a[:, j]
            sp[n+j+1] = x - L_a[:, j]
            
        z = np.empty(2*n + 1)
        for j in range(2*n + 1):
            dx = sp[j, 0] - ax
            dy = sp[j, 1] - ay
            z[j] = math.sqrt(dx*dx + dy*dy) + 1e-9
            
        zp = np.sum(wm * z)
        cross = np.zeros(n)
        spread = 0.0
        for j in range(2*n + 1):
            dz = z[j] - zp
            cross += wc[j] * (sp[j] - x) * dz
            spread += wc[j] * dz * dz
            
        residual = r2d - zp
        r_pc_eff = r_base * (1.0 + r_scale * (1.0 - sc))
        
        base = x.copy()
        for it in range(3):
            inno = r2d - (math.sqrt((x[0] - ax)**2 + (x[1] - ay)**2) + 1e-9)
            w_mcc = max(math.exp(-inno**2 / (2.0 * bw * bw)), 1e-4)
            total = max(1e-9, spread + r_pc_eff / w_mcc)
            x = base + cross / total * residual
            
        P -= np.outer(cross, cross) / total
        P = (P + P.T) / 2.0 + np.eye(n) * 1e-9
        
    return x, P, scores

def sf_mccukf_no_pc_step(x, P, z_raw, dt, v, theta, anchors, q_xy, r_base, bw):
    n = 4
    alpha = 1e-3; beta = 2.0; kappa = 0.0
    lam = alpha**2 * (n + kappa) - n
    wm = np.full(2*n + 1, 0.5 / (n + lam))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = lam / (n + lam) + (1.0 - alpha**2 + beta)
    
    x[0] += v * math.cos(theta) * dt
    x[1] += v * math.sin(theta) * dt
    x[2] = v
    x[3] = theta
    
    P[0, 0] += q_xy
    P[1, 1] += q_xy
    P[2, 2] += 10.0**2
    P[3, 3] += (1.0 * math.pi / 180.0)**2
    
    c = n + lam
    sp = np.empty((2*n + 1, n))
    
    for a in range(4):
        ax = anchors[a, 0]
        ay = anchors[a, 1]
        r2d = z_raw[a]
        
        P_sym_a = (P + P.T) / 2.0 + np.eye(n) * 1e-9
        L_a = np.linalg.cholesky(c * P_sym_a)
        sp[0] = x
        for j in range(n):
            sp[j+1] = x + L_a[:, j]
            sp[n+j+1] = x - L_a[:, j]
            
        z = np.empty(2*n + 1)
        for j in range(2*n + 1):
            dx = sp[j, 0] - ax
            dy = sp[j, 1] - ay
            z[j] = math.sqrt(dx*dx + dy*dy) + 1e-9
            
        zp = np.sum(wm * z)
        cross = np.zeros(n)
        spread = 0.0
        for j in range(2*n + 1):
            dz = z[j] - zp
            cross += wc[j] * (sp[j] - x) * dz
            spread += wc[j] * dz * dz
            
        residual = r2d - zp
        base = x.copy()
        for it in range(3):
            inno = r2d - (math.sqrt((x[0] - ax)**2 + (x[1] - ay)**2) + 1e-9)
            w_mcc = max(math.exp(-inno**2 / (2.0 * bw * bw)), 1e-4)
            total = max(1e-9, spread + r_base / w_mcc)
            x = base + cross / total * residual
        P -= np.outer(cross, cross) / total
        P = (P + P.T) / 2.0 + np.eye(n) * 1e-9
        
    return x, P


# ========================================================================
#  LỚP TRACKER ĐỊNH VỊ
# ========================================================================
class RealtimeTrackerCore:
    def __init__(self, algo, anchors_dict, anchor_height=DEFAULT_HEIGHT,
                 q_xy=DEFAULT_PC_Q_XY, r_base=DEFAULT_PC_R_BASE, r_scale=DEFAULT_PC_R_SCALE, bw=DEFAULT_MCC_BW):
        self.algo = algo
        self.anchor_keys = sorted(list(anchors_dict.keys()))
        self.anchors = np.array([anchors_dict[k] for k in self.anchor_keys], dtype=np.float64)
        self.h = float(anchor_height)
        self.q_xy = float(q_xy)
        self.r_base = float(r_base)
        self.r_scale = float(r_scale)
        self.bw = float(bw)
        
        self.last_ts = None
        self.initialized = False
        
        if self.algo == 'PC-UKF':
            self.x = np.array([self.anchors[:, 0].mean(), self.anchors[:, 1].mean()])
            self.P = np.eye(2) * 1e4
        else:
            self.x = np.zeros(4, dtype=np.float64)
            self.x[0] = self.anchors[:, 0].mean()
            self.x[1] = self.anchors[:, 1].mean()
            self.P = np.diag(np.array([500.0**2, 500.0**2, 200.0**2, (45.0 * math.pi / 180.0)**2], dtype=np.float64))

    def project_3d_to_2d(self, r3d: float) -> float:
        r2 = r3d * r3d - self.h * self.h
        return float(np.sqrt(max(10.0, r2)))

    def initialize_position(self, p0):
        if p0 is not None:
            self.x[0] = float(p0[0])
            self.x[1] = float(p0[1])
            self.initialized = True

    def process_cycle(self, cycle_t, v, deg, cycle_ranges_3d):
        dt = cycle_t - self.last_ts if self.last_ts is not None else 0.025
        dt = max(0.0001, min(dt, 0.5))
        self.last_ts = cycle_t
        
        z_3d = np.array([cycle_ranges_3d[k] for k in self.anchor_keys], dtype=np.float64)
        z_2d = np.array([self.project_3d_to_2d(val) for val in z_3d], dtype=np.float64)
        
        if not self.initialized:
            a = 2.0 * (self.anchors[1:] - self.anchors[0])
            b = z_2d[0]**2 - z_2d[1:]**2 + np.sum(self.anchors[1:]**2, axis=1) - np.sum(self.anchors[0]**2)
            try:
                p0 = np.linalg.lstsq(a, b, rcond=None)[0]
                self.x[0] = p0[0]; self.x[1] = p0[1]
            except Exception:
                pass
            self.initialized = True
                
        if self.algo == 'PC-UKF':
            self.x, self.P, _ = pc_ukf_cycle_step(
                self.x, self.P, z_3d, self.anchors, self.q_xy, self.r_base, self.r_scale, self.h
            )
        elif self.algo == 'PC-SF-MCCUKF':
            theta_rad = math.radians(float(deg))
            self.x, self.P, _ = hybrid_pc_sf_mccukf_step(
                self.x, self.P, z_2d, dt, float(v), theta_rad, self.anchors, self.q_xy, self.r_base, self.r_scale, self.bw
            )
        elif self.algo == 'SF-MCCUKF':
            theta_rad = math.radians(float(deg))
            self.x, self.P = sf_mccukf_no_pc_step(
                self.x, self.P, z_2d, dt, float(v), theta_rad, self.anchors, self.q_xy, self.r_base, self.bw
            )
            
        return self.x[:2].copy()


# ========================================================================
#  MAIN ENTRY POINT (BÊ NGUYÊN TỪ REALTIME_LSE.PY)
# ========================================================================
def main():
    parser = argparse.ArgumentParser(description="Định vị thời gian thực UWB + Robot")
    parser.add_argument("--algo", default="PC-SF-MCCUKF", choices=["PC-SF-MCCUKF", "PC-UKF", "SF-MCCUKF"])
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
    parser.add_argument("--q-xy", type=float, default=DEFAULT_PC_Q_XY)
    parser.add_argument("--r-base", type=float, default=DEFAULT_PC_R_BASE)
    parser.add_argument("--r-scale", type=float, default=DEFAULT_PC_R_SCALE)
    parser.add_argument("--bw", type=float, default=DEFAULT_MCC_BW)
    args = parser.parse_args()

    tag = args.algo.replace("-", "")
    if args.output:
        out_filename = args.output
    else:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_filename = f"realtime_{tag}_{timestamp_str}.csv"

    print("=" * 72)
    print(f"      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: {args.algo}")
    print(f"      📐 Độ cao Anchor Tag H : {args.height:.1f} mm | UWB + Robot Teleop")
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
            f"X_{tag}_mm", f"Y_{tag}_mm", f"X_{tag}_m", f"Y_{tag}_m",
            "X_LSE_mm", "Y_LSE_mm",
            "robot_v", "robot_deg",
            "anchor_id", "range_raw_3d", "range_proj_2d"
        ] + [f"cir_{i}" for i in range(N_CIR)]
        csv_writer.writerow(header)
        log_file.flush()
        print(f"📁 Tệp CSV lưu dữ liệu  : {Path(out_filename).resolve()}")
    except Exception as e:
        print(f"❌ Không thể tạo file CSV: {e}")
        sys.exit(1)

    tracker = RealtimeTrackerCore(
        args.algo, anchors, anchor_height=args.height,
        q_xy=args.q_xy, r_base=args.r_base, r_scale=args.r_scale, bw=args.bw
    )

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

    p0_lse = None
    if len(avg_warmup_ranges) == 4:
        raw_ranges_2d = {k: tracker.project_3d_to_2d(avg_warmup_ranges[k]) for k in anchor_keys}
        p0_lse = solve_lse_full(anchor_keys, anchors, raw_ranges_2d)
        tracker.initialize_position(p0_lse)

    init_x = tracker.x[0]
    init_y = tracker.x[1]
    if robot_reader:
        robot_reader.reset_yaw_zero()
    print(f"🎯 ĐÃ KHÓA VỊ TRÍ XUẤT PHÁT: X = {init_x:.1f} mm ({init_x/1000.0:.3f} m), Y = {init_y:.1f} mm ({init_y/1000.0:.3f} m)")
    print("🧭 ĐÃ RESET GÓC HƯỚNG YAW VỀ 0.0° (Khóa mốc hướng xuất phát theo bản đồ)")

    print("-" * 72)
    print(f"▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME: {args.algo}")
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
    cur_pos = tracker.x[:2].copy()
    cur_lse = cur_pos.copy()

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
                # 4-Anchor LSE song song
                r2d_dict = {k: tracker.project_3d_to_2d(curr_cycle_ranges[k]) for k in anchor_keys}
                lp = solve_lse_full(anchor_keys, anchors, r2d_dict, init_pos=cur_lse)
                if lp is not None:
                    cur_lse = lp.copy()

                cur_pos = tracker.process_cycle(
                    cycle_t=recv_time,
                    v=cur_v,
                    deg=cur_deg,
                    cycle_ranges_3d=curr_cycle_ranges
                )
                anchors_in_cycle.clear()
            elif cur_pos is None:
                cur_pos = tracker.x[:2].copy()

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
                    f"\r[{t_str}] [{args.algo} #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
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
        print(f"              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU ĐỊNH VỊ {args.algo}")
        print("=" * 72)
        print(f"• Đường dẫn file CSV       : {Path(out_filename).resolve()}")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {duration:.2f} giây ({total_records/max(0.1, duration):.1f} Hz)")
        print(f"• Tọa độ kết thúc          : X = {cur_pos[0]:+.1f} mm ({cur_pos[0]/1000.0:+.3f} m)")
        print(f"                             Y = {cur_pos[1]:+.1f} mm ({cur_pos[1]/1000.0:+.3f} m)")
        if cur_lse is not None:
            print(f"• Tọa độ LSE (4-Anchor)    : X = {cur_lse[0]:+.1f} mm ({cur_lse[0]/1000.0:+.3f} m)")
            print(f"                             Y = {cur_lse[1]:+.1f} mm ({cur_lse[1]/1000.0:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
