#!/usr/bin/env python3
"""
realtime_mcc.py  –  SF-UKF / SF-MCCUKF định vị UWB realtime
=============================================================

Khởi tạo vị trí bằng RealtimePureLSETracker (giống realtime_lse.py):
  - Warmup: chờ đủ 4 anchor, giải LSE batch → state ban đầu.
  - Sau đó: mỗi measurement → 1 bước predict + 1 bước UKF/MCC-UKF.

Observation mỗi bước: z = r_2D (1 scalar) → R chỉ 1 tham số.
State: [x, y, v, θ]  (mm, mm, mm/s, rad)

Tham số cần chỉnh (tổng 5):
  --q-xy      Q vị trí (mm²)
  --q-v       Q vận tốc ((mm/s)²)
  --q-theta   Q hướng (rad²)
  --r-uwb     R đo khoảng cách (mm²)
  --sigma-mcc σ MCC (mm); 0 = dùng UKF thuần

Thuật toán: --algo SF-UKF | SF-MCCUKF  (mặc định SF-MCCUKF)
"""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
from queue import Queue, Empty
import re
import sys
import threading
import time

import numpy as np
from typing import Dict, Optional

from uwb_common import (
    load_anchor_setup, auto_detect_ports,
    RobotReader, CirReader, SimReaderThread, KeyboardTeleop, KeyboardListener,
    solve_lse_full,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS
)

# Import LSE tracker y hệt realtime_lse.py
from realtime_lse import RealtimePureLSETracker

# ───────────────────────────────────────────────────────────────────────────
#  Tham số mặc định
# ───────────────────────────────────────────────────────────────────────────
DEFAULT_Q_XY      = 150.0
DEFAULT_Q_V       = 1000.0
DEFAULT_Q_THETA   = 0.05
DEFAULT_R_UWB     = 800.0
DEFAULT_SIGMA_MCC = 400.0

DEFAULT_SPIKE_TH  = 800.0  # Ngưỡng ngắt ngoại lai spike (mm)

UKF_ALPHA = 1e-3
UKF_BETA  = 2.0
UKF_KAPPA = 0.0

ALL_ALGOS = ["SF-UKF", "SF-MCCUKF", "LSE"]


# ───────────────────────────────────────────────────────────────────────────
#  SF-UKF / SF-MCCUKF Tracker
# ───────────────────────────────────────────────────────────────────────────
class SFMCCUKFTracker:
    """
    UKF/MCC-UKF per-measurement.
    Vị trí ban đầu lấy từ RealtimePureLSETracker (warmup batch 4-anchor).
    """

    def __init__(self, anchors: dict, h: float = 1200.0,
                 Q_xy: float = DEFAULT_Q_XY,
                 Q_v: float = DEFAULT_Q_V,
                 Q_theta: float = DEFAULT_Q_THETA,
                 R_uwb: float = DEFAULT_R_UWB,
                 sigma_mcc: Optional[float] = DEFAULT_SIGMA_MCC,
                 alpha: float = UKF_ALPHA,
                 beta: float = UKF_BETA,
                 kappa: float = UKF_KAPPA):
        self.anchors     = anchors
        self.anchor_keys = sorted(anchors.keys())
        self.h           = float(h)
        self.sigma_mcc   = float(sigma_mcc) if sigma_mcc else None
        self.R_scalar    = float(R_uwb)

        n = 4
        self.n = n
        lam = alpha ** 2 * (n + kappa) - n
        self.lam    = lam
        c           = n + lam
        self.Wm     = np.full(2 * n + 1, 0.5 / c)
        self.Wc     = self.Wm.copy()
        self.Wm[0]  = lam / c
        self.Wc[0]  = lam / c + (1.0 - alpha ** 2 + beta)
        self.sqrt_c = math.sqrt(abs(c))

        self.Q = np.diag([Q_xy, Q_xy, Q_v, Q_theta]).astype(np.float64)
        self.R = float(R_uwb)

        self.x  = np.zeros(n, dtype=np.float64)
        self.P  = np.diag([1e6, 1e6, 1e4, 1.0])
        self.initialized = False
        self.last_ts: Optional[float] = None

    # ── Helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _wrap(a):
        return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi

    def _h_proj(self, r3d: float) -> float:
        return float(np.sqrt(max(1.0, r3d * r3d - self.h * self.h)))

    def _sigma_points(self) -> np.ndarray:
        n   = self.n
        pts = np.empty((2 * n + 1, n), dtype=np.float64)
        pts[0] = self.x
        try:
            L = np.linalg.cholesky(self.P * self.sqrt_c ** 2)
        except np.linalg.LinAlgError:
            eigv, eigvec = np.linalg.eigh(self.P)
            eigv = np.maximum(eigv, 1e-6)
            L = eigvec @ np.diag(np.sqrt(eigv * self.sqrt_c ** 2))
        for i in range(n):
            pts[i + 1]     = self.x + L[:, i]
            pts[i + 1 + n] = self.x - L[:, i]
        return pts

    def _f(self, x: np.ndarray, dt: float) -> np.ndarray:
        px, py, v, th = x
        return np.array([px + v * math.cos(th) * dt,
                         py + v * math.sin(th) * dt,
                         v,
                         self._wrap(th)])

    def _hobs(self, x: np.ndarray, apos: np.ndarray) -> float:
        dx = x[0] - apos[0]; dy = x[1] - apos[1]
        return math.sqrt(dx * dx + dy * dy + 1e-8)

    # ── Khởi tạo state từ LSE warmup ─────────────────────────────────────
    def init_from_lse(self, pos: np.ndarray, v: float = 0.0, theta: float = 0.0):
        self.x[:2] = pos
        self.x[2]  = float(v)
        self.x[3]  = float(theta)
        self.P     = np.diag([100.0, 100.0, 1e4, 1.0])   # tin LSE, nhưng v/θ còn ẩn
        self.initialized = True

    # ── Predict ───────────────────────────────────────────────────────────
    def _predict(self, dt: float, v_meas: float, theta_meas: float):
        self.x[2] = float(v_meas)
        self.x[3] = float(theta_meas)
        spts  = self._sigma_points()
        spts_p = np.array([self._f(sp, dt) for sp in spts])
        xp = np.einsum("i,ij->j", self.Wm, spts_p)
        xp[3] = self._wrap(xp[3])
        diff = spts_p - xp
        diff[:, 3] = self._wrap(diff[:, 3])
        Pp = np.einsum("i,ij,ik->jk", self.Wc, diff, diff) + self.Q
        self.x = xp
        self.P = Pp

    # ── Update UKF ────────────────────────────────────────────────────────
    def _update_ukf(self, z: float, apos: np.ndarray):
        spts  = self._sigma_points()
        z_sp  = np.array([self._hobs(sp, apos) for sp in spts])
        zp    = np.dot(self.Wm, z_sp)
        Pzz   = np.dot(self.Wc, (z_sp - zp) ** 2) + self.R
        Pxz   = np.einsum("i,ij->j", self.Wc, (spts - self.x) * (z_sp - zp)[:, None])
        K     = Pxz / Pzz
        self.x = self.x + K * (z - zp)
        self.x[3] = self._wrap(self.x[3])
        self.P = self.P - np.outer(K, K) * Pzz

    # ── Update MCC-UKF ────────────────────────────────────────────────────
    def _update_mcc(self, z: float, apos: np.ndarray, v_mm_s: float = 0.0):
        spts  = self._sigma_points()
        z_sp  = np.array([self._hobs(sp, apos) for sp in spts])
        zp    = np.dot(self.Wm, z_sp)
        innov = z - zp
        
        # Bandwidth Correntropy tự thích nghi theo vận tốc di chuyển của xe (Velocity-Adaptive MCC):
        # Khi xe dừng hoặc đi chậm, sigma siết chặt để lọc nhiễu UWB;
        # Khi xe tăng tốc, sigma mở rộng tuyến tính theo tốc độ để không làm chậm trễ vị trí.
        v_speed = abs(v_mm_s)
        sigma_dyn = self.sigma_mcc + 2.0 * v_speed
        
        w_mcc = max(math.exp(-innov ** 2 / (2.0 * sigma_dyn ** 2)), 1e-4)
        R_eff = self.R / w_mcc
        Pzz   = np.dot(self.Wc, (z_sp - zp) ** 2) + R_eff
        Pxz   = np.einsum("i,ij->j", self.Wc, (spts - self.x) * (z_sp - zp)[:, None])
        K     = Pxz / Pzz
        self.x = self.x + K * innov
        self.x[3] = self._wrap(self.x[3])
        self.P = self.P - np.outer(K, K) * Pzz

    # ── Đảm bảo P PD ─────────────────────────────────────────────────────
    def _fix_P(self):
        self.P = 0.5 * (self.P + self.P.T)
        min_eig = np.linalg.eigvalsh(self.P).min()
        if min_eig < 1e-6:
            self.P += np.eye(self.n) * (1e-6 - min_eig)

    # ── Public step ───────────────────────────────────────────────────────
    def step(self, timestamp: float, aid: str,
             r3d: float, v_mm_s: float, theta_rad: float) -> np.ndarray:
        """Trả về [x, y] mm."""
        if not self.initialized:
            return np.full(2, np.nan)

        r2d  = self._h_proj(r3d)
        dt   = max(timestamp - self.last_ts, 1e-4) if self.last_ts is not None else 0.05
        self.last_ts = timestamp

        self._predict(dt, v_mm_s, theta_rad)
        apos = np.asarray(self.anchors[aid], dtype=np.float64)
        if self.sigma_mcc is not None:
            self._update_mcc(r2d, apos, v_mm_s)
        else:
            self._update_ukf(r2d, apos)
        self._fix_P()
        return self.x[:2].copy()


# ───────────────────────────────────────────────────────────────────────────
#  MAIN
# ───────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Định vị realtime SF-UKF / SF-MCCUKF – khởi tạo bằng LSE."
    )
    parser.add_argument("--algo", default="SF-MCCUKF", choices=ALL_ALGOS)
    parser.add_argument("--alt",  action="append", default=[], choices=ALL_ALGOS,
                        help="Thuật toán phụ (có thể lặp)")

    # Phần cứng
    parser.add_argument("--cir-port",   type=str, default=None)
    parser.add_argument("--cir-baud",   type=int, default=DEFAULT_CIR_BAUD)
    parser.add_argument("--robot-port", type=str, default=None)
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD)
    parser.add_argument("--no-robot",   action="store_true")
    parser.add_argument("--setup",      type=str, default="setup.txt")
    parser.add_argument("--height", "-H", type=float, default=1200.0)

    # Tham số filter
    parser.add_argument("--q-xy",     type=float, default=DEFAULT_Q_XY)
    parser.add_argument("--q-v",      type=float, default=DEFAULT_Q_V)
    parser.add_argument("--q-theta",  type=float, default=DEFAULT_Q_THETA)
    parser.add_argument("--r-uwb",    type=float, default=DEFAULT_R_UWB)
    parser.add_argument("--sigma-mcc",type=float, default=DEFAULT_SIGMA_MCC,
                        help="σ MCC (mm); 0 = SF-UKF thuần")

    # Chuyển đổi IMU
    parser.add_argument("--theta-sign",   type=float, default=-1.0)
    parser.add_argument("--theta-offset", type=float, default=0.0)
    parser.add_argument("--v-scale",      type=float, default=1.0)

    # I/O
    parser.add_argument("-o", "--output", type=str, default=None)
    parser.add_argument("--sim",      type=str, default=None)
    parser.add_argument("--sim-fps",  type=float, default=20.0)
    parser.add_argument("--speed",    type=float, default=DEFAULT_TELEOP_SPEED)
    parser.add_argument("--turn",     type=float, default=DEFAULT_TELEOP_TURN)
    parser.add_argument("--no-teleop",action="store_true")
    args = parser.parse_args()

    if not (math.isfinite(args.v_scale) and args.v_scale > 0):
        parser.error("--v-scale phải dương và hữu hạn")

    algo      = args.algo
    alt_algos = list(dict.fromkeys(a for a in args.alt if a != algo))
    sigma_mcc = args.sigma_mcc if args.sigma_mcc > 0 else None
    tag       = algo.replace("-", "")
    out_file  = args.output or f"result_{tag.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    print("=" * 72)
    print(f"      🚀 ĐỊNH VỊ REALTIME: {algo}")
    if alt_algos:
        print(f"      Thuật toán phụ: {', '.join(alt_algos)}")
    print(f"      📐 H={args.height:.0f} mm | v_scale={args.v_scale}")
    print(f"      Tham số: Q_xy={args.q_xy}  Q_v={args.q_v}  Q_θ={args.q_theta}"
          f"  R={args.r_uwb}  σ_MCC={args.sigma_mcc}")
    print("=" * 72)

    anchors     = load_anchor_setup(args.setup)
    anchor_keys = sorted(anchors.keys())
    print("[*] Tọa độ Anchor hệ quy chiếu:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: X={p[0]:8.1f} mm ({p[0]/1000:5.2f} m)"
              f"  Y={p[1]:8.1f} mm ({p[1]/1000:5.2f} m)")

    # ── Khởi động hardware ───────────────────────────────────────────────
    stop_event = threading.Event()
    cir_queue  = Queue()
    sim_reader = robot_reader = cir_reader = kb_teleop = None

    if args.sim:
        print(f"[*] Chế độ GIẢ LẬP: Replay từ {args.sim} ({args.sim_fps} Hz)...")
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
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event,
                                               speed=args.speed, turn=args.turn)
                    robot_reader.kb_listener = kb_teleop
                    kb_teleop.start()
            else:
                print(f"⚠️ Không nhận được phản hồi từ Robot {robot_port}; chạy UWB độc lập.")
                robot_reader = None

    # ── Warmup LSE (Thu thập đủ 4 anchor và lấy trung bình để khử nhiễu) ──
    lse_tracker = RealtimePureLSETracker(anchors, anchor_height=args.height)
    print("⏳ Warmup LSE: đang thu thập đủ 4 anchor qua nhiều chu kỳ để tính tọa độ xuất phát chính xác nhất...")
    warmup_samples = {k: [] for k in anchor_keys}
    warmup_cycles_target = 15  # Gom 15 mẫu cho mỗi anchor
    warmup_deadline = time.monotonic() + 4.0

    while time.monotonic() < warmup_deadline and not stop_event.is_set():
        try:
            recv_time, raw_line = cir_queue.get(timeout=0.1)
        except Empty:
            continue
        clean = raw_line.rstrip("|").strip()
        parts = [p.strip() for p in clean.split(",") if p.strip()]
        if len(parts) < 2:
            continue
        raw_aid = parts[0].strip().lower()
        m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
        if not m or m.group(1) not in anchors:
            continue
        try:
            r_val = float(parts[1])
            if 100.0 <= r_val <= 30000.0:
                warmup_samples[m.group(1)].append(r_val)
        except (ValueError, TypeError):
            continue
        if all(len(warmup_samples[k]) >= warmup_cycles_target for k in anchor_keys):
            break

    # Tính cự ly trung bình cho 4 anchor để loại bỏ nhiễu rung cự ly ban đầu
    avg_warmup_ranges = {}
    for k in anchor_keys:
        if warmup_samples[k]:
            avg_warmup_ranges[k] = float(np.mean(warmup_samples[k]))

    init_pos, _, _ = lse_tracker.process_cycle(
        cycle_t=time.time(), v=0.0, deg=0.0,
        cycle_ranges_3d=avg_warmup_ranges
    )
    if init_pos is None:
        print("⚠️ Warmup LSE thất bại – dùng tâm anchor làm vị trí ban đầu.")
        init_pos = np.mean([anchors[k] for k in anchor_keys], axis=0)

    print(f"🎯 VỊ TRÍ XUẤT PHÁT (LSE): X={init_pos[0]:.1f} mm ({init_pos[0]/1000:.3f} m)"
          f"  Y={init_pos[1]:.1f} mm ({init_pos[1]/1000:.3f} m)")

    # ── Khởi tạo filter(s) ───────────────────────────────────────────────
    def make_tracker(name: str):
        if name == "LSE":
            t = RealtimePureLSETracker(anchors, anchor_height=args.height)
            t.cycle_ranges = {}
            t.last_pos = init_pos.copy()
            def lse_step(recv_time, aid, rng_raw, v_mm_s, theta_rad):
                t.cycle_ranges[aid] = rng_raw
                if len(t.cycle_ranges) >= len(anchor_keys):
                    pos, _, _ = t.process_cycle(recv_time, v_mm_s, math.degrees(theta_rad), t.cycle_ranges)
                    t.cycle_ranges.clear()
                    if pos is not None:
                        t.last_pos = pos.copy()
                return t.last_pos.copy()
            t.step = lse_step
            return t
        t = SFMCCUKFTracker(
            anchors, h=args.height,
            Q_xy=args.q_xy, Q_v=args.q_v, Q_theta=args.q_theta,
            R_uwb=args.r_uwb,
            sigma_mcc=(None if name == "SF-UKF" else sigma_mcc),
        )
        t.init_from_lse(init_pos)
        return t
    tracker      = make_tracker(algo)
    alt_trackers = {name: make_tracker(name) for name in alt_algos}

    # ── CSV ──────────────────────────────────────────────────────────────
    try:
        log_file   = open(out_file, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        hdr  = ["timestamp", "elapsed_sec", f"X_{tag}_mm", f"Y_{tag}_mm"]
        for a in alt_algos:
            at = a.replace("-", "")
            hdr += [f"X_{at}_mm", f"Y_{at}_mm"]
        hdr += ["robot_v", "robot_deg", "anchor_id", "range_raw_3d", "range_proj_2d"]
        hdr += [f"cir_{i}" for i in range(N_CIR)]
        csv_writer.writerow(hdr)
        log_file.flush()
        print(f"📁 Tệp CSV kết quả      : {Path(out_file).resolve()}")
    except Exception as e:
        print(f"❌ Không thể tạo file CSV: {e}")
        sys.exit(1)

    print("-" * 72)
    print(f"▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME: {algo}")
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
    cycle_count   = 0
    start_time    = time.time()
    last_print    = start_time
    cur_pos       = init_pos.copy()

    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Tín hiệu từ Robot: Đã hoàn thành lộ trình ($DONE)!")
                break

            # Drain queue – giữ frame mới nhất
            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
                while cir_queue.qsize() > 8:
                    try:
                        recv_time, raw_line = cir_queue.get_nowait()
                    except Empty:
                        break
            except Empty:
                continue

            # ── Parse frame ──────────────────────────────────────────────
            clean = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean.split(",") if p.strip()]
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
                    for hx in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                        try:
                            parsed_cir.append(float(int(hx.rstrip("|").strip(), 16)))
                        except Exception:
                            parsed_cir.append(0.0)
                    cir_vals = parsed_cir
            except (ValueError, TypeError):
                continue

            # ── IMU / Odometry ───────────────────────────────────────────
            cur_v = cur_deg = 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            v_mm_s    = float(cur_v) * args.v_scale
            theta_deg = args.theta_sign * float(cur_deg) + args.theta_offset
            theta_rad = math.radians(theta_deg)

            # ── Bước filter ──────────────────────────────────────────────
            new_pos = tracker.step(recv_time, aid, rng_raw, v_mm_s, theta_rad)
            if np.isfinite(new_pos).all():
                cur_pos = new_pos

            alt_positions = {}
            for aname, atrk in alt_trackers.items():
                ap = atrk.step(recv_time, aid, rng_raw, v_mm_s, theta_rad)
                alt_positions[aname] = ap

            total_records += 1
            now     = time.time()
            elapsed = round(now - start_time, 4)

            # r2d để ghi CSV
            r2d_log = tracker._h_proj(rng_raw)

            # ── Ghi CSV ──────────────────────────────────────────────────
            row = [f"{recv_time:.4f}", f"{elapsed:.4f}",
                   f"{cur_pos[0]:.2f}", f"{cur_pos[1]:.2f}"]
            for aname in alt_algos:
                ap = alt_positions.get(aname, np.full(2, np.nan))
                row += [f"{ap[0]:.2f}", f"{ap[1]:.2f}"]
            row += [f"{cur_v:.2f}", f"{cur_deg:.2f}",
                    aid, f"{rng_raw:.1f}", f"{r2d_log:.1f}"]
            row += [int(round(c)) for c in cir_vals]
            csv_writer.writerow(row)

            if total_records % 10 == 0:
                log_file.flush()

            # ── Hiển thị ─────────────────────────────────────────────────
            if now - last_print >= 0.2:
                last_print = now
                cycle_count += 1
                fps   = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]
                teleop_tag = (f"[{kb_teleop.get_status_str():^9}] "
                              if kb_teleop and kb_teleop.enabled else "")
                x_mm, y_mm = cur_pos
                print(
                    f"\r[{t_str}] [{algo} #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}"
                    f"X: {x_mm:7.1f} mm ({x_mm/1000:5.2f} m)  |  "
                    f"Y: {y_mm:7.1f} mm ({y_mm/1000:5.2f} m)  |  "
                    f"V: {v_mm_s:5.1f} mm/s  Yaw: {theta_deg:6.1f}°  | Ghi: {total_records} mẫu ",
                    end="", flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⚠️ Đã nhận tín hiệu dừng từ người dùng (Ctrl + C)...")
    except Exception as e:
        print(f"\n\n❌ Lỗi: {e}", file=sys.stderr)
    finally:
        stop_event.set()
        if kb_teleop:
            try: kb_teleop.stop()
            except Exception: pass
        if robot_reader:
            try: robot_reader.send_stop(); robot_reader.join(timeout=0.5)
            except Exception: pass
        if cir_reader:
            try: cir_reader.join(timeout=0.5)
            except Exception: pass
        if sim_reader:
            try: sim_reader.join(timeout=0.5)
            except Exception: pass
        log_file.flush()
        log_file.close()

        dur = time.time() - start_time
        print("=" * 72)
        print(f"              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU ĐỊNH VỊ {algo}")
        print("=" * 72)
        print(f"• Tệp CSV kết quả         : {Path(out_file).resolve()}")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {dur:.2f} giây ({total_records/max(0.1,dur):.1f} Hz)")
        print(f"• Tọa độ {algo} kết thúc  : X={cur_pos[0]:+.1f} mm ({cur_pos[0]/1000:+.3f} m)")
        print(f"                             Y={cur_pos[1]:+.1f} mm ({cur_pos[1]/1000:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
