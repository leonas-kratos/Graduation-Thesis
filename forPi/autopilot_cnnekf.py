#!/usr/bin/env python3
"""
autopilot_cnnekf.py
===================
Lái xe tự động theo quỹ đạo định sẵn trong setup.txt bằng CNN-EKF UWB.

Thuật toán điều hướng: Pure Pursuit
  - Tìm look-ahead point trên polyline quỹ đạo cách xe L_fw mm.
  - Tính góc lái alpha = atan2(dy, dx) - yaw_robot.
  - angular_vel = 2 * v * sin(alpha) / L_fw  (công thức Pure Pursuit chuẩn).
  - Tại mỗi waypoint góc: dừng, xoay tại chỗ về hướng đoạn tiếp theo, rồi đi tiếp.

Cách dùng:
    python3 autopilot_cnnekf.py --traj realtime
    python3 autopilot_cnnekf.py --traj rectangle --speed 0.28 --lookahead 400
    python3 autopilot_cnnekf.py --traj straight --no-robot   # debug không xe
"""

import argparse
import csv
import math
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from uwb_common import (
    DEFAULT_CIR_BAUD, DEFAULT_CIR_PORT,
    DEFAULT_ROBOT_BAUD, DEFAULT_ROBOT_PORT,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    CLASS_NAMES, N_CIR, N_META_FIELDS,
    CirReader, RobotReader, SimReaderThread,
    TinyCNNNumpyEngine, auto_detect_ports,
    compute_gdop, load_anchor_setup, normalize_yaw_deg,
    resolve_file, solve_lse_full,
)

# ── Import tracker từ file CNN-EKF đã có ────────────────────────────────────
# (giả sử cùng thư mục; nếu tên khác thì đổi import bên dưới)
try:
    from realtime_cnnekf import RealtimeCNNEKFTracker
except ImportError:
    # Fallback: copy inline nếu không import được
    from realtime_cnnekf import RealtimeCNNEKFTracker

try:
    from obstacle_avoidance import ObstacleManager
except ImportError:
    ObstacleManager = None


# ═══════════════════════════════════════════════════════════════════════════
# 1. Parse setup.txt (anchor + quỹ đạo)
# ═══════════════════════════════════════════════════════════════════════════
def parse_setup_trajs(path: str):
    """Trả về dict tên -> np.ndarray shape(N,2) (mm)."""
    trajs = {}
    num = r"(-?[\d.]+)"
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # straight: x0,y0 -> x1,y1
        m = re.match(rf"(\w+)\s*:\s*{num}\s*,\s*{num}\s*->\s*{num}\s*,\s*{num}", line)
        if m:
            trajs[m.group(1)] = np.array([
                [float(m.group(2)), float(m.group(3))],
                [float(m.group(4)), float(m.group(5))],
            ])
            continue
        # rectangle / square: WxH, start in x0,y0
        m = re.match(rf"(\w+)\s*:.*?{num}\s*x\s*{num}\s*,\s*start in\s*{num}\s*,\s*{num}", line)
        if m:
            w, h, x0, y0 = (float(m.group(i)) for i in range(2, 6))
            trajs[m.group(1)] = np.array([
                [x0,     y0],
                [x0 + w, y0],
                [x0 + w, y0 + h],
                [x0,     y0 + h],
                [x0,     y0],       # khép kín
            ])
    return trajs


# ═══════════════════════════════════════════════════════════════════════════
# 2. Pure Pursuit Helper
# ═══════════════════════════════════════════════════════════════════════════
def find_lookahead(pos: np.ndarray, poly: np.ndarray, seg_idx: int, L: float,
                   wp_idx: int = None):
    """
    Tìm look-ahead point trên polyline bắt đầu từ seg_idx.
    Trả về (point_xy, seg_idx_mới).

    Quan trọng: look-ahead KHÔNG được vượt qua waypoint cuối của đoạn hiện tại
    (poly[seg_idx+1]) — tức là chỉ tìm trên đoạn seg_idx, không nhảy sang đoạn
    tiếp theo. Việc chuyển đoạn do AutoPilot.corner_radius quyết định, không
    phải do lookahead. Điều này tránh hiện tượng xe giật/quay ngược khi gần góc.
    """
    n = len(poly) - 1  # số đoạn

    # Chỉ tìm trên đoạn hiện tại (seg_idx), không nhảy sang đoạn khác
    i = min(seg_idx, n - 1)
    a, b = poly[i], poly[i + 1]
    ab = b - a
    ab_len = np.linalg.norm(ab)

    if ab_len > 1e-3:
        ap = pos - a
        A_coef = ab_len ** 2
        B_coef = -2.0 * np.dot(ab, ap)
        C_coef = np.dot(ap, ap) - L ** 2
        disc = B_coef ** 2 - 4 * A_coef * C_coef
        if disc >= 0:
            sqrt_disc = math.sqrt(disc)
            # Lấy nghiệm lớn hơn (phía trước xe)
            t_sol = (-B_coef + sqrt_disc) / (2 * A_coef)
            # Kẹp t vào [0, 1] — KHÔNG cho vượt điểm b (waypoint góc)
            t_sol = float(np.clip(t_sol, 0.0, 1.0))
            return a + t_sol * ab, i

    # Fallback: trả về điểm cuối đoạn hiện tại
    return b, i


def angle_diff(a: float, b: float) -> float:
    """Hiệu góc a - b chuẩn hóa về [-pi, pi]."""
    d = a - b
    while d > math.pi:  d -= 2 * math.pi
    while d < -math.pi: d += 2 * math.pi
    return d


def normalize_angle(a: float) -> float:
    """Chuẩn hóa góc về [-pi, pi]."""
    while a > math.pi:  a -= 2 * math.pi
    while a < -math.pi: a += 2 * math.pi
    return a


# ═══════════════════════════════════════════════════════════════════════════
# 3. AutoPilot — thay thế KeyboardTeleop
# ═══════════════════════════════════════════════════════════════════════════
class AutoPilot(threading.Thread):
    """
    Thread điều hướng Pure Pursuit chạy ở 25 Hz.
    Nhận vị trí + yaw mới nhất từ CNN-EKF qua set_state(),
    tính lệnh vận tốc và gửi robot_reader.send_velocity().

    Fixes:
      1. Dead-band góc: |alpha| < alpha_db thì w=0 → không lắc sóng sin
      2. Initial heading: trước khi chạy, xoay về đúng hướng WP đầu tiên
      3. Speed: dùng DEFAULT_TELEOP_SPEED (0.36) làm mặc định, giống teleop
    """

    def __init__(self, robot_reader, waypoints: np.ndarray, stop_event: threading.Event,
                 speed: float = DEFAULT_TELEOP_SPEED,   # 0.36 m/s — giống teleop
                 lookahead_mm: float = 500.0,            # tăng lên giảm sóng sin
                 turn_speed: float = DEFAULT_TELEOP_TURN,
                 goal_radius_mm: float = 180.0,
                 corner_radius_mm: float = 250.0,
                 turn_tol_deg: float = 6.0,
                 alpha_deadband_deg: float = 5.0,        # FIX1: dead-band góc lái
                 max_angular: float = 1.6,
                 loop: bool = False,
                 safety_dist_mm: float = 50.0):
        super().__init__(daemon=True)
        self.robot_reader = robot_reader
        self.waypoints = waypoints
        self.stop_event = stop_event
        self.speed = float(speed)
        self.L_fw = float(lookahead_mm)
        self.turn_speed = float(turn_speed)
        self.goal_radius = float(goal_radius_mm)
        self.corner_radius = float(corner_radius_mm)
        self.turn_tol = math.radians(float(turn_tol_deg))
        self.alpha_db = math.radians(float(alpha_deadband_deg))  # FIX1
        self.max_angular = float(max_angular)
        self.loop = bool(loop)
        self.safety_dist_mm = float(safety_dist_mm)

        # Quản lý vật cản phòng 315G2
        self.obs_mgr = ObstacleManager(safety_dist_mm=self.safety_dist_mm) if ObstacleManager else None

        # State (cập nhật từ CNN-EKF thread qua set_state)
        self._lock = threading.Lock()
        self._pos = waypoints[0].copy()
        self._yaw = None
        self._state_ts = 0.0

        # Khởi tạo hướng từ 5 mẫu đầu tiên từ UWB, sau đó bám theo IMU
        self._init_samples = []          # Lưu tối đa 5 mẫu vị trí UWB đầu tiên khi xe nhích
        self._initial_heading_calib = False  # Đã hoàn thành khởi tạo góc hướng ban đầu chưa
        self._imu_offset = None          # Offset giữa góc thực tế (UWB) và góc IMU (raw_imu)
        self._current_imu_rad = 0.0

        # Internal nav state
        self._seg_idx = 0
        self._turning = False
        self._target_yaw = 0.0
        self._wp_idx = 1
        self.reached_goal = False
        self.status = "INIT"
        self.enabled = True

        self._turn_sign = None
        self._recovery_mode = False
        self._recovery_target_yaw = None

        # Cảnh báo nếu corner_radius quá nhỏ so với lookahead
        # (nếu corner_radius < L_fw thì xe có thể chạm góc trước khi trigger xoay)
        if self.corner_radius < self.L_fw * 0.6:
            print(f"⚠️  AutoPilot: corner_radius ({self.corner_radius:.0f}mm) < 0.6×lookahead "
                  f"({self.L_fw*0.6:.0f}mm) — nên tăng --corner-radius để tránh giật ở góc.")

    # ── Giao diện gọi từ ngoài ─────────────────────────────────────────
    def set_state(self, pos_mm: np.ndarray, yaw_deg: float):
        """Cập nhật vị trí + yaw từ CNN-EKF (gọi mỗi chu kỳ UWB ~20 Hz)."""
        with self._lock:
            p = np.array(pos_mm, dtype=np.float64)
            self._pos = p
            self._state_ts = time.time()
            if yaw_deg is not None:
                self._current_imu_rad = math.radians(float(yaw_deg))

            # 1. Giai đoạn thu thập 10 mẫu đầu tiên từ UWB để xác lập góc ban đầu
            if not self._initial_heading_calib:
                if len(self._init_samples) == 0:
                    self._init_samples.append(p)
                else:
                    d = float(np.linalg.norm(p - self._init_samples[-1]))
                    # Thu các mẫu có khoảng cách dịch chuyển rõ ràng (>= 10mm) để tránh nhiễu đứng yên
                    if d >= 10.0:
                        self._init_samples.append(p)

                # Khi đã thu thập đủ 10 mẫu UWB di chuyển
                if len(self._init_samples) >= 10:
                    p_start = self._init_samples[0]
                    p_end = self._init_samples[-1]
                    total_dist = float(np.linalg.norm(p_end - p_start))
                    if total_dist >= 30.0:
                        d_vec = p_end - p_start
                        # Góc vector di chuyển thực tế từ UWB
                        uwb_init_yaw = math.atan2(d_vec[1], d_vec[0])
                        # Khóa offset giữa góc thực tế và góc đo từ IMU:
                        # yaw_thực = imu_rad + imu_offset
                        self._imu_offset = angle_diff(uwb_init_yaw, self._current_imu_rad)
                        self._initial_heading_calib = True
                        self._yaw = uwb_init_yaw
                        print(f"\n🎯 [CALIB XONG 10 MẪU UWB]: Góc xe ban đầu = {math.degrees(uwb_init_yaw):.1f}° | Offset IMU = {math.degrees(self._imu_offset):.1f}° (Từ nay hoàn toàn tuân theo IMU)")

            # 2. Sau khi đã khởi tạo xong 10 mẫu: HOÀN TOÀN TUÂN THEO IMU
            if self._initial_heading_calib and self._imu_offset is not None:
                self._yaw = normalize_angle(self._current_imu_rad + self._imu_offset)

    def get_state(self):
        with self._lock:
            return self._pos.copy(), self._yaw, self._state_ts

    def get_status_str(self) -> str:
        return self.status

    def stop(self):
        self.enabled = False
        if self.robot_reader:
            try:
                self.robot_reader.send_stop()
            except Exception:
                pass

    # ── Vòng lặp điều hướng 25 Hz ──────────────────────────────────────
    def run(self):
        rate = 0.04     # 25 Hz
        wps = self.waypoints
        n_wps = len(wps)
        last_send = time.monotonic()

        while self.enabled and not self.stop_event.is_set():
            now = time.monotonic()
            if now - last_send < rate:
                time.sleep(0.005)
                continue
            last_send = now

            pos, yaw, ts = self.get_state()

            # ── A. Đã đến đích cuối ──────────────────────────────────
            if self._wp_idx >= n_wps:
                if not self.loop:
                    self.reached_goal = True
                    self.status = "GOAL"
                    if self.robot_reader:
                        self.robot_reader.send_stop()
                    print("\n✅ AutoPilot: ĐÃ ĐẾN ĐÍCH CUỐI — dừng xe.")
                    self.stop_event.set()
                    break
                else:
                    self._wp_idx = 1
                    self._seg_idx = 0

            wp_target = wps[self._wp_idx]
            dist_to_wp = np.linalg.norm(pos - wp_target)

            # ── B. Chế độ XOAY TẠI CHỖ (TUÂN THEO IMU) ───────
            # Khi xe cần quay (ngược hướng hoặc chuyển hướng ở góc rẽ):
            # Dùng trực tiếp góc yaw hiện tại (đã tuân theo IMU) để điều khiển xoay
            if self._recovery_mode:
                err_turn = angle_diff(self._recovery_target_yaw, yaw if yaw is not None else 0.0)

                if abs(err_turn) < self.turn_tol:
                    # Đã quay xong đúng góc
                    self._recovery_mode = False
                    self._turn_sign = None
                    self.status = "DRIVE (XOAY XONG)"
                    print(f"✅ Đã xoay xong: Lệch còn {math.degrees(err_turn):.1f}°. Bắt đầu tiến tới đích!")
                    if self.robot_reader:
                        self.robot_reader.send_velocity(0.0, 0.0)
                    time.sleep(0.15)
                else:
                    if self._turn_sign is None:
                        # err_turn > 0: quay trái (w > 0); err_turn < 0: quay phải (w < 0)
                        self._turn_sign = 1.0 if err_turn >= 0 else -1.0
                    factor = min(1.0, abs(err_turn) / math.radians(25.0))
                    w = self._turn_sign * max(0.35, self.turn_speed * factor)
                    self.status = f"REC-IMU {math.degrees(err_turn):+.1f}° (Yaw={math.degrees(yaw if yaw is not None else 0.0):.0f}°)"
                    if self.robot_reader:
                        self.robot_reader.send_velocity(0.0, w)
                continue

            if self._turning:
                err = angle_diff(self._target_yaw, yaw if yaw is not None else 0.0)

                if abs(err) < self.turn_tol:
                    self._turning = False
                    self._turn_sign = None
                    self.status = "DRIVE"
                    if self.robot_reader:
                        self.robot_reader.send_velocity(0.0, 0.0)
                    time.sleep(0.12)
                else:
                    if self._turn_sign is None:
                        self._turn_sign = 1.0 if err >= 0 else -1.0
                    factor = min(1.0, abs(err) / math.radians(20.0))
                    w = self._turn_sign * max(0.3, self.turn_speed * factor)
                    self.status = f"TURN {math.degrees(err):+.1f}° (Yaw={math.degrees(yaw if yaw is not None else 0.0):.0f}°)"
                    if self.robot_reader:
                        self.robot_reader.send_velocity(0.0, w)
                continue

            # ── C. Đến gần waypoint góc → kích hoạt xoay ────────────
            if dist_to_wp < self.corner_radius and self._wp_idx < n_wps - 1:
                # Hướng của đoạn tiếp theo
                next_wp = wps[self._wp_idx + 1]
                dx = next_wp[0] - wp_target[0]
                dy = next_wp[1] - wp_target[1]
                desired_yaw = math.atan2(dy, dx)
                yaw_err = angle_diff(desired_yaw, yaw)

                if abs(yaw_err) > math.radians(15.0):
                    # Dừng, chuyển sang chế độ xoay
                    self._wp_idx += 1
                    self._seg_idx = self._wp_idx - 1
                    self._turning = True
                    self._target_yaw = desired_yaw
                    self.status = f"CORNER→{math.degrees(desired_yaw):.0f}°"
                    if self.robot_reader:
                        self.robot_reader.send_velocity(0.0, 0.0)
                    time.sleep(0.08)
                    continue
                else:
                    # Góc nhỏ, cứ đi tiếp
                    self._wp_idx += 1
                    self._seg_idx = max(0, self._wp_idx - 1)

            # ── D. ĐẾN ĐÍCH CUỐI CÙNG CHÍNH XÁC (Dừng tại 150mm) ────
            if self._wp_idx == n_wps - 1:
                # Khi chạm đích: Dừng xe an toàn, duy trì định vị CNN-EKF liên tục, KHÔNG ngắt kết nối!
                pt_prev = wps[self._wp_idx - 1]
                pt_end = wps[self._wp_idx]
                seg_vec = pt_end - pt_prev
                seg_len = float(np.linalg.norm(seg_vec))
                passed_line = False
                if seg_len > 1e-3:
                    u_seg = seg_vec / seg_len
                    if float(np.dot(pos - pt_prev, u_seg)) >= seg_len and dist_to_wp < 250.0:
                        passed_line = True

                if dist_to_wp < 150.0 or passed_line:
                    if not self.reached_goal:
                        self.reached_goal = True
                        print("\n✅ AutoPilot: ĐÃ ĐẾN ĐÍCH — XE DỪNG LẠI, DUY TRÌ ĐỊNH VỊ REALTIME...")
                    self.status = "GOAL - IDLE"
                    if self.robot_reader:
                        self.robot_reader.send_stop()
                    time.sleep(0.04)
                    continue

            # ── SO SÁNH GÓC HIỆN TẠI (THEO IMU) VỚI VECTOR ĐÍCH ĐẾN ──────
            # Tính vector từ vị trí xe pos tới điểm đích wp_target
            vec_to_target = wp_target - pos
            dist_to_target = float(np.linalg.norm(vec_to_target))

            if self._initial_heading_calib and yaw is not None and dist_to_target > 150.0:
                angle_target = math.atan2(vec_to_target[1], vec_to_target[0])
                diff_yaw_target = abs(angle_diff(angle_target, yaw))

                if diff_yaw_target > math.radians(45.0):
                    # DỪNG XE NGAY LẬP TỨC
                    if self.robot_reader:
                        self.robot_reader.send_stop()

                    # Quay về góc của vector hướng tới điểm đích
                    self._recovery_mode = True
                    self._recovery_target_yaw = angle_target
                    self._turn_sign = None
                    self.status = f"NGƯỢC HƯỚNG {math.degrees(diff_yaw_target):.0f}° → DỪNG XE QUAY VỀ ĐÍCH"
                    print(f"\n⚠️ PHÁT HIỆN XE NGƯỢC HƯỚNG (Lệch {math.degrees(diff_yaw_target):.1f}° so với đích) → DỪNG VÀ XOAY NGAY...")
                    time.sleep(0.08)
                    continue

            # ── B2. KIỂM TRA VẬT CẢN & NÉ TRÁNH AN TOÀN (315G2) ──
            # Áp dụng ngay cả khi chưa calib xong hoặc đang chạy
            if self.obs_mgr:
                is_crit, min_obs_dist, cl_ob = self.obs_mgr.check_collision(pos[0], pos[1])
                if is_crit:
                    ob_name = cl_ob.get("name", "Vật cản") if cl_ob else "Vật cản"
                    self.status = f"🛑 NGUY HIỂM: GẦN {ob_name} ({min_obs_dist:.0f}mm < {self.safety_dist_mm:.0f}mm) - DỪNG XE"
                    print(f"\n🛑 [VẬT CẢN]: Xe cách {ob_name} chỉ {min_obs_dist:.1f} mm (< {self.safety_dist_mm:.0f} mm)! Kích hoạt phanh dừng khẩn cấp.")
                    if self.robot_reader:
                        self.robot_reader.send_stop()
                    time.sleep(0.08)
                    continue

            # ── E. Pure Pursuit bình thường kết hợp APF né chướng ngại vật ──
            lp, new_seg = find_lookahead(pos, wps, self._seg_idx, self.L_fw,
                                         wp_idx=self._wp_idx)
            self._seg_idx = new_seg

            # Nếu trong vùng ảnh hưởng gần vật cản: cộng lực đẩy APF dịch chuyển mạnh lookahead point ra ngoài
            if self.obs_mgr:
                fx, fy, cur_d = self.obs_mgr.compute_repulsive_force(pos[0], pos[1])
                if abs(fx) > 1e-3 or abs(fy) > 1e-3:
                    push_scale = min(300.0, max(0.0, self.obs_mgr.influence_dist - cur_d) * 1.5)
                    norm_f = math.hypot(fx, fy)
                    if norm_f > 1e-6:
                        lp = lp + np.array([fx / norm_f * push_scale, fy / norm_f * push_scale])

            dx = lp[0] - pos[0]
            dy = lp[1] - pos[1]
            target_angle = math.atan2(dy, dx)

            # Nếu chưa có yaw (đang thu thập 10 mẫu UWB đầu tiên):
            # Cho xe nhích thẳng với tốc độ hợp lý (0.22 m/s hoặc 60% tốc độ cài đặt) để nhanh chóng gom đủ 10 mẫu
            if yaw is None:
                self.status = f"INIT STEP (THU 10 MẪU UWB: {len(self._init_samples)}/10)"
                init_v = max(0.20, min(self.speed * 0.65, 0.28))
                if self.robot_reader:
                    self.robot_reader.send_velocity(init_v, 0.0)
                continue

            alpha = angle_diff(target_angle, yaw)

            # FIX1: DEAD-BAND — góc lệch nhỏ thì đi thẳng, không lắc sóng sin.
            # Chỉ bẻ lái khi |alpha| vượt ngưỡng alpha_db (mặc định 5°).
            L_fw_m = self.L_fw / 1000.0
            v_cmd = self.speed

            # Khi cách đích cuối < 500mm: Tự động hãm tốc độ từ từ (giảm xuống 0.15 m/s)
            # để xe tiến vào đích cực kỳ êm ái và chính xác, không bị quán tính trôi lố
            if self._wp_idx == n_wps - 1 and dist_to_wp < 500.0:
                slow_ratio = max(0.0, dist_to_wp / 500.0)
                v_cmd = 0.15 + (self.speed - 0.15) * slow_ratio
            if abs(alpha) < self.alpha_db:
                # Trong dead-band: đi thẳng hoàn toàn
                w_cmd = 0.0
            else:
                # Ngoài dead-band: Pure Pursuit chuẩn
                # omega = 2*v*sin(alpha) / L_fw
                w_cmd = 2.0 * v_cmd * math.sin(alpha) / L_fw_m
                w_cmd = float(np.clip(w_cmd, -self.max_angular, self.max_angular))

            # Giảm tốc khi quẹo gấp (> 20° mới giảm, nhờ dead-band đã lọc góc nhỏ)
            if abs(alpha) > math.radians(35.0):
                v_cmd *= 0.55
            elif abs(alpha) > math.radians(20.0):
                v_cmd *= 0.75

            self.status = f"DRIVE α={math.degrees(alpha):+.1f}° d={dist_to_wp/10:.0f}cm"
            if self.robot_reader:
                self.robot_reader.send_velocity(v_cmd, w_cmd)

        # Dừng an toàn khi thoát
        if self.robot_reader:
            try:
                self.robot_reader.send_stop()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════
# 4. Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Lái xe tự động theo quỹ đạo CNN-EKF UWB (Pure Pursuit)."
    )
    parser.add_argument("--traj", type=str, default="realtime",
                        help="Tên quỹ đạo trong setup.txt (mặc định: realtime)")
    parser.add_argument("--waypoints", type=str, default=None,
                        help="Tọa độ waypoints tự chọn (ví dụ: '1000,1000; 3000,1000; 3000,3000')")
    parser.add_argument("--ui-telemetry-host", type=str, default="100.68.95.86",
                        help="IP của PC để gửi telemetry UDP (mặc định: 100.68.95.86)")
    parser.add_argument("--ui-telemetry-port", type=int, default=9876,
                        help="Port UDP trên PC nhận telemetry (mặc định: 9876)")
    parser.add_argument("--initial-yaw", type=float, default=None,
                        help="Góc heading ban đầu lưu từ lần chạy trước (độ)")
    parser.add_argument("--setup", type=str, default="setup.txt")
    parser.add_argument("--model", type=str, default="fgo_ekf_weights_numpy.npz")
    parser.add_argument("--cir-port", type=str, default=None)
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD)
    parser.add_argument("--robot-port", type=str, default=None)
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD)
    parser.add_argument("--no-robot", action="store_true",
                        help="Chạy debug không cần xe (chỉ định vị, không gửi lệnh)")
    parser.add_argument("--sim", type=str, default=None,
                        help="File CSV replay giả lập")
    parser.add_argument("--sim-fps", type=float, default=20.0)
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED,
                        help=f"Tốc độ tiến (m/s, mặc định {DEFAULT_TELEOP_SPEED} — giống teleop)")
    parser.add_argument("--lookahead", type=float, default=500.0,
                        help="Look-ahead Pure Pursuit (mm, mặc định 500; tăng nếu xe lắc sóng sin)")
    parser.add_argument("--turn-speed", type=float, default=DEFAULT_TELEOP_TURN,
                        help=f"Tốc độ xoay tại chỗ (rad/s, mặc định {DEFAULT_TELEOP_TURN})")
    parser.add_argument("--corner-radius", type=float, default=250.0,
                        help="Khoảng cách bắt đầu xoay ở waypoint góc (mm, mặc định 250)")
    parser.add_argument("--safety-dist", type=float, default=50.0,
                        help="Khoảng cách an toàn tối thiểu tới vật cản 315G2 (mm, mặc định 50mm = 5cm)")
    parser.add_argument("--goal-radius", type=float, default=180.0,
                        help="Khoảng cách đến đích để dừng (mm, mặc định 180)")
    parser.add_argument("--turn-tol", type=float, default=6.0,
                        help="Dung sai góc xoay tại chỗ (độ, mặc định 6)")
    parser.add_argument("--alpha-db", type=float, default=5.0,
                        help="Dead-band góc lái Pure Pursuit (độ, mặc định 5; tăng nếu còn lắc)")
    parser.add_argument("--loop", action="store_true",
                        help="Lặp lại quỹ đạo liên tục (không dừng ở đích cuối)")
    parser.add_argument("--height", "-H", type=float, default=1200.0,
                        help="Độ cao anchor (mm, mặc định 1200)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Tên file CSV lưu kết quả (mặc định: auto)")
    parser.add_argument("--no-classify", action="store_true")
    args = parser.parse_args()

    # ── Tên file CSV output ─────────────────────────────────────────────
    if args.output:
        out_filename = args.output
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_filename = f"autopilot_cnnekf_{args.traj}_{ts}.csv"

    print("=" * 72)
    print("   🤖 AUTOPILOT CNN-EKF — PURE PURSUIT TRAJECTORY FOLLOWING")
    print("=" * 72)

    # ── Load anchor + quỹ đạo ──────────────────────────────────────────
    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(anchors.keys())
    trajs = parse_setup_trajs(resolve_file(args.setup))

    if args.waypoints:
        parsed_pts = []
        for m in re.findall(r"(-?[\d.]+)\s*,\s*(-?[\d.]+)", args.waypoints):
            parsed_pts.append([float(m[0]), float(m[1])])
        if len(parsed_pts) < 2:
            print("❌ Cần ít nhất 2 waypoints!")
            sys.exit(1)
        waypoints = np.array(parsed_pts, dtype=np.float64)
        args.traj = "custom"
        print(f"[*] Dùng waypoints tùy chỉnh ({len(waypoints)} điểm)")
    elif args.traj not in trajs:
        print(f"❌ Không tìm thấy quỹ đạo '{args.traj}' trong setup.txt")
        print(f"   Các quỹ đạo có sẵn: {list(trajs.keys())}")
        sys.exit(1)
    else:
        waypoints = trajs[args.traj]
    print(f"[*] Quỹ đạo: {args.traj} — {len(waypoints)} waypoints")
    for i, wp in enumerate(waypoints):
        print(f"    WP{i}: ({wp[0]/1000:.3f} m, {wp[1]/1000:.3f} m)")

    print("[*] Anchors:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    {aid}: ({p[0]/1000:.3f} m, {p[1]/1000:.3f} m)")

    # ── Load CNN model ──────────────────────────────────────────────────
    print("[*] Nạp mô hình Tiny 1D-CNN...")
    try:
        ai_engine = TinyCNNNumpyEngine(resolve_file(args.model))
        print(f"[+] Model sẵn sàng: {args.model}")
    except Exception as e:
        print(f"❌ Lỗi nạp model: {e}")
        sys.exit(1)

    # ── Khởi tạo serial threads ─────────────────────────────────────────
    stop_event = threading.Event()
    cir_queue: Queue = Queue()
    sim_reader = None
    robot_reader = None
    cir_reader = None

    if args.sim:
        print(f"[*] Chế độ GIẢ LẬP từ {args.sim}")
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
            print(f"❌ Không mở được cổng CIR {cir_port}: {cir_reader.last_error}")
            sys.exit(1)
        print(f"✅ UWB CIR: {cir_port} @ {args.cir_baud}")

        if not args.no_robot and robot_port:
            robot_reader = RobotReader(robot_port, args.robot_baud, stop_event)
            robot_reader.start()
            time.sleep(0.3)
            if robot_reader.connected:
                print(f"✅ Robot STM32: {robot_port} @ {args.robot_baud}")
            else:
                print(f"⚠️  Robot không phản hồi — chạy định vị only.")
                robot_reader = None

    # ── EKF Tracker ────────────────────────────────────────────────────
    tracker = RealtimeCNNEKFTracker(
        anchors, anchor_height=args.height,
        use_classification=not args.no_classify
    )

    # ── Warmup: Thu đủ 4 anchor để khóa vị trí ban đầu ────────────────
    print("⏳ Warmup — thu tín hiệu 4 anchor để khóa vị trí xuất phát...")
    warmup_ranges, warmup_biases, warmup_plos = {}, {}, {}
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline and not stop_event.is_set():
        try:
            recv_time, raw_line = cir_queue.get(timeout=0.1)
        except Empty:
            continue
        clean = raw_line.rstrip("|").strip()
        parts = [p.strip() for p in clean.split(",") if p.strip()]
        if len(parts) < N_META_FIELDS:
            continue
        aid = parts[0].strip().lower()
        if aid not in anchors:
            continue
        try:
            rng_raw = float(parts[1])
            fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
            std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
            cir_vals = [float(int(x.rstrip("|").strip(), 16))
                        for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]]
            if len(cir_vals) < N_CIR:
                continue
            feat = np.array(cir_vals[:N_CIR] + [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw],
                            dtype=np.float32)
            bias_hat, probs = ai_engine.predict(feat)
            if not np.isfinite(bias_hat): bias_hat = 0.0
            bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))
            p_los = float(probs[0]) if probs is not None else \
                float(np.clip(1.0 / (1.0 + np.exp(np.clip((bias_hat - 200.0) / 75.0, -15, 15))), 0.05, 0.95))
            warmup_ranges[aid] = rng_raw
            warmup_biases[aid] = bias_hat
            warmup_plos[aid] = p_los
        except Exception:
            continue
        if len(warmup_ranges) >= len(anchor_keys):
            break

    res_cycle = tracker.process_cycle(
        cycle_t=time.time(), v=0.0, deg=0.0,
        cycle_ranges_3d=warmup_ranges,
        cycle_biases=warmup_biases,
        cycle_plos=warmup_plos,
    )
    cur_pos = res_cycle[0]
    cur_lse = res_cycle[1]
    cur_Q_k = res_cycle[3] if len(res_cycle) > 3 else None
    cur_R_adaptive = res_cycle[4] if len(res_cycle) > 4 else {}

    # ── Kế thừa góc Heading từ lần chạy trước ──
    yaw_cache_file = Path("/tmp/uwb_last_yaw.txt")
    if robot_reader:
        current_raw = robot_reader.get_raw_deg()
        if args.initial_yaw is not None:
            # Khôi phục yaw_zero sao cho (current_raw - yaw_zero) = initial_yaw
            if current_raw is not None:
                calib_zero = float(current_raw) - float(args.initial_yaw)
                robot_reader.reset_yaw_zero(calib_zero)
                print(f"🧭 Kế thừa góc Heading từ lần chạy trước: {args.initial_yaw:.1f}°")
        elif yaw_cache_file.exists():
            try:
                saved_yaw = float(yaw_cache_file.read_text().strip())
                if current_raw is not None:
                    calib_zero = float(current_raw) - saved_yaw
                    robot_reader.reset_yaw_zero(calib_zero)
                    print(f"🧭 Tự động nạp góc Heading đã lưu trên Pi: {saved_yaw:.1f}°")
            except Exception:
                pass
        else:
            # KHÔNG reset yaw về 0 một cách mù quáng! Giữ nguyên góc la bàn/raw của robot
            print(f"🧭 Giữ góc Heading đo thực tế từ Robot: {current_raw}°")
    print(f"🎯 Vị trí xuất phát: X={cur_pos[0]:.0f} mm, Y={cur_pos[1]:.0f} mm")

    # ── Khởi tạo AutoPilot ─────────────────────────────────────────────
    autopilot = AutoPilot(
        robot_reader=robot_reader,
        waypoints=waypoints,
        stop_event=stop_event,
        speed=args.speed,
        lookahead_mm=args.lookahead,
        turn_speed=args.turn_speed,
        goal_radius_mm=args.goal_radius,
        corner_radius_mm=args.corner_radius,
        turn_tol_deg=args.turn_tol,
        alpha_deadband_deg=args.alpha_db,
        loop=args.loop,
        safety_dist_mm=args.safety_dist,
    )
    if args.waypoints:
        # Nếu người dùng tự click chọn lộ trình tùy chỉnh từ vị trí xe:
        # Tự động chèn vị trí thực tế hiện tại của xe làm WP0 (Start) nếu điểm đầu tiên cách xa xe > 200mm
        parsed_wps = list(waypoints)
        dist_to_first = float(np.linalg.norm(cur_pos - parsed_wps[0]))
        if dist_to_first > 200.0:
            print(f"📍 Tự động chèn vị trí xe hiện tại ({cur_pos[0]:.0f}, {cur_pos[1]:.0f}) làm điểm xuất phát WP0 (cách WP đầu {dist_to_first:.0f}mm)")
            parsed_wps.insert(0, cur_pos.copy())
            waypoints = np.array(parsed_wps, dtype=np.float64)
            autopilot.waypoints = waypoints

    # Khởi tạo AutoPilot ban đầu: yaw = None (chưa có yaw vì xe đang đứng yên)
    autopilot.set_state(cur_pos, yaw_deg=None)

    print("-" * 72)
    print(f"▶️  BẮT ĐẦU AUTOPILOT: {args.traj.upper()}")
    print(f"   Speed={args.speed} m/s | Lookahead={args.lookahead:.0f} mm "
          f"| CornerR={args.corner_radius:.0f} mm | Loop={'ON' if args.loop else 'OFF'}")
    print("   Nhấn Ctrl+C để dừng khẩn cấp.")
    print("-" * 72)

    # ── Mở CSV ────────────────────────────────────────────────────────
    try:
        log_file = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        header = [
            "timestamp", "elapsed_sec",
            "X_CNNEKF_mm", "Y_CNNEKF_mm", "X_CNNEKF_m", "Y_CNNEKF_m",
            "X_LSE_mm", "Y_LSE_mm",
            "robot_v", "robot_deg",
            "nav_status", "wp_idx", "dist_to_wp_mm",
            "cmd_v", "cmd_w",
            "anchor_id", "range_raw_3d", "range_proj_2d",
            "bias_hat", "range_corr_2d", "p_los", "class_pred",
            "phy_pwr", "phy_fp1", "phy_fp2", "phy_fp3",
            "phy_std_n", "phy_max_n", "phy_fp_idx",
            "R_adaptive", "Q_adaptive_xx", "Q_adaptive_yy",
        ] + [f"cir_{i}" for i in range(N_CIR)]
        csv_writer.writerow(header)
        log_file.flush()
        print(f"📁 CSV: {Path(out_filename).resolve()}")
    except Exception as e:
        print(f"❌ Không tạo được file CSV: {e}")
        sys.exit(1)

    autopilot.start()

    # ── Vòng lặp định vị chính (giống realtime_cnnekf.py) ─────────────
    total_records = 0
    cycle_count = 0
    start_time = time.time()
    last_print = start_time

    curr_cycle_ranges: dict = {}
    curr_cycle_biases: dict = {}
    curr_cycle_plos:   dict = {}
    anchors_in_cycle:  set  = set()
    curr_phy = (0.0,) * 7

    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Robot báo hoàn thành lộ trình ($DONE)")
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
                rng_raw  = float(parts[1])
                if not (100.0 <= rng_raw <= 30000.0):
                    continue
                fp_idx   = float(parts[2])
                fp1, fp2, fp3 = float(parts[3]), float(parts[4]), float(parts[5])
                std_n, pwr, max_n = float(parts[6]), float(parts[7]), float(parts[8])
                curr_phy = (pwr, fp1, fp2, fp3, std_n, max_n, fp_idx)

                cir_vals = []
                is_valid = True
                for x in parts[N_META_FIELDS:N_META_FIELDS + N_CIR]:
                    hx = x.rstrip("|").strip()
                    if len(hx) > 4:
                        is_valid = False; break
                    try:
                        v = int(hx, 16)
                        if not (0 <= v <= 65535):
                            is_valid = False; break
                        cir_vals.append(float(v))
                    except ValueError:
                        is_valid = False; break
                if not is_valid or len(cir_vals) != N_CIR:
                    continue
            except (ValueError, TypeError):
                continue

            # Odometry
            cur_v, cur_deg = 0.0, 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            # CNN inference
            phy_vec = [pwr, fp1, fp2, fp3, std_n, max_n, rng_raw]
            feat_57d = np.array(cir_vals[:N_CIR] + phy_vec, dtype=np.float32)
            bias_hat, probs = ai_engine.predict(feat_57d)
            if not np.isfinite(bias_hat): bias_hat = 0.0
            bias_hat = float(np.clip(bias_hat, -500.0, 2500.0))

            if probs is not None:
                cls_idx   = int(np.argmax(probs))
                p_los     = float(probs[0])
                state_str = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"Class_{cls_idx}"
            else:
                z_bias    = float(np.clip((bias_hat - 200.0) / 75.0, -15.0, 15.0))
                p_los     = float(np.clip(1.0 / (1.0 + np.exp(z_bias)), 0.05, 0.95))
                state_str = "LOS" if p_los >= 0.70 else ("NLOS (Board)" if p_los >= 0.35 else "NLOS (Table)")

            r2d        = tracker.project_3d_to_2d(rng_raw)
            rng_corr_2d = max(10.0, r2d - bias_hat)

            curr_cycle_ranges[aid] = rng_raw
            curr_cycle_biases[aid] = bias_hat
            curr_cycle_plos[aid]   = p_los
            anchors_in_cycle.add(aid)

            if len(anchors_in_cycle) >= len(anchors):
                res_cycle = tracker.process_cycle(
                    cycle_t=recv_time,
                    v=cur_v, deg=cur_deg,
                    cycle_ranges_3d=curr_cycle_ranges,
                    cycle_biases=curr_cycle_biases,
                    cycle_plos=curr_cycle_plos,
                )
                cur_pos = res_cycle[0]
                cur_lse = res_cycle[1]
                cur_Q_k = res_cycle[3] if len(res_cycle) > 3 else None
                cur_R_adaptive = res_cycle[4] if len(res_cycle) > 4 else {}
                anchors_in_cycle.clear()

                # ── Cập nhật AutoPilot với vị trí + yaw mới nhất ──
                autopilot.set_state(cur_pos, cur_deg)

            elif cur_pos is None:
                cur_pos = tracker.state.copy()

            # ── Thông tin nav để ghi CSV ───────────────────────────
            nav_status = autopilot.status
            wp_idx     = autopilot._wp_idx
            wp_target  = waypoints[min(wp_idx, len(waypoints) - 1)]
            dist_to_wp = float(np.linalg.norm(cur_pos - wp_target))

            # Lệnh vận tốc hiện tại (đọc lại từ robot_reader nếu có)
            # (AutoPilot gửi trực tiếp — ở đây chỉ log xấp xỉ từ cur_v)
            # Để log chính xác cmd_v/cmd_w ta lấy từ AutoPilot
            # (thêm getter nhỏ vào autopilot)
            cmd_v_log = cur_v
            cmd_w_log = 0.0  # STM32 phản hồi v thực qua $IMU; w không phản hồi

            total_records += 1
            now = time.time()
            elapsed = round(now - start_time, 4)

            lse_x = cur_lse[0] if cur_lse is not None else cur_pos[0]
            lse_y = cur_lse[1] if cur_lse is not None else cur_pos[1]

            r_adap = cur_R_adaptive.get(aid, float("nan")) if cur_R_adaptive else float("nan")
            if cur_Q_k is not None:
                q_xx, q_yy = float(cur_Q_k[0, 0]), float(cur_Q_k[1, 1])
            else:
                q_xx = q_yy = float("nan")

            phy_pwr, phy_fp1, phy_fp2, phy_fp3, phy_std_n, phy_max_n, phy_fp_idx = curr_phy

            row = [
                f"{recv_time:.4f}", f"{elapsed:.4f}",
                f"{cur_pos[0]:.2f}", f"{cur_pos[1]:.2f}",
                f"{cur_pos[0]/1000:.4f}", f"{cur_pos[1]/1000:.4f}",
                f"{lse_x:.2f}", f"{lse_y:.2f}",
                f"{cur_v:.2f}", f"{cur_deg:.2f}",
                nav_status, wp_idx, f"{dist_to_wp:.1f}",
                f"{cmd_v_log:.3f}", f"{cmd_w_log:.3f}",
                aid, f"{rng_raw:.1f}", f"{r2d:.1f}",
                f"{bias_hat:.2f}", f"{rng_corr_2d:.1f}",
                f"{p_los:.3f}", state_str,
                f"{phy_pwr:.4f}", f"{phy_fp1:.4f}", f"{phy_fp2:.4f}", f"{phy_fp3:.4f}",
                f"{phy_std_n:.4f}", f"{phy_max_n:.4f}", f"{phy_fp_idx:.1f}",
                f"{r_adap:.4f}" if np.isfinite(r_adap) else "",
                f"{q_xx:.4f}" if np.isfinite(q_xx) else "",
                f"{q_yy:.4f}" if np.isfinite(q_yy) else "",
            ] + [int(round(c)) for c in cir_vals[:N_CIR]]
            csv_writer.writerow(row)

            if total_records % 10 == 0:
                log_file.flush()

            if now - last_print >= 0.1:
                last_print = now
                cycle_count += 1
                fps = total_records / max(1e-3, now - start_time)
                if args.ui_telemetry_host:
                    try:
                        import json, socket
                        if not hasattr(main, "_telem_sock"):
                            main._telem_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        # Gửi kèm góc yaw đo từ IMU/robot (cur_deg) để UI hiển thị chuẩn xác
                        telem_yaw = float(cur_deg) if cur_deg is not None else None
                        telem_data = {
                            "t": now, "x": float(cur_pos[0]), "y": float(cur_pos[1]),
                            "v": float(cur_v), "yaw": telem_yaw,
                            "wp_idx": int(wp_idx), "nav_status": str(nav_status),
                            "dist_to_wp": float(dist_to_wp)
                        }
                        main._telem_sock.sendto(json.dumps(telem_data).encode("utf-8"),
                                                (args.ui_telemetry_host, args.ui_telemetry_port))
                    except Exception:
                        pass
                print(
                    f"\r[CNN-EKF #{cycle_count:<4} {fps:4.1f}Hz] "
                    f"X:{cur_pos[0]/1000:5.2f}m Y:{cur_pos[1]/1000:5.2f}m | "
                    f"WP{wp_idx}/{len(waypoints)-1} d={dist_to_wp/10:.0f}cm | "
                    f"[{nav_status[:18]:<18}] | "
                    f"V:{cur_v:4.2f} Yaw:{cur_deg:+6.1f}°",
                    end="", flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⚠️  Ctrl+C — dừng khẩn cấp...")
    except Exception as e:
        print(f"\n\n❌ Lỗi: {e}", file=sys.stderr)
        import traceback; traceback.print_exc()
    finally:
        stop_event.set()
        autopilot.stop()
        if robot_reader:
            try: robot_reader.send_stop(); robot_reader.join(timeout=0.5)
            except Exception: pass
        if cir_reader:
            try: cir_reader.join(timeout=0.5)
            except Exception: pass
        if sim_reader:
            try: sim_reader.join(timeout=0.5)
            except Exception: pass
        if log_file:
            log_file.flush(); log_file.close()

        dur = time.time() - start_time
        try:
            if robot_reader:
                _, final_deg, _ = robot_reader.get_latest()
                Path("/tmp/uwb_last_yaw.txt").write_text(f"{final_deg:.2f}")
                print(f"💾 Đã lưu góc Heading cuối cùng: {final_deg:.1f}° vào /tmp/uwb_last_yaw.txt")
        except Exception:
            pass
        print("=" * 72)
        print("   🎉 AUTOPILOT KẾT THÚC")
        print("=" * 72)
        print(f"• CSV          : {Path(out_filename).resolve()}")
        print(f"• Tổng mẫu     : {total_records}")
        print(f"• Thời gian    : {dur:.1f}s ({total_records/max(0.1,dur):.1f} Hz)")
        if cur_pos is not None:
            print(f"• Vị trí cuối  : X={cur_pos[0]:.0f} mm, Y={cur_pos[1]:.0f} mm")
        print(f"• Trạng thái   : {autopilot.status}")
        print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
