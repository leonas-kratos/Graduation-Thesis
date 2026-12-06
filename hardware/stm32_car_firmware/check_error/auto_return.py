#!/usr/bin/env python3
"""
Tự động quay về vị trí cũ và hướng ban đầu theo đúng lộ trình đã lái,
tích hợp cảm biến LiDAR để phát hiện và tự động né vật cản (Auto-Return with LiDAR Obstacle Avoidance).
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
import tty

FIRMWARE_DIR = Path(__file__).resolve().parent.parent / "Xe" / "micro_ros_firmware"
sys.path.insert(0, str(FIRMWARE_DIR))

try:
    import serial
except ImportError:
    print("❌ Lỗi: Cần thư viện pyserial. Chạy: python3 -m pip install pyserial", file=sys.stderr)
    sys.exit(1)

from lidar_core import PathEstimator, ScanAssembler
from lidar_scan_match import ScanMatcher
from lidar_viewer import filter_scan_points
from serial_keyboard import (
    SerialVehicle,
    connect_vehicle,
    telemetry_event,
    format_battery_log,
    WHEEL_BASE,
    MIN_TURN_RATE,
    DEFAULT_DRIVE_SPEED,
    NAMES,
)
import terminal_ros


class RosPathEstimator(PathEstimator):
    """Forward every pose update, including the return loops, to ROS."""
    def __init__(self, event_sink):
        super().__init__()
        self.event_sink = event_sink

    def update(self, event):
        self.event_sink(event)
        return super().update(event)


class RosLidarReader:
    """Nhận dữ liệu quét LiDAR và tọa độ SLAM map_pose phát trực tiếp từ container ROS 2."""
    def __init__(self, port=18766):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(('127.0.0.1', port))
        except BaseException:
            self.sock.close()
            raise
        self.sock.setblocking(False)
        self.latest_scan = []
        self.latest_slam_pose = None
        self.latest_mapping_status = None
        self.last_scan_time = 0.0
        self.last_pose_time = 0.0

    def _poll(self):
        for _ in range(100):
            try:
                payload, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            try:
                data = json.loads(payload)
                now = time.monotonic()
                if isinstance(data, dict):
                    # Gói tin mới chứa cả pose SLAM và scan
                    if 'pose' in data and data['pose'] is not None:
                        p = data['pose']
                        if all(k in p and isinstance(p[k], (int, float)) and math.isfinite(p[k]) for k in ('x', 'y', 'yaw')):
                            self.latest_slam_pose = (float(p['x']), float(p['y']), float(p['yaw']))
                            self.latest_mapping_status = data.get('mapping_status')
                            self.last_pose_time = now
                    if 'scan' in data and isinstance(data['scan'], list):
                        self.latest_scan = data['scan']
                        self.last_scan_time = now
                elif isinstance(data, list):
                    # Khả năng tương thích ngược nếu chỉ gửi danh sách điểm quét
                    self.latest_scan = data
                    self.last_scan_time = now
            except (ValueError, TypeError, UnicodeDecodeError):
                continue

    def get_scan(self):
        self._poll()
        return self.latest_scan[:] if time.monotonic() - self.last_scan_time < 1.0 else []

    def get_slam_pose(self):
        self._poll()
        if self.latest_slam_pose and time.monotonic() - self.last_pose_time < 1.0:
            return self.latest_slam_pose, self.latest_mapping_status
        return None, None

    def stop(self):
        self.sock.close()


class RosSession:
    """Start the same mapping node and discovery server as make terminal."""
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.started = False

    def start(self, lidar_port):
        name = terminal_ros.CONTAINER_NAME
        existing = subprocess.check_output(
            ['docker', 'ps', '-a', '--filter', f'name=^/{name}$', '--format', '{{.Names}}'],
            text=True).strip()
        if existing:
            raise RuntimeError('Hãy thoát make terminal trước khi chạy auto return (container agv_ros_lidar đang tồn tại).')
        script = '''
source /opt/ros/humble/setup.bash
fastdds discovery -i 0 -l 0.0.0.0 -p 11811 &
SERVER_PID=$!
sleep 1
export ROS_DISCOVERY_SERVER=127.0.0.1:11811
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 /opt/agv/lidar_ros_node.py &
NODE_PID=$!
trap 'kill -TERM $NODE_PID $SERVER_PID' SIGINT SIGTERM
wait $NODE_PID
'''
        subprocess.run([
            'docker', 'run', '-d', '--name', name, '--net=host', '--privileged',
            '-v', '/dev:/dev', '-v', f'{terminal_ros.ROOT}:/opt/agv:ro',
            '-e', f'AGV_LIDAR_PORT={lidar_port}', '-e', 'AGV_READY_FILE=/tmp/agv-ready',
            'agv-rviz:humble', 'bash', '-c', script], check=True, stdout=subprocess.DEVNULL)
        self.started = True
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            ready = subprocess.run(['docker', 'exec', name, 'test', '-f', '/tmp/agv-ready'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if ready.returncode == 0:
                print(f'📡 RViz2: ROS_DISCOVERY_SERVER={terminal_ros.TAILSCALE_IP}:11811 | /scan /map /tf /path')
                return
            time.sleep(0.2)
        raise RuntimeError('ROS node chưa sẵn sàng sau 15 giây; kiểm tra Docker image agv-rviz:humble và LiDAR.')

    def feed(self, event):
        self.sock.sendto(json.dumps(event).encode('utf-8'), ('127.0.0.1', 18765))

    def close(self):
        if self.started:
            subprocess.run(['docker', 'stop', '-t', '1', terminal_ros.CONTAINER_NAME],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(['docker', 'rm', '-f', terminal_ros.CONTAINER_NAME],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.sock.close()


def find_lidar_port(override=None):
    if override:
        return os.path.realpath(override)
    candidates = sorted(glob.glob("/dev/serial/by-id/*CP2102*"))
    if candidates:
        return os.path.realpath(candidates[0])
    for port in ("/dev/ttyUSB1", "/dev/ttyUSB2", "/dev/ttyUSB0"):
        if os.path.exists(port):
            return port
    return None


class LidarReader:
    """Đọc dữ liệu LiDAR liên tục trong luồng nền để phát hiện vật cản 360°."""
    def __init__(self, port):
        self.port = port
        self.assembler = ScanAssembler()
        self.latest_scan = []
        self.lock = threading.Lock()
        self.running = True
        self.connected = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="lidar-thread")
        self.thread.start()

    def _run(self):
        try:
            ser = serial.Serial(self.port, 115200, timeout=0.1)
            self.connected = True
            while self.running:
                data = ser.read(1024)
                if not data:
                    continue
                now = time.monotonic()
                scan = self.assembler.feed(data, timestamp=now)
                if scan:
                    filtered = filter_scan_points(scan)
                    with self.lock:
                        self.latest_scan = filtered
        except Exception:
            self.connected = False
        finally:
            try:
                ser.close()
            except Exception:
                pass

    def get_scan(self):
        with self.lock:
            return self.latest_scan[:]

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)


class ObstacleDetector:
    """Phân tích các chùm tia LiDAR để phát hiện khoảng cách vật cản và hướng né."""
    def __init__(self, car_half_width=0.18, critical_dist=0.28, caution_dist=0.48):
        self.half_width = car_half_width
        self.critical_dist = critical_dist
        self.caution_dist = caution_dist
        self.last_turn_dir = 0.0
        self.last_turn_time = 0.0

    def analyze(self, scan):
        now = time.monotonic()
        if not scan:
            return {
                "has_obstacle": False,
                "is_critical": False,
                "in_corridor": False,
                "min_front_dist": 99.0,
                "left_clearance": 2.0,
                "right_clearance": 2.0,
                "suggested_turn": 0.0,
                "centering_angular": 0.0,
            }

        front_dists = []
        critical_count = 0
        left_dists = []
        right_dists = []

        for angle_deg, dist in scan:
            if dist < 0.06 or dist > 3.0:
                continue
            rad = math.radians(angle_deg)
            # Tọa độ xe: lx là khoảng cách phía trước (+ tiến, - lùi), ly là khoảng cách 2 bên (+ trái, - phải)
            lx = dist * math.cos(rad)
            ly = -dist * math.sin(rad)

            # Vùng hành lang trực diện phía trước xe (chỉ tính vật cản thực sự chặn đầu xe)
            if 0.06 <= lx <= self.caution_dist and abs(ly) <= self.half_width:
                front_dists.append(lx)
                if lx <= self.critical_dist:
                    critical_count += 1

            # Vùng thành ngõ/vật cản 2 bên (với ngõ ~60cm, khoảng cách ly tới mép tường khoảng 0.08m - 0.45m)
            if -0.15 <= lx <= 0.50:
                if 0.08 <= ly <= 0.55:
                    left_dists.append(ly)
                elif -0.55 <= ly <= -0.08:
                    right_dists.append(abs(ly))

        min_front = min(front_dists) if front_dists else 99.0
        left_clear = min(left_dists) if left_dists else 2.0
        right_clear = min(right_dists) if right_dists else 2.0

        is_critical = (critical_count >= 3) and (min_front <= self.critical_dist)
        has_caution = len(front_dists) >= 3 and (min_front <= self.caution_dist)

        # Phát hiện trạng thái đang đi trong ngõ hẹp (cả 2 bên đều có tường gần <= 0.50m)
        in_corridor = (left_clear <= 0.50) and (right_clear <= 0.50)

        # Căn giữa hành lang (Corridor Centering):
        # Khi ở trong ngõ ~60cm, xe ở giữa sẽ cách mỗi bên khoảng ~0.25 - 0.30m
        lateral_diff = left_clear - right_clear  # > 0: lệch phải (trái rộng hơn) -> bẻ nhẹ sang trái
        centering_angular = 0.0
        if in_corridor:
            # Điều khiển mềm dẻo đưa xe về chính giữa ngõ, không giật
            centering_angular = max(-0.25, min(0.25, 0.75 * lateral_diff))

        # Xác định hướng né vật cản phía trước với độ trễ (Hysteresis & Latching):
        # Tránh việc xe giật cục đổi hướng liên tục khi đi trong hẻm
        suggested_turn = self.last_turn_dir
        if has_caution or is_critical:
            # Chỉ đổi hướng khi một bên thực sự thoáng hơn rõ rệt (> 15cm) hoặc chưa có hướng trước
            if now - self.last_turn_time > 0.8 or self.last_turn_dir == 0.0:
                if left_clear > right_clear + 0.15:
                    suggested_turn = 1.0   # Bẻ sang Trái
                elif right_clear > left_clear + 0.15:
                    suggested_turn = -1.0  # Bẻ sang Phải
                else:
                    # Khoảng cách 2 bên tương đương: giữ hướng trước đó hoặc ưu tiên đi thẳng/né nhẹ
                    suggested_turn = self.last_turn_dir if self.last_turn_dir != 0.0 else 1.0
                self.last_turn_dir = suggested_turn
                self.last_turn_time = now
        else:
            if now - self.last_turn_time > 1.0:
                self.last_turn_dir = 0.0

        return {
            "has_obstacle": has_caution or is_critical,
            "is_critical": is_critical,
            "in_corridor": in_corridor,
            "min_front_dist": min_front,
            "left_clearance": left_clear,
            "right_clearance": right_clear,
            "suggested_turn": suggested_turn,
            "centering_angular": centering_angular,
        }


class AutoReturnKeyDecoder:
    def __init__(self):
        self.pending = b""

    def feed(self, data):
        self.pending += data
        commands = []
        while self.pending:
            if self.pending[0] == 27:
                if len(self.pending) < 2:
                    break
                if self.pending[1] in (ord("["), ord("O")):
                    if len(self.pending) < 3:
                        break
                    commands.append({65: 1, 66: 2, 68: 3, 67: 4}.get(self.pending[2], 0))
                    self.pending = self.pending[3:]
                    continue
                commands.append(0)
                self.pending = self.pending[1:]
                continue
            char = self.pending[0]
            self.pending = self.pending[1:]
            if char in (ord("\r"), ord("\n")):
                commands.append(100)  # Phím ENTER: Bắt đầu tự quay về
            elif char in (3, ord("q"), ord("Q")):
                commands.append(-1)   # Thoát
            elif char == 32:
                commands.append(0)    # Phím Space: Dừng
            else:
                commands.append(0)
        return commands


def send_velocity(vehicle, linear, angular):
    if not vehicle.validated:
        raise RuntimeError("Chưa nhận diện firmware xe")
    if time.monotonic() - vehicle.last_rx > 0.5:
        raise RuntimeError("Mất phản hồi của xe; dừng khẩn cấp")

    if abs(linear) < 0.005 and abs(angular) < 0.005:
        data = b"CMD,STOP\n"
    else:
        data = f"CMD,VEL,{linear:.3f},{angular:.3f}\n".encode("ascii")

    try:
        written = vehicle.link.write(data)
        if written != len(data):
            raise RuntimeError("Không gửi trọn lệnh tới xe")
    except serial.SerialTimeoutException as error:
        raise RuntimeError("UART ghi lệnh timeout") from error


def normalize_angle(angle_rad):
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def run_auto_return(vehicle, recorded_waypoints, path_estimator, lidar_reader=None, speed_limit=0.32):
    """
    Điều khiển xe tự động chạy ngược lại theo waypoints, liên tục quét LiDAR để né vật cản.
    """
    if not recorded_waypoints or len(recorded_waypoints) < 2:
        print("\n⚠️ Quãng đường đã đi quá ngắn, không cần quay về.")
        return

    # Lọc bớt các điểm quá dày để đường đi mượt mà
    smooth_path = [recorded_waypoints[-1]]
    for pt in reversed(recorded_waypoints[:-1]):
        last = smooth_path[-1]
        dist = math.hypot(pt[0] - last[0], pt[1] - last[1])
        if dist >= 0.12:
            smooth_path.append(pt)
    
    origin_pt = recorded_waypoints[0]
    if smooth_path[-1] != origin_pt:
        smooth_path.append(origin_pt)

    total_target_distance = 0.0
    for i in range(1, len(smooth_path)):
        total_target_distance += math.hypot(smooth_path[i][0] - smooth_path[i-1][0],
                                            smooth_path[i][1] - smooth_path[i-1][1])

    print("\n" + "=" * 70)
    print("      🚀 BẮT ĐẦU CHẾ ĐỘ XE TỰ ĐỘNG QUAY VỀ (TÍCH HỢP NÉ VẬT CẢN LIDAR)")
    print("=" * 70)
    print(f"• Số điểm mốc bám đường : {len(smooth_path)} waypoints")
    print(f"• Quãng đường cần quay về: {total_target_distance:.2f} m")
    print(f"• Điểm kết thúc ban đầu : X={origin_pt[0]:+.2f} m, Y={origin_pt[1]:+.2f} m, Yaw={math.degrees(origin_pt[2]):+.1f}°")
    print(f"• Tốc độ tối đa quay về : {speed_limit:.2f} m/s (Chạy nhanh & mượt)")
    print("🛡️  Cảm biến LiDAR đang giám sát 360°: Tự động phanh & né vật cản phía trước!")
    print("⚠️  NHẤN PHÍM SPACE BẤT CỨ LÚC NÀO ĐỂ DỪNG KHẨN CẤP!")
    print("=" * 70)

    # Khởi tạo detector: với ngõ rộng ~60cm, xe rộng ~24cm, mỗi bên chỉ còn ~18cm
    # Hành lang phía trước (half_width) chỉ nên là 0.12m để không bắt nhầm tường ngõ 2 bên thành vật cản trước mặt!
    detector = ObstacleDetector(car_half_width=0.12, critical_dist=0.22, caution_dist=0.38)
    target_idx = 1
    next_send = 0
    start_return_time = time.monotonic()
    last_print = 0
    avoidance_active = False

    def get_current_pose(now):
        # Ưu tiên lấy tọa độ chuẩn từ SLAM (Scan Matching ROS / RViz2)
        if lidar_reader and hasattr(lidar_reader, "get_slam_pose"):
            slam_pose, slam_status = lidar_reader.get_slam_pose()
            if slam_pose is not None:
                return {"x": slam_pose[0], "y": slam_pose[1], "yaw": slam_pose[2]}, "SLAM"
        # Dự phòng bằng Odometry bánh xe + IMU nếu chưa có SLAM
        return path_estimator.snapshot(now)["pose"], "ODOM"

    try:
        # === BƯỚC 0: DỪNG 1-2S ĐỂ ỔN ĐỊNH XE & THU THẬP DỮ LIỆU CẢM BIẾN BAN ĐẦU ===
        print("\n⏳ Đang dừng 1.5 giây để xe ổn định cảm biến và lấy thăng bằng...")
        send_velocity(vehicle, 0.0, 0.0)
        vehicle.stop_and_confirm(1.5)
        # Flush telemetry để cập nhật pose chính xác nhất
        settle_end = time.monotonic() + 0.5
        while time.monotonic() < settle_end:
            now = time.monotonic()
            state = vehicle.poll()
            if state and vehicle.measured:
                event = telemetry_event(state, vehicle.measured, now)
                path_estimator.update(event)
            time.sleep(0.02)

        # === BƯỚC 1: TỰ ĐỘNG XOAY ĐẦU 180 ĐỘ VỀ HƯỚNG ĐƯỜNG CŨ TRƯỚC KHI TIẾN ===
        # Khi lái tới đích xe đang quay đầu về phía trước, muốn quay về phải quay đầu ngược lại hướng điểm mốc cũ!
        init_pose, _ = get_current_pose(time.monotonic())
        first_target = smooth_path[1] if len(smooth_path) > 1 else origin_pt
        needed_heading = math.atan2(first_target[1] - init_pose["y"], first_target[0] - init_pose["x"])
        init_heading_err = normalize_angle(needed_heading - init_pose["yaw"])

        if abs(init_heading_err) > 0.40:
            print(f"🔄 Đang xoay đầu xe về hướng đường cũ ({math.degrees(init_heading_err):+.1f}°)...")
            turn_timeout = time.monotonic() + 6.0
            while time.monotonic() < turn_timeout:
                now = time.monotonic()
                r, _, _ = select.select([sys.stdin], [], [], 0.01)
                if r:
                    key_data = os.read(sys.stdin.fileno(), 1024)
                    if 32 in key_data or ord("q") in key_data or ord("Q") in key_data or 3 in key_data:
                        print("\n🛑 ĐÃ DỪNG KHẨN CẤP!")
                        send_velocity(vehicle, 0.0, 0.0)
                        return False

                state = vehicle.poll()
                if state and vehicle.measured:
                    event = telemetry_event(state, vehicle.measured, now)
                    path_estimator.update(event)

                c_pose, _ = get_current_pose(now)
                c_err = normalize_angle(needed_heading - c_pose["yaw"])
                if abs(c_err) <= 0.15:  # Lệch dưới ~8 độ là đủ để tiến bám đường
                    break

                t_dir = 1.0 if c_err > 0 else -1.0
                send_velocity(vehicle, 0.0, t_dir * MIN_TURN_RATE)
                time.sleep(0.04)

            send_velocity(vehicle, 0.0, 0.0)
            time.sleep(0.5)

        print("🚀 Bắt đầu di chuyển dọc theo quỹ đạo quay về (đồng bộ tọa độ SLAM RViz2)...")

        while target_idx < len(smooth_path):
            now = time.monotonic()
            
            # Kiểm tra phím bấm khẩn cấp (Space / Q / Ctrl+C)
            r, _, _ = select.select([sys.stdin], [], [], 0.01)
            if r:
                key_data = os.read(sys.stdin.fileno(), 1024)
                if 32 in key_data or ord("q") in key_data or ord("Q") in key_data or 3 in key_data:
                    print("\n🛑 NGƯỜI DÙNG ĐÃ NHẤN DỪNG KHẨN CẤP!")
                    send_velocity(vehicle, 0.0, 0.0)
                    return False

            state = vehicle.poll()
            if state and vehicle.measured:
                event = telemetry_event(state, vehicle.measured, now)
                path_estimator.update(event)

            # Lấy vị trí xe hiện tại (ưu tiên SLAM tuyệt đối từ ROS / RViz2)
            current_pose, pose_source = get_current_pose(now)
            cur_x = current_pose["x"]
            cur_y = current_pose["y"]
            cur_yaw = current_pose["yaw"]

            # Đọc và phân tích chùm tia LiDAR để phát hiện vật cản
            scan = lidar_reader.get_scan() if lidar_reader else []
            obs = detector.analyze(scan)

            target = smooth_path[target_idx]
            target_x, target_y = target[0], target[1]
            dx = target_x - cur_x
            dy = target_y - cur_y
            dist_to_wp = math.hypot(dx, dy)
            # Khoảng cách thực tế tới vạch đích xuất phát (gốc 0, 0, 0)
            dist_to_origin = math.hypot(origin_pt[0] - cur_x, origin_pt[1] - cur_y)

            # Chuyển điểm kế tiếp: nếu đã tới gần waypoint trung gian (dist < 0.16m)
            # hoặc nếu điểm kế tiếp gần hơn điểm hiện tại
            if target_idx < len(smooth_path) - 1:
                if dist_to_wp < 0.16:
                    target_idx += 1
                    continue
                next_pt = smooth_path[target_idx + 1]
                dist_to_next = math.hypot(next_pt[0] - cur_x, next_pt[1] - cur_y)
                if dist_to_next < dist_to_wp:
                    target_idx += 1
                    continue

            # === XỬ LÝ VỀ ĐÍCH: NẾU ĐÃ TỚI GẦN VẠCH GỐC -> CHUYỂN SANG BÁM THẲNG GỐC (0,0) ===
            if target_idx == len(smooth_path) - 1:
                # Đang ở chặng cuối cùng về gốc origin_pt
                if dist_to_origin <= 0.03:
                    break
            elif dist_to_origin <= 0.05:
                # Đã về rất sát gốc dù chưa duyệt hết waypoint
                break

            goal_heading = math.atan2(dy, dx)
            heading_err = normalize_angle(goal_heading - cur_yaw)

            # === XỬ LÝ NÉ VẬT CẢN VÀ ĐIỀU HƯỚNG TRONG NGÕ BẰNG LIDAR ===
            if obs["is_critical"]:
                # TRƯỜNG HỢP 1: Có vật cản THỰC SỰ chặn ngay trước đầu xe (< 22cm) -> DỪNG VÀ XOAY NÉ
                avoidance_active = True
                linear_cmd = 0.0
                angular_cmd = obs["suggested_turn"] * (MIN_TURN_RATE * 0.75)
                status_text = f"🛑 PHANH CHẶN ĐẦU ({obs['min_front_dist']:.2f}m)! Đang lách..."
            elif obs["has_obstacle"]:
                # TRƯỜNG HỢP 2: Có vật cản chặn phía trước (22cm - 38cm) -> Giảm tốc và bẻ lái né
                avoidance_active = True
                linear_cmd = 0.15
                turn_dir = obs["suggested_turn"]
                angular_cmd = max(-MIN_TURN_RATE * 0.6, min(MIN_TURN_RATE * 0.6, 0.5 * heading_err + 0.5 * turn_dir * MIN_TURN_RATE))
                direction_str = "TRÁI" if turn_dir > 0 else "PHẢI"
                status_text = f"⚠️ NÉ VẬT CẢN ({obs['min_front_dist']:.2f}m) sang {direction_str}..."
            elif obs["in_corridor"]:
                # TRƯỜNG HỢP 3: Đi trong ngõ hẹp (~60cm) -> GIỮ TIM ĐƯỜNG
                avoidance_active = False
                linear_cmd = min(speed_limit, 0.24)  # Tăng tốc trong ngõ lên 0.24 m/s
                base_angular = 1.3 * heading_err
                angular_cmd = max(-MIN_TURN_RATE * 0.55, min(MIN_TURN_RATE * 0.55, base_angular + obs["centering_angular"]))
                status_text = f"🛣️ GIỮ TIM NGÕ (L:{obs['left_clearance']:.2f}m, R:{obs['right_clearance']:.2f}m)"
            else:
                # TRƯỜNG HỢP 4: Đường rộng thông thoáng -> CHẠY NHANH BÁM THEO QUỸ ĐẠO
                avoidance_active = False
                # Khi gần về đến đích (< 0.35m), giữ tốc độ tối thiểu 0.16 m/s để đủ PWM thắng ma sát
                if dist_to_origin < 0.35:
                    if abs(heading_err) > 0.60:
                        linear_cmd = 0.0
                        turn_direction = 1.0 if heading_err > 0 else -1.0
                        angular_cmd = turn_direction * (MIN_TURN_RATE * 0.75)
                    else:
                        linear_cmd = 0.18
                        angular_cmd = max(-MIN_TURN_RATE * 0.75, min(MIN_TURN_RATE * 0.75, 1.5 * heading_err))
                else:
                    if abs(heading_err) > 0.45:
                        linear_cmd = 0.0
                        turn_direction = 1.0 if heading_err > 0 else -1.0
                        angular_cmd = turn_direction * MIN_TURN_RATE
                    else:
                        cos_factor = max(0.4, math.cos(heading_err))
                        linear_cmd = max(0.18, speed_limit * cos_factor)
                        angular_cmd = max(-MIN_TURN_RATE, min(MIN_TURN_RATE, 1.8 * heading_err))

                status_text = f"🟢 ĐƯỜNG THOÁNG [{pose_source}]"

            if now >= next_send:
                send_velocity(vehicle, linear_cmd, angular_cmd)
                next_send = now + 0.05

            if now - last_print >= 0.25:
                print(f"\r[QUAY VỀ {target_idx}/{len(smooth_path)-1}] Đích: {dist_to_origin:.2f}m | {status_text:<38} ", end="", flush=True)
                last_print = now

        # === BƯỚC CĂN CHỈNH TIẾP CẬN TỐI HẬU VÀO TÂM VẠCH ĐÍCH (FINAL DOCKING <= 4CM) ===
        dock_deadline = time.monotonic() + 4.0
        while time.monotonic() < dock_deadline:
            now = time.monotonic()
            r, _, _ = select.select([sys.stdin], [], [], 0.01)
            if r:
                break
            state = vehicle.poll()
            if state and vehicle.measured:
                event = telemetry_event(state, vehicle.measured, now)
                path_estimator.update(event)

            current_pose, _ = get_current_pose(now)
            cur_x, cur_y, cur_yaw = current_pose["x"], current_pose["y"], current_pose["yaw"]
            dx = origin_pt[0] - cur_x
            dy = origin_pt[1] - cur_y
            dist_to_origin = math.hypot(dx, dy)

            if dist_to_origin <= 0.04:  # Đã vào trong phạm vi 4cm: Thành công tuyệt đối
                break

            target_heading = math.atan2(dy, dx)
            h_err = normalize_angle(target_heading - cur_yaw)

            # Nếu góc lệch lớn: xoay nhẹ trước với lực quay đủ PWM
            if abs(h_err) > 0.40:
                t_dir = 1.0 if h_err > 0 else -1.0
                send_velocity(vehicle, 0.0, t_dir * (MIN_TURN_RATE * 0.8))
            else:
                # Tốc độ tiến tối thiểu 0.16 m/s để đảm bảo đủ lực kéo động cơ di chuyển
                dock_speed = 0.16
                send_velocity(vehicle, dock_speed, 1.2 * h_err)
            time.sleep(0.05)

        # === DỪNG VÀ ỔN ĐỊNH TẠI VẠCH ĐÍCH (1-2s) ===
        send_velocity(vehicle, 0.0, 0.0)
        print("\n\n🎯 Đã về đến vạch xuất phát! Dừng 1.5 giây để xe ổn định...")
        vehicle.stop_and_confirm(1.5)

        # Căn chỉnh lại góc hướng ban đầu (Heading Alignment)
        target_yaw = origin_pt[2]
        print("📐 Đang căn chỉnh lại góc hướng ban đầu theo hệ quy chiếu SLAM...")

        align_deadline = time.monotonic() + 6.0
        while time.monotonic() < align_deadline:
            now = time.monotonic()
            r, _, _ = select.select([sys.stdin], [], [], 0.01)
            if r:
                break
            state = vehicle.poll()
            if state and vehicle.measured:
                event = telemetry_event(state, vehicle.measured, now)
                path_estimator.update(event)

            current_pose, _ = get_current_pose(now)
            yaw_err = normalize_angle(target_yaw - current_pose["yaw"])

            if abs(yaw_err) <= math.radians(3.0):  # Lệch dưới 3 độ: Đạt chuẩn
                break

            turn_dir = 1.0 if yaw_err > 0 else -1.0
            align_angular = turn_dir * min(MIN_TURN_RATE, max(0.40, 1.2 * abs(yaw_err)))
            send_velocity(vehicle, 0.0, align_angular)
            time.sleep(0.05)

        send_velocity(vehicle, 0.0, 0.0)
        vehicle.stop_and_confirm(0.5)

        # Báo cáo sai số
        now = time.monotonic()
        final_pose, pose_src = get_current_pose(now)
        final_drift_m = math.hypot(final_pose["x"] - origin_pt[0], final_pose["y"] - origin_pt[1])
        final_heading_err_deg = abs(math.degrees(normalize_angle(final_pose["yaw"] - origin_pt[2])))
        return_duration = now - start_return_time

        drift_cm = final_drift_m * 100.0
        drift_rate = (final_drift_m / max(0.1, total_target_distance)) * 100.0

        if drift_cm <= 5.0 and final_heading_err_deg <= 3.0:
            rating = "🟢 CỰC KỲ XUẤT SẮC (Xe về gần như trùng khít vị trí và hướng ban đầu)"
        elif drift_cm <= 12.0 and final_heading_err_deg <= 5.0:
            rating = "🟡 TỐT (Đạt tiêu chuẩn điều hướng tự động AGV)"
        else:
            rating = "🟠 CHẤP NHẬN ĐƯỢC (Đã né vật cản an toàn và về đích)"

        print("\n" + "=" * 70)
        print(f"          🎉 BÁO CÁO KẾT QUẢ XE TỰ ĐỘNG QUAY VỀ [{pose_src}]")
        print("=" * 70)
        print(f"• Thời gian tự quay về      : {return_duration:.1f} giây")
        print(f"• Tọa độ điểm xuất phát     : X = {origin_pt[0]:.3f} m, Y = {origin_pt[1]:.3f} m, Yaw = {math.degrees(origin_pt[2]):.1f}°")
        print(f"• Tọa độ thực tế khi quay về : X = {final_pose['x']:.3f} m, Y = {final_pose['y']:.3f} m, Yaw = {math.degrees(final_pose['yaw']):.1f}°")
        print("-" * 70)
        print(f"• SAI SỐ ĐIỂM ĐỖ (Position) : {drift_cm:.1f} cm (Chênh lệch: {final_drift_m:.3f} m)")
        print(f"• SAI SỐ GÓC XOAY (Heading) : {final_heading_err_deg:.1f}°")
        print(f"• TỶ LỆ TRÔI THEO QUÃNG ĐƯỜNG: {drift_rate:.2f} %")
        print("-" * 70)
        print(f"• ĐÁNH GIÁ ĐỘ AN TOÀN & ĐỘ CHÍNH XÁC: {rating}")
        print("=" * 70)
        return True

    except Exception as e:
        print(f"\n❌ Lỗi trong quá trình tự quay về: {e}")
        try:
            send_velocity(vehicle, 0.0, 0.0)
        except Exception:
            pass
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lái xe ghi nhận lộ trình và tự động quay về né vật cản bằng LiDAR")
    parser.add_argument("--port", help="Cổng xe (mặc định tự nhận diện)")
    parser.add_argument("--lidar-port", help="Cổng LiDAR (mặc định tự nhận diện CP2102)")
    parser.add_argument("--baud", type=int, default=1500000)
    parser.add_argument("--speed", type=float, default=DEFAULT_DRIVE_SPEED, help="Tốc độ lái thủ công (mặc định: 0.36 m/s)")
    args = parser.parse_args(argv)

    if not sys.stdin.isatty():
        print("❌ Cần terminal tương tác để lái xe. Nếu dùng SSH hãy thêm cờ -t (ssh -t ...).", file=sys.stderr)
        return 1

    lidar_p = terminal_ros.select_lidar_port(args.lidar_port)
    if not lidar_p or not os.path.exists(lidar_p):
        print('❌ Cần LiDAR CP2102 để tự quay về và kết nối RViz2.', file=sys.stderr)
        return 1

    print("=" * 70)
    print("  LÁI XE GHI NHẬN LỘ TRÌNH VÀ TỰ QUAY VỀ + NÉ VẬT CẢN BẰNG LIDAR")
    print("=" * 70)
    print("📋 HƯỚNG DẪN:")
    print("  1. Dán băng dính đánh dấu vị trí đỗ xuất phát của xe trên sàn.")
    print("  2. Dùng phím mũi tên [↑, ↓, ←, →] để lái xe đi tùy ý.")
    print("  3. Nhấn [ENTER] bất cứ lúc nào: XE TỰ QUAY VỀ VÀ TỰ NÉ VẬT CẢN!")
    print("  4. Phím Space: Dừng xe | Q hoặc Ctrl+C: Thoát.")
    print("=" * 70)
    print("⏳ Đang kết nối xe và cảm biến LiDAR...")

    vehicle = None
    lidar_reader = None
    settings = None
    ros_session = RosSession()

    try:
        lidar_reader = RosLidarReader()
        ros_session.start(lidar_p)
        vehicle = connect_vehicle(args.port, args.baud)
        print(f"✅ Đã nối xe  : {vehicle.port} @ {args.baud} baud; xác nhận DỪNG.")
        print(f"🔋 {format_battery_log(vehicle)}")

        print(f'✅ LiDAR {lidar_p}: ROS đọc UART, auto return nhận bản quét qua UDP.')

        path_estimator = RosPathEstimator(ros_session.feed)
        scan_matcher = ScanMatcher()
        # Đợi 1 chút để lấy tọa độ gốc từ SLAM nếu có
        start_pose = (0.0, 0.0, 0.0)
        time.sleep(0.3)
        init_slam, _ = lidar_reader.get_slam_pose()
        if init_slam is not None:
            start_pose = init_slam
            print(f"📍 Tọa độ gốc ban đầu (SLAM): X={start_pose[0]:+.3f}m, Y={start_pose[1]:+.3f}m, Yaw={math.degrees(start_pose[2]):+.1f}°")
        else:
            print("📍 Tọa độ gốc ban đầu: (0.0, 0.0, 0.0)")

        recorded_waypoints = [start_pose]

        settings = termios.tcgetattr(sys.stdin.fileno())
        tty.setraw(sys.stdin.fileno())

        keys = AutoReturnKeyDecoder()
        current_command = 0
        command_expires = 0
        next_send = 0
        last_log = 0
        total_driven_dist = 0.0
        last_recorded_pos = (start_pose[0], start_pose[1])
        prev_scan = None
        event = None
        detector = ObstacleDetector()

        print("\r\n🎮 BẮT ĐẦU: Lái xe bằng phím mũi tên | Nhấn [ENTER] để TỰ QUAY VỀ!\r\n", end="", flush=True)

        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0.01)
            commands = []
            if r:
                data = os.read(sys.stdin.fileno(), 1024)
                if not data:
                    break
                commands = keys.feed(data)
                for cmd in commands:
                    if cmd == -1:
                        return 0
                    elif cmd == 100:  # ENTER: Kích hoạt xe tự quay về!
                        send_velocity(vehicle, 0.0, 0.0)
                        vehicle.stop_and_confirm(0.3)
                        success = run_auto_return(vehicle, recorded_waypoints, path_estimator, lidar_reader=lidar_reader)
                        if success:
                            # Cập nhật lại điểm gốc mới sau khi đã về đích thành công
                            now_pose = path_estimator.snapshot(time.monotonic())["pose"]
                            if lidar_reader and hasattr(lidar_reader, "get_slam_pose"):
                                s_pose, _ = lidar_reader.get_slam_pose()
                                if s_pose is not None:
                                    now_pose = {"x": s_pose[0], "y": s_pose[1], "yaw": s_pose[2]}
                            recorded_waypoints = [(now_pose["x"], now_pose["y"], now_pose["yaw"])]
                            last_recorded_pos = (now_pose["x"], now_pose["y"])
                            print("✅ Đã chốt lại vị trí đích. Lái tiếp chuyến mới và nhấn ENTER để quay về!", flush=True)

                        print("\r\n👉 Nhấn Q hoặc Ctrl+C để thoát, hoặc dùng phím mũi tên tiếp tục lái xe...\r\n", end="", flush=True)
                        current_command = 0
                        command_expires = 0
                    else:
                        current_command = cmd
                        command_expires = time.monotonic() + 0.650

            now = time.monotonic()
            state = vehicle.poll()
            if state and vehicle.measured:
                event = telemetry_event(state, vehicle.measured, now)
                path_estimator.update(event)

            # Lấy vị trí xe hiện tại (ưu tiên SLAM chính xác từ ROS / RViz2)
            cur_slam, slam_src = (None, None)
            if lidar_reader and hasattr(lidar_reader, "get_slam_pose"):
                cur_slam, slam_src = lidar_reader.get_slam_pose()

            if cur_slam is not None:
                cur_x, cur_y, cur_yaw = cur_slam
                pose_tag = "SLAM"
            else:
                snapshot = path_estimator.snapshot(now)
                pose = snapshot["pose"]
                cur_x, cur_y, cur_yaw = pose["x"], pose["y"], pose["yaw"]
                pose_tag = "ODOM"

            snapshot = path_estimator.snapshot(now)
            total_driven_dist = snapshot["travel_distance"]

            # Lấy bản quét LiDAR qua ROS UDP socket
            cur_scan = lidar_reader.get_scan() if lidar_reader else []

            # Lưu waypoint mỗi khi xe di chuyển cách điểm trước đó >= 0.08m hoặc quay >= 0.08 rad
            dist_from_last = math.hypot(cur_x - last_recorded_pos[0], cur_y - last_recorded_pos[1])
            yaw_from_last = abs(normalize_angle(cur_yaw - recorded_waypoints[-1][2]))
            if dist_from_last >= 0.08 or yaw_from_last >= 0.08:
                recorded_waypoints.append((cur_x, cur_y, cur_yaw))
                last_recorded_pos = (cur_x, cur_y)

            # Phát lệnh lái xe thủ công
            if now >= next_send:
                active_cmd = current_command if now < command_expires else 0
                if active_cmd == 0:
                    send_velocity(vehicle, 0.0, 0.0)
                elif active_cmd == 1:  # Tiến
                    # Nếu đang lái tiến mà có vật cản sát trước mặt (< 28cm) thì tự phanh an toàn
                    obs_info = detector.analyze(cur_scan)
                    if obs_info["is_critical"]:
                        send_velocity(vehicle, 0.0, 0.0)
                    else:
                        send_velocity(vehicle, args.speed, 0.0)
                elif active_cmd == 2:  # Lùi
                    send_velocity(vehicle, -args.speed, 0.0)
                elif active_cmd == 3:  # Xoay trái
                    send_velocity(vehicle, 0.0, MIN_TURN_RATE)
                elif active_cmd == 4:  # Xoay phải
                    send_velocity(vehicle, 0.0, -MIN_TURN_RATE)
                next_send = now + 0.05

            if now - last_log >= 0.4:
                obs_status = ""
                if cur_scan:
                    obs_info = detector.analyze(cur_scan)
                    if obs_info["is_critical"]:
                        obs_status = f" | 🛑 Cản: {obs_info['min_front_dist']:.2f}m"
                    elif obs_info["has_obstacle"]:
                        obs_status = f" | ⚠️ Cản: {obs_info['min_front_dist']:.2f}m"
                    else:
                        obs_status = " | 🛡️ Trước: thoáng"

                cmd_name = NAMES.get(current_command if now < command_expires else 0, "--")
                print(f"\r[{cmd_name:<8}] [{pose_tag}] X={cur_x:+.2f}m Y={cur_y:+.2f}m | Điểm: {len(recorded_waypoints):2d} | S={total_driven_dist:.2f}m{obs_status} | [ENTER: Quay về] ", end="", flush=True)
                last_log = now

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"\r\n❌ Lỗi: {e}", file=sys.stderr)
        return 1
    finally:
        if lidar_reader:
            lidar_reader.stop()
        if vehicle:
            try:
                send_velocity(vehicle, 0.0, 0.0)
                vehicle.stop_and_confirm(0.3)
            except Exception:
                pass
            vehicle.close()
        ros_session.close()
        if settings is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, settings)
            print("\r\n🛑 Xe đã dừng hẳn và thoát chương trình.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
