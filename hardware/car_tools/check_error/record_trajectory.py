#!/usr/bin/env python3
"""
Ghi dữ liệu hành trình di chuyển của xe ra file CSV (Record Vehicle Trajectory to CSV).
- Cho phép người dùng nhập tọa độ khởi tạo ban đầu (X0, Y0).
- Nhập đường dẫn file CSV để lưu.
- Lái xe bằng các phím mũi tên [↑, ↓, ←, →], Space dừng, Q hoặc Ctrl+C để kết thúc.
- Trong lúc di chuyển, định kỳ ghi nhận timestamp, x, y, yaw, vận tốc, nguồn vị trí (SLAM / ODOM).
- Hỗ trợ RViz2 thông qua ROS Discovery Server giống như auto_return.py.
"""
import argparse
import csv
import glob
import math
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import termios
import threading
import time
import tty
import json
import re
import numpy as np

# Xác định đường dẫn thư mục firmware xe chứa serial_keyboard.py và lidar_core.py
if (Path(__file__).resolve().parent.parent / "serial_keyboard.py").is_file():
    FIRMWARE_DIR = Path(__file__).resolve().parent.parent
else:
    FIRMWARE_DIR = Path(__file__).resolve().parent.parent.parent / "stm32_car_firmware"

if str(FIRMWARE_DIR) not in sys.path:
    sys.path.insert(0, str(FIRMWARE_DIR))

# Xác định đường dẫn gốc chứa thư mục algo
ROOT_DIR = None
for _p in [Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent, *Path(__file__).resolve().parents]:
    if (_p / "algo" / "uwb_receiver.py").is_file():
        ROOT_DIR = _p
        break

if ROOT_DIR:
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    if str(ROOT_DIR / "algo") not in sys.path:
        sys.path.insert(0, str(ROOT_DIR / "algo"))

try:
    import serial
except ImportError:
    print("❌ Lỗi: Cần thư viện pyserial. Chạy: python3 -m pip install pyserial", file=sys.stderr)
    sys.exit(1)

try:
    from algo.uwb_receiver import UWBFrameParser, decompress_cir_numpy
except ImportError:
    try:
        from uwb_receiver import UWBFrameParser, decompress_cir_numpy
    except ImportError as e:
        print(f"❌ Lỗi: Không thể import UWBFrameParser và decompress_cir_numpy từ algo/uwb_receiver.py: {e}", file=sys.stderr)
        sys.exit(1)

from lidar_core import PathEstimator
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
    """Chuyển tiếp mọi cập nhật pose tới ROS container để hiển thị trên RViz2."""
    def __init__(self, event_sink):
        super().__init__()
        self.event_sink = event_sink

    def update(self, event):
        self.event_sink(event)
        return super().update(event)


class RosLidarReader:
    """Nhận dữ liệu quét LiDAR và tọa độ SLAM map_pose phát trực tiếp từ container ROS 2 qua UDP."""
    def __init__(self, port=18766):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(('127.0.0.1', port))
        except BaseException:
            self.sock.close()
            raise
        self.sock.setblocking(False)
        self.latest_slam_pose = None
        self.latest_mapping_status = None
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
                    if 'pose' in data and data['pose'] is not None:
                        p = data['pose']
                        if all(k in p and isinstance(p[k], (int, float)) and math.isfinite(p[k]) for k in ('x', 'y', 'yaw')):
                            self.latest_slam_pose = (float(p['x']), float(p['y']), float(p['yaw']))
                            self.latest_mapping_status = data.get('mapping_status')
                            self.last_pose_time = now
            except (ValueError, TypeError, UnicodeDecodeError):
                continue

    def get_slam_pose(self):
        self._poll()
        if self.latest_slam_pose and time.monotonic() - self.last_pose_time < 1.0:
            return self.latest_slam_pose, self.latest_mapping_status
        return None, None

    def stop(self):
        self.sock.close()


class RosSession:
    """Khởi động discovery server và lidar_ros_node trong Docker agv-rviz:humble."""
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.started = False

    def start(self, lidar_port):
        name = terminal_ros.CONTAINER_NAME
        running = subprocess.check_output(
            ['docker', 'ps', '--filter', 'status=running', '--filter', f'name=^/{name}$', '--format', '{{.Names}}'],
            text=True).strip()
        if running:
            # Nếu đã chạy sẵn (ví dụ người dùng mở trước bằng make terminal), không khởi tạo lại mà dùng ké
            print("ℹ️ Container agv_ros_lidar đang chạy sẵn, kết nối vào luồng hiện tại.")
            return
        subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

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


def find_uwb_port(override=None):
    if override:
        return os.path.realpath(override)
    for p in ("/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyUSB2", "/dev/ttyUSB3"):
        if os.path.exists(p):
            return p
    return None


class UwbRecord(list):
    """Cấu trúc dữ liệu cho 1 bản ghi UWB 57D (8 trường RF + 50 mẫu CIR).
    Kế thừa list để tương thích hoàn toàn với truy cập theo chỉ mục:
      fields[0]: anchor_id (str, VD: '0x1001')
      fields[1]: distance_mm (int)
      fields[2]: fp_idx (int)
      fields[3]: fp_amp1 (int)
      fields[4]: fp_amp2 (int)
      fields[5]: fp_amp3 (int)
      fields[6]: std_noise (int)
      fields[7]: cir_pwr (int)
      fields[8]: max_noise (int)
      fields[9:]: 50 mẫu CIR (int, cir_0 .. cir_49)
    Đồng thời hỗ trợ truy cập theo thuộc tính (fields.distance_mm) hoặc key (fields['distance_mm']).
    """
    def __init__(self, anchor_id, distance_mm, fp_idx, fp_amp1, fp_amp2, fp_amp3,
                 std_noise, cir_pwr, max_noise, cir_samples, seq=0):
        cir_list = [int(c) for c in cir_samples]
        super().__init__([
            anchor_id, distance_mm, fp_idx, fp_amp1, fp_amp2, fp_amp3,
            std_noise, cir_pwr, max_noise, *cir_list
        ])
        self.anchor_id = anchor_id
        self.distance = distance_mm
        self.distance_mm = distance_mm
        self.fp_index = fp_idx
        self.fp_idx = fp_idx
        self.fp_amp1 = fp_amp1
        self.fp_amp2 = fp_amp2
        self.fp_amp3 = fp_amp3
        self.std_noise = std_noise
        self.cir_pwr = cir_pwr
        self.max_noise = max_noise
        self.cir = cir_list
        self.seq = seq

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, item):
        if isinstance(item, str):
            return getattr(self, item)
        return super().__getitem__(item)


class UwbReader:
    """Đọc dữ liệu 57D từ cổng UWB (mặc định ttyACM0, baud 921600) trong background thread.
    Hỗ trợ đồng thời 2 giao thức:
      1. Binary Packet Protocol: Sync word 0xAA55, Header 28B, CRC-16, nén DPCM/Varint
      2. ASCII CSV Stream: 59 cột (hoặc >= 9 cột) trực tiếp từ firmware module UWB
    """
    def __init__(self, port="/dev/ttyACM0", baud=921600):
        self.port = port
        self.baud = baud
        self.running = True
        self.connected = False
        self.ser = None
        self.lock = threading.Lock()
        self.latest_anchors = {}  # {anchor_id: UwbRecord}
        self.packet_count = 0
        self.last_update_time = 0.0
        self.text_buffer = ""
        self.parser = UWBFrameParser()
        self.thread = threading.Thread(target=self._run, daemon=True, name="uwb-thread")
        self.thread.start()

    def parse_ascii_line(self, line: str):
        """Giải mã dòng ASCII CSV (59 cột hoặc >=9 cột) từ module DWM1001 / Tag firmware."""
        clean = line.strip().rstrip("|").strip()
        if not clean:
            return None
        parts = clean.split(",")
        if len(parts) < 9:
            return None

        raw_id = parts[0].strip()
        if raw_id.lower().startswith("0x"):
            try:
                an_val = int(raw_id, 16)
                anchor_id = f"0x{an_val:04X}"
            except ValueError:
                anchor_id = raw_id
        elif raw_id.isdigit():
            an_val = int(raw_id)
            if an_val in (1001, 1002, 1003, 1004):
                anchor_id = f"0x{an_val:04X}"
            elif an_val < 10:
                anchor_id = f"0x100{an_val + 1}"
            else:
                anchor_id = f"0x{an_val:04X}"
        elif raw_id.upper().startswith("AN"):
            try:
                idx = int(raw_id[2:])
                anchor_id = f"0x100{idx + 1}"
            except ValueError:
                anchor_id = raw_id
        else:
            anchor_id = raw_id

        try:
            distance_mm = int(round(float(parts[1])))
            fp_idx = int(round(float(parts[2])))
            fp_amp1 = int(round(float(parts[3])))
            fp_amp2 = int(round(float(parts[4])))
            fp_amp3 = int(round(float(parts[5])))
            std_noise = int(round(float(parts[6])))
            cir_pwr = int(round(float(parts[7])))
            max_noise = int(round(float(parts[8])))
        except (ValueError, TypeError):
            return None

        cir_samples = []
        for c in parts[9:59]:
            val_c = c.rstrip("|").strip()
            if not val_c:
                cir_samples.append(0)
                continue
            try:
                cir_samples.append(int(val_c, 16))
            except ValueError:
                try:
                    cir_samples.append(int(round(float(val_c))))
                except ValueError:
                    cir_samples.append(0)

        if len(cir_samples) < 50:
            cir_samples.extend([0] * (50 - len(cir_samples)))

        record = UwbRecord(
            anchor_id=anchor_id,
            distance_mm=distance_mm,
            fp_idx=fp_idx,
            fp_amp1=fp_amp1,
            fp_amp2=fp_amp2,
            fp_amp3=fp_amp3,
            std_noise=std_noise,
            cir_pwr=cir_pwr,
            max_noise=max_noise,
            cir_samples=cir_samples[:50],
            seq=0,
        )
        return anchor_id, record

    def process_bytes(self, chunk: bytes) -> int:
        """Xử lý chunk byte (cả binary packet 0xAA55 lẫn text ASCII CSV), giải mã Header và CIR, cập nhật latest_anchors."""
        count = 0
        # 1. Thử giải mã binary protocol 0xAA55
        try:
            for hdr, payload, n in self.parser.feed(chunk):
                try:
                    cir = decompress_cir_numpy(payload, n=n)
                    anchor_id = f"0x{hdr[1]:04X}"
                    distance_mm = int(hdr[2])
                    fp_idx = int(hdr[3])
                    fp_amp1 = int(hdr[4])
                    fp_amp2 = int(hdr[5])
                    fp_amp3 = int(hdr[6])
                    std_noise = int(hdr[7])
                    cir_pwr = int(hdr[8])
                    max_noise = int(hdr[9])
                    seq = int(hdr[-1])

                    cir_samples = [int(v) for v in cir[:50]]
                    if len(cir_samples) < 50:
                        cir_samples.extend([0] * (50 - len(cir_samples)))

                    record = UwbRecord(
                        anchor_id=anchor_id,
                        distance_mm=distance_mm,
                        fp_idx=fp_idx,
                        fp_amp1=fp_amp1,
                        fp_amp2=fp_amp2,
                        fp_amp3=fp_amp3,
                        std_noise=std_noise,
                        cir_pwr=cir_pwr,
                        max_noise=max_noise,
                        cir_samples=cir_samples,
                        seq=seq,
                    )

                    with self.lock:
                        self.latest_anchors[anchor_id] = record
                        self.packet_count += 1
                        self.last_update_time = time.monotonic()
                    count += 1
                except ValueError:
                    continue
        except Exception:
            pass

        # 2. Thử giải mã ASCII CSV stream
        try:
            text = chunk.decode("utf-8", errors="ignore")
            if text:
                self.text_buffer += text
                if "\n" in self.text_buffer or "\r" in self.text_buffer:
                    norm = self.text_buffer.replace("\r\n", "\n").replace("\r", "\n")
                    lines = norm.split("\n")
                    self.text_buffer = lines[-1]
                    for line in lines[:-1]:
                        res = self.parse_ascii_line(line)
                        if res is not None:
                            an_id, record = res
                            with self.lock:
                                self.latest_anchors[an_id] = record
                                self.packet_count += 1
                                self.last_update_time = time.monotonic()
                            count += 1
                if len(self.text_buffer) > 4096:
                    self.text_buffer = self.text_buffer[-2048:]
        except Exception:
            pass

        return count

    def _run(self):
        try:
            if hasattr(self.port, "read"):
                self.ser = self.port
            else:
                self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
                try:
                    self.ser.dtr = True
                    self.ser.rts = True
                except Exception:
                    pass
                time.sleep(0.05)
                try:
                    self.ser.reset_input_buffer()
                except Exception:
                    pass
            self.connected = True

            while self.running:
                try:
                    in_w = self.ser.in_waiting if hasattr(self.ser, "in_waiting") and isinstance(self.ser.in_waiting, int) else 0
                    chunk = self.ser.read(max(1, in_w))
                except Exception:
                    time.sleep(0.01)
                    continue

                if not chunk:
                    time.sleep(0.005)
                    continue

                self.process_bytes(chunk)
        except Exception:
            self.connected = False
        finally:
            try:
                if self.ser and hasattr(self.ser, "close"):
                    self.ser.close()
            except Exception:
                pass
            self.connected = False

    def get_latest_data(self):
        with self.lock:
            return dict(self.latest_anchors)

    def stop(self):
        self.running = False
        if hasattr(self, "thread") and self.thread.is_alive() and threading.current_thread() != self.thread:
            self.thread.join(timeout=0.5)
        try:
            if self.ser and hasattr(self.ser, "close"):
                self.ser.close()
        except Exception:
            pass

    @property
    def stats(self):
        return self.parser.stats


def hex_to_decimal(val_str):
    """Chuyển đổi chuỗi Hex 4 ký tự của CIR (hoặc số hex / số nguyên) sang số nguyên thập phân (0-65535)."""
    if val_str is None or val_str == "":
        return ""
    if isinstance(val_str, (int, np.integer)):
        return int(val_str)
    s = str(val_str).strip().rstrip("|").strip()
    if not s:
        return ""
    if s.lower().startswith("0x") or any(c in "abcdefABCDEF" for c in s):
        try:
            return int(s, 16)
        except ValueError:
            pass
    try:
        return int(s, 10)
    except ValueError:
        try:
            return int(s, 16)
        except ValueError:
            return s


class KeyDecoder:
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
            if char in (3, ord("q"), ord("Q")):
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
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def prompt_user_inputs():
    print("=" * 70)
    print("      THIẾT LẬP THÔNG SỐ GHI DỮ LIỆU HÀNH TRÌNH XE (RECORD TRAJECTORY)")
    print("=" * 70)

    # 1. Tọa độ X0
    while True:
        x_input = input("👉 Nhập tọa độ X ban đầu (mét) [mặc định: 0.0]: ").strip()
        if not x_input:
            init_x = 0.0
            break
        try:
            init_x = float(x_input)
            break
        except ValueError:
            print("⚠️ Giá trị không hợp lệ. Vui lòng nhập số thực.")

    # 2. Tọa độ Y0
    while True:
        y_input = input("👉 Nhập tọa độ Y ban đầu (mét) [mặc định: 0.0]: ").strip()
        if not y_input:
            init_y = 0.0
            break
        try:
            init_y = float(y_input)
            break
        except ValueError:
            print("⚠️ Giá trị không hợp lệ. Vui lòng nhập số thực.")

    # 3. File CSV lưu dữ liệu
    default_csv = f"trajectory_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_input = input(f"👉 Nhập đường dẫn file CSV lưu dữ liệu [mặc định: {default_csv}]: ").strip()
    if not csv_input:
        csv_path = default_csv
    else:
        csv_path = csv_input

    # Đảm bảo thư mục cha tồn tại
    target_path = Path(csv_path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    print("-" * 70)
    print(f"📍 Tọa độ khởi tạo ban đầu: X = {init_x:+.3f} m, Y = {init_y:+.3f} m")
    print(f"💾 File CSV xuất dữ liệu  : {target_path}")
    print("=" * 70)
    return init_x, init_y, str(target_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lái xe và ghi dữ liệu timestamp, tọa độ ra file CSV")
    parser.add_argument("--port", help="Cổng xe (mặc định tự nhận diện)")
    parser.add_argument("--lidar-port", help="Cổng LiDAR (mặc định tự nhận diện CP2102)")
    parser.add_argument("--uwb-port", help="Cổng UWB (mặc định /dev/ttyACM0)")
    parser.add_argument("--uwb-baud", type=int, default=921600, help="Baudrate UWB (mặc định: 921600)")
    parser.add_argument("--baud", type=int, default=1500000)
    parser.add_argument("--speed", type=float, default=DEFAULT_DRIVE_SPEED, help="Tốc độ lái (mặc định: 0.36 m/s)")
    parser.add_argument("--turn", type=float, default=MIN_TURN_RATE, help=f"Tốc độ xoay (rad/s, mặc định: {MIN_TURN_RATE:.2f})")
    parser.add_argument("--x0", type=float, default=None, help="Tọa độ X ban đầu")
    parser.add_argument("--y0", type=float, default=None, help="Tọa độ Y ban đầu")
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn file CSV lưu dữ liệu")
    args = parser.parse_args(argv)

    # Nếu chưa truyền tham số từ CLI, hỏi tương tác
    if args.x0 is None or args.y0 is None or args.output is None:
        init_x_val, init_y_val, output_file = prompt_user_inputs()
    else:
        init_x_val = args.x0
        init_y_val = args.y0
        output_file = str(Path(args.output).expanduser().resolve())
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    lidar_p = find_lidar_port(args.lidar_port)
    if not lidar_p or not os.path.exists(lidar_p):
        print(f"⚠️ Cảnh báo: Không tìm thấy LiDAR CP2102. Chế độ đo sẽ sử dụng Odometry xe thay cho SLAM.", file=sys.stderr)

    uwb_p = find_uwb_port(args.uwb_port)

    print("\n⏳ Đang kết nối xe, LiDAR và hệ thống UWB...")
    vehicle = None
    lidar_reader = None
    uwb_reader = None
    settings = None
    ros_session = RosSession()

    trajectory_records = []

    try:
        if lidar_p and os.path.exists(lidar_p):
            lidar_reader = RosLidarReader()
            ros_session.start(lidar_p)
            print(f"✅ LiDAR {lidar_p}: Đã kết nối ROS 2 & phát SLAM map_pose.")

        if uwb_p and os.path.exists(uwb_p):
            try:
                uwb_reader = UwbReader(uwb_p, args.uwb_baud)
                print(f"✅ UWB {uwb_p} @ {args.uwb_baud} baud: Đã mở luồng nhận dữ liệu 57D.")
                # Chờ ngắn để luồng đọc cập nhật anchor ban đầu
                uwb_deadline = time.monotonic() + 1.5
                while time.monotonic() < uwb_deadline:
                    if len(uwb_reader.get_latest_data()) > 0:
                        break
                    time.sleep(0.05)
                n_an = len(uwb_reader.get_latest_data())
                if n_an > 0:
                    print(f"🎯 Đã khóa tín hiệu {n_an} Anchor UWB: {', '.join(sorted(uwb_reader.get_latest_data().keys()))}")
                else:
                    print("⚠️ Chưa nhận được gói UWB tức thì; luồng ngầm sẽ tiếp tục nhận khi có tín hiệu.")
            except Exception as uwb_err:
                print(f"⚠️ Không mở được UWB {uwb_p}: {uwb_err}")
        else:
            print("⚠️ Không tìm thấy cổng UWB (/dev/ttyACM0).")

        vehicle = connect_vehicle(args.port, args.baud)
        print(f"✅ Đã nối xe  : {vehicle.port} @ {args.baud} baud; xác nhận DỪNG.")
        print(f"🔋 {format_battery_log(vehicle)}")

        path_estimator = RosPathEstimator(ros_session.feed)

        # Chờ tối đa 3 giây để hệ thống SLAM trong Docker và UDP stream ổn định dữ liệu
        init_slam_ref = None
        if lidar_reader:
            print("⏳ Đang đợi nhận tọa độ định vị SLAM từ LiDAR / RViz2...")
            wait_deadline = time.monotonic() + 3.0
            while time.monotonic() < wait_deadline:
                init_s, _ = lidar_reader.get_slam_pose()
                if init_s is not None:
                    init_slam_ref = init_s
                    print(f"📍 Đã khóa mốc SLAM ban đầu: X={init_s[0]:+.3f}m, Y={init_s[1]:+.3f}m, Yaw={math.degrees(init_s[2]):+.1f}°")
                    break
                time.sleep(0.1)
            if init_slam_ref is None:
                print("⚠️ Chưa nhận được tọa độ SLAM; chương trình sẽ sử dụng Odometry kết hợp bổ sung SLAM khi có.")

        slam_sample_count = 0
        odom_sample_count = 0

        # Cài đặt bàn phím non-blocking
        settings = termios.tcgetattr(sys.stdin.fileno())
        tty.setraw(sys.stdin.fileno())

        keys = KeyDecoder()
        current_command = 0
        command_expires = 0
        next_send = 0
        last_log = 0
        next_sample_time = 0
        SAMPLE_INTERVAL = 0.05  # 20 Hz ghi mẫu một lần

        start_time_monotonic = time.monotonic()
        start_time_unix = time.time()

        print("\r\n🎮 BẮT ĐẦU: Lái xe bằng phím mũi tên [↑, ↓, ←, →] | Space: Dừng | Q hoặc Ctrl+C: Dừng và lưu CSV\r\n", end="", flush=True)

        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0.01)
            if r:
                data = os.read(sys.stdin.fileno(), 1024)
                if not data:
                    break
                commands = keys.feed(data)
                for cmd in commands:
                    if cmd == -1:  # Q hoặc Ctrl+C
                        raise KeyboardInterrupt
                    else:
                        current_command = cmd
                        command_expires = time.monotonic() + 0.650

            now = time.monotonic()
            state = vehicle.poll()
            cur_linear_meas = 0.0
            cur_angular_meas = 0.0
            cur_battery_v = None
            cur_battery_pct = None

            if state and vehicle.measured:
                event = telemetry_event(state, vehicle.measured, now)
                path_estimator.update(event)

            # Đọc tốc độ và điện áp pin từ vehicle.measured:
            # vehicle.measured là tuple (left_m_s, right_m_s, yaw_deg, battery_v)
            meas = getattr(vehicle, "measured", None)
            if meas:
                if isinstance(meas, (list, tuple)) and len(meas) >= 2:
                    v_left = float(meas[0])
                    v_right = float(meas[1])
                    cur_linear_meas = (v_left + v_right) / 2.0
                    cur_angular_meas = (v_right - v_left) / max(0.01, WHEEL_BASE)
                    if len(meas) >= 4 and math.isfinite(meas[3]):
                        cur_battery_v = meas[3]
                elif isinstance(meas, dict):
                    cur_linear_meas = float(meas.get("linear", 0.0))
                    cur_angular_meas = float(meas.get("angular", 0.0))
                    if "battery" in meas and math.isfinite(meas["battery"]):
                        cur_battery_v = meas["battery"]

            if cur_battery_v is not None and cur_battery_v >= 9.0:
                cur_battery_pct = max(0, min(100, int(round((cur_battery_v - 11.2) / (12.6 - 11.2) * 100))))

            # Chuỗi hiển thị pin ngắn gọn cho terminal
            if cur_battery_v is not None:
                if cur_battery_pct is not None:
                    bat_icon = "🪫" if cur_battery_pct < 20 else "🔋"
                    bat_str = f"{bat_icon} {cur_battery_v:.2f}V ({cur_battery_pct}%)"
                else:
                    bat_str = f"🔋 {cur_battery_v:.2f}V"
            else:
                bat_str = "🔋 --V"

            # Lấy tọa độ xe hiện tại (ưu tiên SLAM từ RViz2 / ROS)
            cur_slam, slam_status = (None, None)
            if lidar_reader:
                cur_slam, slam_status = lidar_reader.get_slam_pose()

            if cur_slam is not None:
                if init_slam_ref is None:
                    init_slam_ref = cur_slam
                
                # Hiệu tọa độ trong hệ map SLAM của ROS
                dx_raw = cur_slam[0] - init_slam_ref[0]
                dy_raw = cur_slam[1] - init_slam_ref[1]
                init_yaw = init_slam_ref[2]

                # Biến đổi hệ quy chiếu theo đúng quy ước:
                # Xe bắt đầu hướng về phía trước (+X), rẽ sang trái là (+Y).
                # Xoay vector dịch chuyển (dx_raw, dy_raw) ngược góc khởi tạo (-init_yaw):
                cos_0 = math.cos(init_yaw)
                sin_0 = math.sin(init_yaw)
                dx_local = cos_0 * dx_raw + sin_0 * dy_raw
                dy_local = -sin_0 * dx_raw + cos_0 * dy_raw

                cur_x = init_x_val + dx_local
                cur_y = init_y_val + dy_local
                cur_yaw = normalize_angle(cur_slam[2] - init_yaw)
                pose_tag = "SLAM" if slam_status != "odometry" else "ODOM*"
                slam_sample_count += 1
            else:
                snapshot = path_estimator.snapshot(now)
                pose = snapshot["pose"]
                cur_x = init_x_val + pose["x"]
                cur_y = init_y_val + pose["y"]
                cur_yaw = pose["yaw"]
                pose_tag = "ODOM"
                odom_sample_count += 1

            # Ghi nhận dữ liệu định kỳ vào danh sách bản ghi
            if now >= next_sample_time:
                elapsed = now - start_time_monotonic
                current_unix = start_time_unix + elapsed

                # Thu thập dữ liệu UWB hiện tại (mỗi anchor tạo 1 bản ghi riêng gắn kèm tọa độ và vận tốc xe)
                uwb_data = uwb_reader.get_latest_data() if uwb_reader else {}

                base_rec = {
                    "timestamp": round(current_unix, 4),
                    "elapsed_sec": round(elapsed, 4),
                    "x": round(cur_x, 4),
                    "y": round(cur_y, 4),
                    "yaw_rad": round(cur_yaw, 4),
                    "yaw_deg": round(math.degrees(cur_yaw), 2),
                    "linear_vel": round(cur_linear_meas, 3),
                    "angular_vel": round(cur_angular_meas, 3),
                }

                if uwb_data:
                    for an_id in sorted(uwb_data.keys()):
                        fields = uwb_data[an_id]
                        # fields: [anchor_id, distance, fp_idx, fp_amp1, fp_amp2, fp_amp3, std_noise, cir_pwr, max_noise, cir_0 ... cir_49]
                        rec = dict(base_rec)
                        rec["anchor_id"] = an_id
                        rec["distance"] = fields[1] if len(fields) > 1 else ""
                        rec["fp_index"] = fields[2] if len(fields) > 2 else ""
                        rec["fp_amp1"] = fields[3] if len(fields) > 3 else ""
                        rec["fp_amp2"] = fields[4] if len(fields) > 4 else ""
                        rec["fp_amp3"] = fields[5] if len(fields) > 5 else ""
                        rec["std_noise"] = fields[6] if len(fields) > 6 else ""
                        rec["cir_pwr"] = fields[7] if len(fields) > 7 else ""
                        rec["max_noise"] = fields[8] if len(fields) > 8 else ""

                        # 50 mẫu CIR: Convert từ mã HEX (VD: '01A2', 'FFFF') sang số nguyên thập phân (0-65535)
                        cir_samples = fields[9:]
                        for c_i in range(50):
                            col_name = f"cir_{c_i}"
                            val_hex = cir_samples[c_i] if c_i < len(cir_samples) else ""
                            rec[col_name] = hex_to_decimal(val_hex)
                        trajectory_records.append(rec)
                else:
                    # Nếu chưa có UWB hoặc không cắm UWB, ghi hàng trống cho phần UWB
                    rec = dict(base_rec)
                    rec["anchor_id"] = ""
                    rec["distance"] = ""
                    rec["fp_index"] = ""
                    rec["fp_amp1"] = ""
                    rec["fp_amp2"] = ""
                    rec["fp_amp3"] = ""
                    rec["std_noise"] = ""
                    rec["cir_pwr"] = ""
                    rec["max_noise"] = ""
                    for c_i in range(50):
                        rec[f"cir_{c_i}"] = ""
                    trajectory_records.append(rec)

                next_sample_time = now + SAMPLE_INTERVAL

            # Phát lệnh lái xe
            if now >= next_send:
                active_cmd = current_command if now < command_expires else 0
                if active_cmd == 0:
                    send_velocity(vehicle, 0.0, 0.0)
                elif active_cmd == 1:  # Tiến
                    send_velocity(vehicle, args.speed, 0.0)
                elif active_cmd == 2:  # Lùi
                    send_velocity(vehicle, -args.speed, 0.0)
                elif active_cmd == 3:  # Xoay trái
                    send_velocity(vehicle, 0.0, args.turn)
                elif active_cmd == 4:  # Xoay phải
                    send_velocity(vehicle, 0.0, -args.turn)
                next_send = now + 0.05

            # Hiển thị trên màn hình terminal
            if now - last_log >= 0.25:
                cmd_name = NAMES.get(current_command if now < command_expires else 0, "--")
                uwb_stat = f"UWB:{len(uwb_reader.latest_anchors)}An" if uwb_reader and uwb_reader.connected else "UWB:OFF"
                print(
                    f"\r[{cmd_name:<8}] [{pose_tag}] X={cur_x:+.2f}m Y={cur_y:+.2f}m Yaw={math.degrees(cur_yaw):+5.1f}° | {bat_str} | {uwb_stat} | Ghi: {len(trajectory_records)} dòng | [Q: Thoát] ",
                    end="",
                    flush=True,
                )
                last_log = now

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"\r\n❌ Lỗi trong quá trình hoạt động: {e}", file=sys.stderr)
    finally:
        # 1. Dừng xe lập tức
        if vehicle:
            try:
                send_velocity(vehicle, 0.0, 0.0)
                vehicle.stop_and_confirm(0.3)
            except Exception:
                pass
            vehicle.close()

        # 2. Đóng các cảm biến, UWB và ROS session
        if uwb_reader:
            uwb_reader.stop()
        if lidar_reader:
            lidar_reader.stop()
        ros_session.close()

        # 3. Phục hồi terminal
        if settings is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, settings)

        print("\r\n🛑 Đã dừng xe và chuẩn bị lưu dữ liệu hành trình...")

        # 4. Ghi toàn bộ dữ liệu ra file CSV
        # Cấu trúc: timestamp, elapsed_sec, x, y, yaw_rad, yaw_deg, linear_vel, angular_vel, anchor_id, distance, fp_index, fp_amp1, fp_amp2, fp_amp3, std_noise, cir_pwr, max_noise, cir_0 ... cir_49
        if trajectory_records:
            try:
                csv_headers = [
                    "timestamp",
                    "elapsed_sec",
                    "x",
                    "y",
                    "yaw_rad",
                    "yaw_deg",
                    "linear_vel",
                    "angular_vel",
                    "anchor_id",
                    "distance",
                    "fp_index",
                    "fp_amp1",
                    "fp_amp2",
                    "fp_amp3",
                    "std_noise",
                    "cir_pwr",
                    "max_noise",
                ] + [f"cir_{i}" for i in range(50)]

                with open(output_file, mode="w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=csv_headers)
                    writer.writeheader()
                    writer.writerows(trajectory_records)

                # Thống kê quãng đường (dựa trên tọa độ x, y thay đổi)
                total_dist = 0.0
                last_p = None
                for r in trajectory_records:
                    pt = (float(r["x"]), float(r["y"]))
                    if last_p is not None:
                        total_dist += math.hypot(pt[0] - last_p[0], pt[1] - last_p[1])
                    last_p = pt

                duration = trajectory_records[-1]["elapsed_sec"] - trajectory_records[0]["elapsed_sec"]
                p_start = (float(trajectory_records[0]["x"]), float(trajectory_records[0]["y"]))
                p_end = (float(trajectory_records[-1]["x"]), float(trajectory_records[-1]["y"]))
                drift_m = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])

                total_samples = slam_sample_count + odom_sample_count
                slam_pct = (slam_sample_count / total_samples * 100.0) if total_samples > 0 else 0.0

                print("=" * 70)
                print("              🎉 ĐÃ LƯU DỮ LIỆU HÀNH TRÌNH THÀNH CÔNG")
                print("=" * 70)
                print(f"• Đường dẫn file CSV       : {output_file}")
                print(f"• Tổng số dòng ghi nhận    : {len(trajectory_records)} bản ghi (mỗi mốc gồm các Anchor)")
                print(f"• Tỷ lệ định vị SLAM       : {slam_pct:.1f}% (SLAM: {slam_sample_count} mẫu, ODOM: {odom_sample_count} mẫu)")
                print(f"• Tổng thời gian di chuyển  : {duration:.2f} giây")
                print(f"• Tổng quãng đường di chuyển: {total_dist:.3f} mét")
                print(f"• Tọa độ điểm bắt đầu       : X = {p_start[0]:+.3f}m, Y = {p_start[1]:+.3f}m")
                print(f"• Tọa độ điểm kết thúc      : X = {p_end[0]:+.3f}m, Y = {p_end[1]:+.3f}m")
                print(f"• Sai số khép vòng (Drift)  : {drift_m * 100.0:.1f} cm ({drift_m:.3f} m)")
                print(f"• Cổng UWB kết nối          : {uwb_p if uwb_p else 'Không có'}")
                print("=" * 70)
            except Exception as save_err:
                print(f"❌ Lỗi khi ghi file CSV: {save_err}", file=sys.stderr)
        else:
            print("⚠️ Không có bản ghi dữ liệu nào được tạo.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
