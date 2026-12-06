#!/usr/bin/env python3
"""
uwb_common.py
=============
Module dùng chung cho các chương trình định vị thời gian thực trên Raspberry Pi 4:
  - Tự động nhận diện cổng Serial (Robot STM32 $IMU & DWM1001 CIR 59 trường)
  - Các luồng đọc đa luồng (RobotReader, CirReader, SimReaderThread)
  - Điều khiển xe robot qua bàn phím non-blocking (KeyboardListener)
  - Bộ suy luận Pure NumPy Tiny 1D-CNN (57D -> bias_hat, p_los) không cần TensorFlow
  - Giải thuật Multilateration LSE (Linear & Non-linear)
"""

import glob
import os
from pathlib import Path
from queue import Queue, Empty
import re
import select
import signal
import sys
import termios
import threading
import time
import tty

import numpy as np

# Xác định đường dẫn gốc chứa thư mục algo
for _p in [Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent, *Path(__file__).resolve().parents]:
    if (_p / "algo" / "uwb_receiver.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        if str(_p / "algo") not in sys.path:
            sys.path.insert(0, str(_p / "algo"))
        break

try:
    from algo.uwb_receiver import UWBFrameParser, decompress_cir_numpy
except ImportError:
    try:
        from uwb_receiver import UWBFrameParser, decompress_cir_numpy
    except ImportError:
        UWBFrameParser = None
        decompress_cir_numpy = None

try:
    from scipy.optimize import least_squares
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

import serial
import serial.tools.list_ports

DEFAULT_CIR_PORT = "/dev/ttyACM0"
DEFAULT_CIR_BAUD = 921600
DEFAULT_ROBOT_PORT = "/dev/ttyUSB1"
DEFAULT_ROBOT_BAUD = 1500000

DEFAULT_TELEOP_SPEED = 0.20  # m/s (~20 cm/s, chuẩn hóa theo tập dữ liệu cũ 18.5 - 20.0 cm/s)
DEFAULT_TELEOP_TURN = 0.60   # rad/s (~34.4 deg/s, xoay êm mượt, hạn chế trượt bánh)

N_CIR = 50
N_META_FIELDS = 9
N_IN = 57
CLASS_NAMES = ["LOS", "NLOS (Board)", "NLOS (Table)"]


def normalize_anchor_id(raw_id) -> str:
    """Chuẩn hóa ID anchor về dạng '0x1001' .. '0x1004'."""
    if raw_id is None:
        return ""
    s = str(raw_id).strip().lower().rstrip("|").strip()
    if not s:
        return ""
    if s.startswith("0x"):
        try:
            return f"0x{int(s, 16):04x}"
        except ValueError:
            return s
    if s.isdigit():
        val = int(s)
        if val in (1001, 1002, 1003, 1004):
            return f"0x{val}"
        if val in (4097, 4098, 4099, 4100):
            return f"0x{val:04x}"
        if val < 10:
            return f"0x100{val + 1}"
        return f"0x{val}"
    if s.startswith("an"):
        try:
            idx = int(s[2:])
            return f"0x100{idx + 1}"
        except ValueError:
            return s
    return s


def resolve_file(filename: str) -> Path:
    p = Path(filename)
    if p.exists():
        return p
    candidates = [
        Path(__file__).resolve().parent / filename,
        Path(__file__).resolve().parent / "models" / filename,
        Path(__file__).resolve().parent.parent / filename,
        Path(__file__).resolve().parent.parent / "models" / filename,
        Path(__file__).resolve().parent.parent.parent.parent / "pi_runtime" / "models" / filename,
        Path(__file__).resolve().parent.parent.parent.parent.parent / "outputs" / "checkpoints" / filename,
        Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "raw" / "Moving" / filename,
        Path("models") / filename,
        Path("forPi/models") / filename,
        Path("hardware/pi_runtime/models") / filename,
        Path("outputs/checkpoints") / filename,
        Path("Data/Moving") / filename,
        Path("data/raw/Moving") / filename,
    ]
    for c in candidates:
        if c.exists():
            return c
    return p


def load_anchor_setup(setup_path="setup.txt"):
    anchors = {
        "0x1001": np.array([0.0, 0.0]),
        "0x1002": np.array([0.0, 5909.0]),
        "0x1003": np.array([10236.0, 5909.0]),
        "0x1004": np.array([10236.0, 0.0]),
    }
    actual_path = resolve_file(str(setup_path))
    if actual_path.exists():
        with open(actual_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m = re.match(r"([0-9a-zA-Z_]+)\s*:\s*([-\d.]+)\s*,\s*([-\d.]+)", line)
                if m:
                    aid = normalize_anchor_id(m.group(1))
                    anchors[aid] = np.array([float(m.group(2)), float(m.group(3))])
    return anchors


def auto_detect_ports(user_cir_port=None, user_robot_port=None):
    if user_cir_port is not None and user_robot_port is not None:
        return user_cir_port, user_robot_port

    detected_robot = user_robot_port
    detected_cir = user_cir_port

    print("[*] Đang nhận diện cổng serial phần cứng...")

    # 1. Quét nhanh qua /dev/serial/by-id/ (cực nhanh, không chạm vào LiDAR CP2102)
    by_id_links = sorted(glob.glob("/dev/serial/by-id/*"))
    for link in by_id_links:
        try:
            target = os.path.realpath(link)
            name = os.path.basename(link).lower()
            if detected_cir is None and ("segger" in name or "j-link" in name or "dwm" in name):
                detected_cir = target
            elif detected_robot is None and ("1a86" in name or "ch340" in name or "usb_serial" in name):
                detected_robot = target
        except Exception:
            pass

    if detected_cir is not None and detected_robot is not None:
        print(f"[+] Nhận diện tự động: Robot={detected_robot} @ {DEFAULT_ROBOT_BAUD} | CIR={detected_cir} @ {DEFAULT_CIR_BAUD}")
        return detected_cir, detected_robot

    # 2. Quét thông qua pyserial list_ports
    try:
        ports_info = list(serial.tools.list_ports.comports())
    except Exception:
        ports_info = []

    for p in ports_info:
        dev = p.device
        info_str = f"{p.description or ''} {p.manufacturer or ''} {p.product or ''}".lower()

        # Bỏ qua LiDAR CP2102 để tránh driver bị treo ở baudrate cao
        if "cp2102" in info_str or "silicon" in info_str:
            continue

        if detected_cir is None and ("segger" in info_str or "jlink" in info_str or "j-link" in info_str or "acm" in dev):
            detected_cir = dev
        elif detected_robot is None and ("1a86" in info_str or "ch340" in info_str or "usb-serial" in info_str):
            detected_robot = dev

    # 3. Fallback an toàn nếu chưa phân định
    if detected_cir is None:
        acm_list = sorted(glob.glob("/dev/ttyACM*"))
        detected_cir = acm_list[0] if acm_list else DEFAULT_CIR_PORT

    if detected_robot is None:
        usb_list = sorted(glob.glob("/dev/ttyUSB*"))
        usb_list = [u for u in usb_list if u != detected_cir]
        # Ưu tiên /dev/ttyUSB1 nếu có (thường là CH340 khi USB0 là LiDAR CP2102)
        usb1_candidates = [u for u in usb_list if "1" in u]
        if usb1_candidates:
            detected_robot = usb1_candidates[0]
        elif usb_list:
            detected_robot = usb_list[0]
        else:
            detected_robot = DEFAULT_ROBOT_PORT

    print(f"[+] Nhận diện cổng: Robot={detected_robot} @ {DEFAULT_ROBOT_BAUD} | CIR={detected_cir} @ {DEFAULT_CIR_BAUD}")
    return detected_cir, detected_robot


def normalize_yaw_deg(yaw: float) -> float:
    """Chuẩn hóa góc hướng về phạm vi [-180.0, +180.0] độ."""
    return (float(yaw) + 180.0) % 360.0 - 180.0


class RobotReader(threading.Thread):
    def __init__(self, port, baud, stop_event):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.stop_event = stop_event
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self._latest_v = 0.0
        self._latest_deg = 0.0
        self._latest_raw_deg = 0.0
        self._yaw_zero = None
        self._latest_ts = None
        self.count = 0
        self.ser = None
        self.connected = False
        self.last_error = None
        self.is_done = False
        self.kb_listener = None

    def get_latest(self):
        with self.lock:
            return self._latest_v, self._latest_deg, self._latest_ts

    def get_raw_deg(self):
        with self.lock:
            return self._latest_raw_deg

    def reset_yaw_zero(self, zero_val: float = None):
        """Khóa góc hướng hiện tại làm mốc 0.0 độ (khớp hệ tọa độ bản đồ & tập huấn luyện)."""
        with self.lock:
            if zero_val is not None:
                self._yaw_zero = float(zero_val)
            elif self._latest_raw_deg is not None:
                self._yaw_zero = float(self._latest_raw_deg)
            self._latest_deg = 0.0

    def check_done(self):
        with self.lock:
            return self.is_done

    def send_velocity(self, linear: float, angular: float):
        """Gửi lệnh vận tốc tới xe robot: CMD,VEL,linear,angular hoặc CMD,STOP."""
        if not self.ser or not self.connected:
            return False
        if abs(linear) < 0.005 and abs(angular) < 0.005:
            cmd = b"CMD,STOP\n"
        else:
            cmd = f"CMD,VEL,{linear:.3f},{angular:.3f}\n".encode("ascii")
        try:
            with self.write_lock:
                self.ser.write(cmd)
                self.ser.flush()
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def send_start(self, kp=None):
        if not self.ser or not self.connected:
            return False
        try:
            with self.write_lock:
                if kp is not None:
                    self.ser.write(f"CMD,KP,{kp}\n".encode("utf-8"))
                    self.ser.flush()
                    time.sleep(0.1)
                self.ser.write(b"CMD,START\n")
                self.ser.flush()
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def send_stop(self):
        if not self.ser or not self.connected:
            return False
        try:
            with self.write_lock:
                self.ser.write(b"CMD,STOP\n")
                self.ser.flush()
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def send_resume(self):
        if not self.ser or not self.connected:
            return False
        try:
            with self.write_lock:
                self.ser.write(b"CMD,RESUME\n")
                self.ser.flush()
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def send_turn(self):
        if not self.ser or not self.connected:
            return False
        try:
            with self.write_lock:
                self.ser.write(b"CMD,TURN\n")
                self.ser.flush()
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def send_trim(self, trim_l, trim_r):
        if not self.ser or not self.connected:
            return False
        try:
            cmd = f"CMD,TRIM,{int(trim_l)},{int(trim_r)}\n"
            with self.write_lock:
                self.ser.write(cmd.encode("utf-8"))
                self.ser.flush()
            return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def run(self):
        try:
            self.ser = serial.Serial(port=self.port, baudrate=self.baud, timeout=1.0)
            self.ser.dtr = True
            self.ser.rts = True
            time.sleep(0.2)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            self.connected = True
        except Exception as e:
            self.last_error = str(e)
            self.connected = False
            return

        while not self.stop_event.is_set():
            try:
                raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception as e:
                self.last_error = str(e)
                continue
            if not raw:
                continue

            if "$ROBOT,DONE" in raw or "$DONE" in raw:
                with self.lock:
                    self.is_done = True
                continue

            if "[NAV]" in raw and ("Canh" in raw or "Quay" in raw):
                if self.kb_listener is not None:
                    self.kb_listener.reset_trim()

            if raw.startswith("$IMU"):
                parts = [p.strip() for p in raw.split(",")]
                if len(parts) >= 3:
                    try:
                        v = float(parts[1])
                        raw_deg = float(parts[2])
                        with self.lock:
                            self._latest_v = v
                            self._latest_raw_deg = raw_deg
                            if self._yaw_zero is None:
                                self._yaw_zero = raw_deg
                            self._latest_deg = normalize_yaw_deg(raw_deg - self._yaw_zero)
                            self._latest_ts = time.time()
                        self.count += 1
                    except ValueError:
                        pass
                continue

            if raw.startswith("$TEL"):
                parts = [p.strip() for p in raw.split(",")]
                if len(parts) >= 4:
                    try:
                        vl = float(parts[1])
                        vr = float(parts[2])
                        raw_deg = float(parts[3])
                        v = (vl + vr) / 2.0
                        with self.lock:
                            self._latest_v = v
                            self._latest_raw_deg = raw_deg
                            if self._yaw_zero is None:
                                self._yaw_zero = raw_deg
                            self._latest_deg = normalize_yaw_deg(raw_deg - self._yaw_zero)
                            self._latest_ts = time.time()
                        self.count += 1
                    except ValueError:
                        pass
                continue

        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass


class CirReader(threading.Thread):
    def __init__(self, port, baud, out_queue, stop_event):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.ser = None
        self.connected = False
        self.last_error = None
        self.parser = UWBFrameParser() if UWBFrameParser is not None else None

    def parse_ascii_line(self, line: str):
        clean = line.strip().rstrip("|").strip()
        if not clean or clean.startswith("$"):
            return None
        parts = [p.strip() for p in clean.split(",") if p.strip()]
        if len(parts) < 9:
            return None
        aid = normalize_anchor_id(parts[0])
        try:
            dist_mm = int(round(float(parts[1])))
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
                if val_c.startswith("0x") or val_c.startswith("0X") or any(ch in "abcdefABCDEF" for ch in val_c):
                    cir_samples.append(int(val_c, 16))
                else:
                    cir_samples.append(int(round(float(val_c))))
            except ValueError:
                cir_samples.append(0)

        if len(cir_samples) < 50:
            cir_samples.extend([0] * (50 - len(cir_samples)))

        return f"{aid},{dist_mm},{fp_idx},{fp_amp1},{fp_amp2},{fp_amp3},{std_noise},{cir_pwr},{max_noise}," + ",".join(str(c) for c in cir_samples[:50])

    def run(self):
        try:
            self.ser = serial.Serial(port=self.port, baudrate=self.baud, timeout=1.0)
            self.ser.dtr = True
            self.ser.rts = True
            time.sleep(0.2)
            self.ser.reset_input_buffer()
            self.connected = True
        except Exception as e:
            self.last_error = str(e)
            self.connected = False
            return

        text_buffer = ""
        while not self.stop_event.is_set():
            try:
                n = max(1, min(4096, self.ser.in_waiting))
                chunk = self.ser.read(n)
                if not chunk:
                    time.sleep(0.005)
                    continue
            except Exception as e:
                self.last_error = str(e)
                time.sleep(0.01)
                continue

            # 1. Thử giải mã binary protocol 0xAA55
            if self.parser is not None:
                try:
                    for hdr, payload, n_samples in self.parser.feed(chunk):
                        if decompress_cir_numpy is not None:
                            try:
                                cir = decompress_cir_numpy(payload, n=n_samples)
                                aid = f"0x{hdr[1]:04x}"
                                dist_mm = int(hdr[2])
                                fp_idx, fp_amp1, fp_amp2, fp_amp3, std_n, pwr, max_n = hdr[3:10]
                                cir_samples = [int(v) for v in cir[:50]]
                                if len(cir_samples) < 50:
                                    cir_samples.extend([0] * (50 - len(cir_samples)))
                                csv_line = f"{aid},{dist_mm},{fp_idx},{fp_amp1},{fp_amp2},{fp_amp3},{std_n},{pwr},{max_n}," + ",".join(str(c) for c in cir_samples[:50])
                                self.out_queue.put((time.time(), csv_line))
                            except Exception:
                                pass
                except Exception:
                    pass

            # 2. Thử giải mã ASCII CSV stream
            try:
                text = chunk.decode("utf-8", errors="ignore")
                if text:
                    text_buffer += text
                    if "\n" in text_buffer or "\r" in text_buffer:
                        norm = text_buffer.replace("\r\n", "\n").replace("\r", "\n")
                        lines = norm.split("\n")
                        text_buffer = lines[-1]
                        for line in lines[:-1]:
                            sub_frames = line.split("|") if "|" in line else [line]
                            for sf in sub_frames:
                                csv_line = self.parse_ascii_line(sf)
                                if csv_line:
                                    self.out_queue.put((time.time(), csv_line))
                    if len(text_buffer) > 4096:
                        text_buffer = text_buffer[-2048:]
            except Exception:
                pass

        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass


CMD_STOP = 0
CMD_FORWARD = 1
CMD_BACKWARD = 2
CMD_LEFT = 3
CMD_RIGHT = 4

COMMAND_NAMES = {
    CMD_STOP: "DỪNG",
    CMD_FORWARD: "TIẾN",
    CMD_BACKWARD: "LÙI",
    CMD_LEFT: "XOAY TRÁI",
    CMD_RIGHT: "XOAY PHẢI",
}


class KeyDecoder:
    """Giải mã chuỗi byte đầu vào từ terminal (phím mũi tên ANSI, WASD, Space, Q)."""
    def __init__(self):
        self.pending = b""

    def feed(self, data: bytes):
        self.pending += data
        commands = []
        while self.pending:
            if self.pending[0] == 27:  # ESC sequence
                if len(self.pending) < 2:
                    break
                if self.pending[1] in (ord("["), ord("O")):
                    if len(self.pending) < 3:
                        break
                    # ANSI escape codes cho mũi tên:
                    # 65: 'A' (Up), 66: 'B' (Down), 67: 'C' (Right), 68: 'D' (Left)
                    cmd = {
                        65: CMD_FORWARD,
                        66: CMD_BACKWARD,
                        67: CMD_RIGHT,
                        68: CMD_LEFT,
                    }.get(self.pending[2], None)
                    if cmd is not None:
                        commands.append(cmd)
                    self.pending = self.pending[3:]
                    continue
                # ESC không xác định
                self.pending = self.pending[1:]
                continue

            char = self.pending[0]
            self.pending = self.pending[1:]

            if char in (3, ord("q"), ord("Q")):
                commands.append(-1)  # Thoát / Ctrl+C
            elif char in (ord("w"), ord("W")):
                commands.append(CMD_FORWARD)
            elif char in (ord("s"), ord("S")):
                commands.append(CMD_BACKWARD)
            elif char in (ord("a"), ord("A")):
                commands.append(CMD_LEFT)
            elif char in (ord("d"), ord("D")):
                commands.append(CMD_RIGHT)
            elif char == 32:  # Space
                commands.append(CMD_STOP)
            elif char in (ord("+"), ord("=")):
                commands.append(10)  # Tăng tốc độ tiến
            elif char in (ord("-"), ord("_")):
                commands.append(11)  # Giảm tốc độ tiến
            elif char == ord("]"):
                commands.append(12)  # Tăng thời lượng xung xoay (+20ms)
            elif char == ord("["):
                commands.append(13)  # Giảm thời lượng xung xoay (-20ms)
            elif char in (ord("z"), ord("Z"), ord("0")):
                commands.append(14)  # Reset Yaw mốc 0 độ
            elif char in (ord(">"), ord(".")):
                commands.append(15)  # Tăng tốc độ góc (+0.1 rad/s)
            elif char in (ord("<"), ord(",")):
                commands.append(16)  # Giảm tốc độ góc (-0.1 rad/s)
        return commands


class KeyboardTeleop:
    """
    Điều khiển xe AGV trực tiếp từ bàn phím tương tác trong Terminal:
      - Phím mũi tên [↑] / [↓] hoặc [W] / [S]: Tiến / Lùi
      - Phím mũi tên [←] / [→] hoặc [A] / [D]: Xoay trái / phải dạng nhịp xung (Jog pulse)
      - [Z] / [0]: Khóa mốc góc hướng hiện tại thành 0.0° (chuẩn hóa bản đồ)
      - [Space]: Phanh dừng khẩn cấp
      - [+] / [-]: Tăng / Giảm tốc độ tiến lùi (±0.04 m/s)
      - []] / [[]: Tăng / Giảm độ nhạy xung xoay (±20ms / nhịp)
      - [>] / [<]: Tăng / Giảm tốc độ xoay danh định (±0.10 rad/s)
      - [Q] / [Ctrl + C]: Thoát chương trình và lưu CSV an toàn
      - Lệnh xoay dùng thời gian xung ngắn (~100ms) để xoay từng góc nhỏ 10°-15°, tránh bị văng trượt mất kiểm soát.
    """
    def __init__(self, robot_reader, stop_event=None, speed=DEFAULT_TELEOP_SPEED, turn=DEFAULT_TELEOP_TURN, lease_duration=0.35, turn_pulse_duration=0.35, enabled=True):
        self.robot_reader = robot_reader
        self.stop_event = stop_event
        self.speed = float(speed)
        self.turn = float(turn)
        self.lease_duration = float(lease_duration)
        self.turn_pulse_duration = float(turn_pulse_duration)
        self.is_tty = sys.stdin.isatty()
        self.enabled = bool(enabled and self.is_tty)
        self.decoder = KeyDecoder()

        self.current_cmd = CMD_STOP
        self.cmd_expires = 0.0
        self.last_send_time = 0.0
        self.old_settings = None
        self._thread = None
        self._internal_stop = threading.Event()
        self.lock = threading.Lock()

    def start(self):
        if not self.enabled:
            return
        try:
            self.old_settings = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        except Exception:
            self.enabled = False
            return

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._internal_stop.is_set():
            if self.stop_event and self.stop_event.is_set():
                break

            # 1. Non-blocking đọc ký tự từ bàn phím
            try:
                r, _, _ = select.select([sys.stdin], [], [], 0.02)
                if r:
                    data = os.read(sys.stdin.fileno(), 1024)
                    if not data:
                        break
                    cmds = self.decoder.feed(data)
                    now = time.monotonic()
                    for cmd in cmds:
                        if cmd == -1:
                            if self.stop_event:
                                self.stop_event.set()
                            self._internal_stop.set()
                            if self.robot_reader:
                                self.robot_reader.send_stop()
                            try:
                                os.kill(os.getpid(), signal.SIGINT)
                            except Exception:
                                pass
                            return
                        elif cmd == 10:
                            with self.lock:
                                self.speed = min(0.60, round(self.speed + 0.04, 2))
                        elif cmd == 11:
                            with self.lock:
                                self.speed = max(0.12, round(self.speed - 0.04, 2))
                        elif cmd == 12:
                            with self.lock:
                                self.turn_pulse_duration = min(0.35, round(self.turn_pulse_duration + 0.02, 2))
                        elif cmd == 13:
                            with self.lock:
                                self.turn_pulse_duration = max(0.06, round(self.turn_pulse_duration - 0.02, 2))
                        elif cmd == 14:
                            if self.robot_reader:
                                self.robot_reader.reset_yaw_zero()
                        elif cmd == 15:
                            with self.lock:
                                self.turn = min(3.0, round(self.turn + 0.10, 2))
                        elif cmd == 16:
                            with self.lock:
                                self.turn = max(0.1, round(self.turn - 0.10, 2))
                        else:
                            with self.lock:
                                self.current_cmd = cmd
                                if cmd in (CMD_LEFT, CMD_RIGHT):
                                    self.cmd_expires = now + min(self.lease_duration, self.turn_pulse_duration)
                                else:
                                    self.cmd_expires = now + self.lease_duration
            except Exception:
                break

            # 2. Truyền lệnh điều khiển chu kỳ 40ms (25 Hz)
            now = time.monotonic()
            if now - self.last_send_time >= 0.04:
                self.last_send_time = now
                with self.lock:
                    active = self.current_cmd if now < self.cmd_expires else CMD_STOP

                if self.robot_reader and self.robot_reader.connected:
                    if active == CMD_FORWARD:
                        self.robot_reader.send_velocity(self.speed, 0.0)
                    elif active == CMD_BACKWARD:
                        self.robot_reader.send_velocity(-self.speed, 0.0)
                    elif active == CMD_LEFT:
                        self.robot_reader.send_velocity(0.0, self.turn)
                    elif active == CMD_RIGHT:
                        self.robot_reader.send_velocity(0.0, -self.turn)
                    else:
                        self.robot_reader.send_velocity(0.0, 0.0)

    def get_status_str(self):
        if not self.enabled:
            return ""
        now = time.monotonic()
        with self.lock:
            active = self.current_cmd if now < self.cmd_expires else CMD_STOP
        return COMMAND_NAMES.get(active, "DỪNG")

    def stop(self):
        self._internal_stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.3)
        if self.robot_reader:
            try:
                self.robot_reader.send_stop()
            except Exception:
                pass
        if self.old_settings is not None and self.is_tty:
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old_settings)
            except Exception:
                pass
            self.old_settings = None

    def cleanup(self):
        self.stop()


# Giữ tương thích ngược nếu có module khác gọi KeyboardListener
KeyboardListener = KeyboardTeleop


class SimReaderThread(threading.Thread):
    def __init__(self, csv_file: str, fps: float, out_queue: Queue, stop_event: threading.Event):
        super().__init__(daemon=True)
        self.csv_file = str(resolve_file(csv_file))
        self.fps = fps
        self.queue = out_queue
        self.stop_event = stop_event
        self.connected = True
        self.last_error = None
        self._cur_v = 0.0
        self._cur_deg = 0.0
        self.lock = threading.Lock()

    def get_latest(self):
        with self.lock:
            return self._cur_v, self._cur_deg, time.time()

    def run(self):
        if not Path(self.csv_file).exists():
            self.last_error = f"File {self.csv_file} không tồn tại!"
            self.connected = False
            return
        import pandas as pd
        df = pd.read_csv(self.csv_file)
        dt_sleep = 1.0 / max(1.0, self.fps)
        total_rows = len(df)
        row_idx = 0

        while not self.stop_event.is_set():
            row = df.iloc[row_idx]
            row_idx = (row_idx + 1) % total_rows
            with self.lock:
                self._cur_v = float(row.get("robot_V", 0.0)) if pd.notnull(row.get("robot_V")) else 0.0
                self._cur_deg = float(row.get("robot_deg", 0.0)) if pd.notnull(row.get("robot_deg")) else 0.0

            aid = str(row["anchor_id"]).strip().lower()
            rng = str(row["range"])
            fp_idx = str(row.get("FP_IDX", 740))
            fp1 = str(row.get("FP_AMP1", 10000))
            fp2 = str(row.get("FP_AMP2", 10000))
            fp3 = str(row.get("FP_AMP3", 10000))
            std_n = str(row.get("STDEV_NOISE", 80))
            pwr = str(row.get("CIR_PWR", 12000))
            max_n = str(row.get("MAX_NOISE", 1000))
            cir_vals = [str(int(row[f"CIR{i}"])) for i in range(N_CIR)]
            meta = [aid, rng, fp_idx, fp1, fp2, fp3, std_n, pwr, max_n]
            line = ",".join(meta + cir_vals)
            self.queue.put((time.time(), line))
            time.sleep(dt_sleep)


def solve_linear_lse_4anchors(anchor_keys, anchors, ranges_2d):
    """
    Multilateration tuyến tính (Linear LSE) dùng ĐỦ 4 anchor (toàn bộ N anchor).
    Thiết lập hệ phương trình hiệu khoảng cách cho TẤT CẢ các cặp anchor (i, j) với i < j:
      C(N, 2) = 6 cặp phương trình đối xứng:
        2*(x_j - x_i)*x + 2*(y_j - y_i)*y = (r_i^2 - r_j^2) + (x_j^2 + y_j^2) - (x_i^2 + y_i^2)
    Hệ A*x = b gồm 6 phương trình, vai trò của 4 anchor là hoàn toàn bình đẳng và đối xứng.
    """
    keys = list(anchor_keys)
    n = len(keys)
    if n < 3:
        return np.mean([anchors[k] for k in keys], axis=0) if keys else np.zeros(2)

    A = []
    b = []
    for i in range(n):
        for j in range(i + 1, n):
            ki, kj = keys[i], keys[j]
            pi, pj = anchors[ki], anchors[kj]
            ri, rj = ranges_2d.get(ki, 0.0), ranges_2d.get(kj, 0.0)
            if ri <= 0.0 or rj <= 0.0:
                continue
            A.append([2.0 * (pj[0] - pi[0]), 2.0 * (pj[1] - pi[1])])
            b.append((ri**2 - rj**2) + (pj[0]**2 + pj[1]**2) - (pi[0]**2 + pi[1]**2))

    if len(A) < 2:
        return np.mean([anchors[k] for k in keys], axis=0)

    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)

    try:
        x_lin, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if np.isnan(x_lin).any():
            raise ValueError("Linear LSE output NaN")
        return x_lin
    except Exception:
        w = np.array([1.0 / max(1.0, ranges_2d[k]) for k in keys if k in ranges_2d])
        if len(w) == 0 or w.sum() == 0:
            return np.mean([anchors[k] for k in keys], axis=0)
        w /= w.sum()
        valid_keys = [k for k in keys if k in ranges_2d]
        return sum(w[i] * anchors[k] for i, k in enumerate(valid_keys))


def solve_lse_full(anchor_keys, anchors, ranges_2d, init_pos=None):
    """
    Ước lượng định vị LSE hoàn chỉnh:
      Bước 1: Linear LSE dùng đủ 4 anchor (tất cả các cặp đối xứng C(4,2) = 6 pt).
      Bước 2: Tối ưu phi tuyến Gauss-Newton / LM (Pure NumPy) để đạt sai số tối thiểu.
    """
    if init_pos is not None and not np.isnan(init_pos).any():
        x0 = np.array(init_pos, dtype=np.float64)
    else:
        x0 = solve_linear_lse_4anchors(anchor_keys, anchors, ranges_2d)

    x = x0.copy()
    valid_keys = [k for k in anchor_keys if k in ranges_2d and ranges_2d[k] > 0]
    if len(valid_keys) < 3:
        return x0

    for _ in range(10):
        J = []
        r = []
        for aid in valid_keys:
            pa = anchors[aid]
            diff = x - pa
            d = float(np.linalg.norm(diff))
            if d < 1e-4:
                continue
            J.append(diff / d)
            r.append(d - ranges_2d[aid])
        if len(J) < 3:
            break
        J = np.array(J, dtype=np.float64)
        r = np.array(r, dtype=np.float64)
        JtJ = J.T @ J + np.eye(2) * 1e-4
        g = J.T @ r
        try:
            dx = np.linalg.solve(JtJ, -g)
            x += dx
            if np.linalg.norm(dx) < 0.05:
                break
        except Exception:
            break
    return x


class TinyCNNNumpyEngine:
    """Bộ suy luận Pure NumPy Tiny 1D-CNN (không cần TensorFlow)."""
    def __init__(self, npz_path=None):
        if npz_path is None:
            npz_path = "fgo_ekf_weights_numpy.npz"
        actual_path = resolve_file(str(npz_path))
        data = np.load(str(actual_path))
        self.scaler_mean = data["scaler_mean"]
        self.scaler_scale = data["scaler_scale"]
        self.w_conv1 = data["w_conv1"]
        self.b_conv1 = data["b_conv1"]
        self.gamma_bn1 = data["gamma_bn1"]
        self.beta_bn1 = data["beta_bn1"]
        self.mean_bn1 = data["mean_bn1"]
        self.var_bn1 = data["var_bn1"]
        self.w_conv2 = data["w_conv2"]
        self.b_conv2 = data["b_conv2"]
        self.gamma_bn2 = data["gamma_bn2"]
        self.beta_bn2 = data["beta_bn2"]
        self.mean_bn2 = data["mean_bn2"]
        self.var_bn2 = data["var_bn2"]
        self.w_dense = data["w_dense"]
        self.b_dense = data["b_dense"]
        self.w_bias = data["w_bias"]
        self.b_bias = data["b_bias"]
        self.has_cls = "w_cls" in data and np.any(data["w_cls"] != 0)
        if self.has_cls:
            self.w_cls = data["w_cls"]
            self.b_cls = data["b_cls"]
        else:
            self.w_cls = None
            self.b_cls = None

    @staticmethod
    def _conv1d_same(x, w, b):
        L, C_in = x.shape
        K, _, C_out = w.shape
        pad_left = (K - 1) // 2
        pad_right = K - 1 - pad_left
        x_pad = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant")
        out = np.zeros((L, C_out), dtype=np.float32)
        for i in range(L):
            patch = x_pad[i:i+K]
            out[i] = np.sum(patch[:, :, None] * w, axis=(0, 1)) + b
        return out

    @staticmethod
    def _maxpool1d(x, pool_size=2):
        L, C = x.shape
        new_L = L // pool_size
        return x[:new_L*pool_size].reshape(new_L, pool_size, C).max(axis=1)

    @staticmethod
    def _batchnorm(x, gamma, beta, mean, var, eps=1e-3):
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    @staticmethod
    def _softmax(x):
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def predict(self, feat_57d_raw):
        x = (feat_57d_raw - self.scaler_mean) / self.scaler_scale
        x = x.reshape(57, 1).astype(np.float32)
        x = self._conv1d_same(x, self.w_conv1, self.b_conv1)
        x = self._batchnorm(x, self.gamma_bn1, self.beta_bn1, self.mean_bn1, self.var_bn1)
        x = np.maximum(x, 0)
        x = self._maxpool1d(x, 2)
        x = self._conv1d_same(x, self.w_conv2, self.b_conv2)
        x = self._batchnorm(x, self.gamma_bn2, self.beta_bn2, self.mean_bn2, self.var_bn2)
        x = np.maximum(x, 0)
        x = self._maxpool1d(x, 2)
        flat = x.flatten()
        feat = np.maximum(flat @ self.w_dense + self.b_dense, 0)
        bias_hat = float((feat @ self.w_bias + self.b_bias)[0])
        if self.has_cls and self.w_cls is not None:
            probs = self._softmax(feat @ self.w_cls + self.b_cls)
            return bias_hat, probs
        return bias_hat, None


def compute_gdop(pos: np.ndarray, anchor_keys, anchors) -> float:
    """
    GDOP = sqrt(trace((H^T H)^{-1}))
    H: ma trận unit-direction từ pos đến từng anchor, shape (n, 2).
    """
    rows = []
    for aid in anchor_keys:
        pa = anchors[aid]
        diff = pos - pa
        d = float(np.linalg.norm(diff))
        if d < 1e-4:
            continue
        rows.append(diff / d)

    if len(rows) < 2:
        return 6.0

    H = np.array(rows)
    HtH = H.T @ H
    try:
        inv = np.linalg.inv(HtH + np.eye(2) * 1e-8)
        gdop = float(np.sqrt(np.trace(inv)))
        return min(gdop, 20.0)
    except Exception:
        return 6.0

