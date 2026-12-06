#!/usr/bin/env python3
"""Điều khiển phím mũi tên qua UART của firmware gialong."""
import argparse
from dataclasses import dataclass
import glob
import math
import os
import select
import signal
import sys
import termios
import time
import tty
try:
    import serial
except ImportError:
    serial = None
from terminal_teleop import KeyDecoder, KeyLease, NAMES, stop_on_signal

WHEEL_BASE = 0.175
WHEEL_RADIUS = 0.034
MOTOR_MIN_RPM = 4.0
TURN_TARGET_RPM = 15.0
DEFAULT_DRIVE_SPEED = 0.146
MIN_TURN_RATE = (2.0 * WHEEL_RADIUS * TURN_TARGET_RPM * 2.0 * math.pi / 60.0) / WHEEL_BASE


@dataclass(frozen=True)
class VehicleState:
    sequence: int
    mode: int
    fault: int
    left: float
    right: float
    imu_ready: int
    uptime: int
    encoder_mask: int


def parse_state(line):
    fields = line.strip().split(",")
    if len(fields) != 11 or fields[:2] != ["$STATE", "BING_SERIAL"] or fields[2] not in ("1", "2"):
        return None
    try:
        encoder_mask = int(fields[10])
        if fields[2] == "1":
            # Legacy protocol reported a single encoder port/status, not a mask.
            if encoder_mask not in (0, 1, 3):
                return None
            # A connector number is not proof that either wheel has pulses.
            encoder_mask = 0
        state = VehicleState(int(fields[3]), int(fields[4]), int(fields[5]),
            float(fields[6]), float(fields[7]), int(fields[8]), int(fields[9]), encoder_mask)
    except ValueError:
        return None
    if (not 0 <= state.sequence <= 0xffffffff or not 0 <= state.uptime <= 0xffffffff
        or state.mode not in range(6) or state.fault not in range(3)
        or state.imu_ready not in (0, 1) or state.encoder_mask not in range(4)
        or not all(math.isfinite(x) and abs(x) <= 1 for x in (state.left, state.right))):
        return None
    return state


def encode_command(command, speed):
    if command not in NAMES or not (.10 <= speed <= .36):
        raise ValueError("Lệnh/tốc độ ngoài giới hạn")
    if command == 0:
        return b"CMD,STOP\n"
    linear = {1: speed, 2: -speed}.get(command, 0)
    # Standard vehicle commands; firmware handles the mounted motor polarity.
    turn_rate = MIN_TURN_RATE
    angular = {3: turn_rate, 4: -turn_rate}.get(command, 0)
    return f"CMD,VEL,{linear:.3f},{angular:.3f}\n".encode("ascii")


def telemetry_event(state, measured, timestamp):
    yaw = math.radians(normalize_yaw_degrees(measured[2])) if state.imu_ready and measured else None
    # STATE carries controller targets; only TEL carries encoder observations.
    return {"timestamp": timestamp, "left": measured[0] if measured else 0.0,
            "right": measured[1] if measured else 0.0,
            "target_left": state.left, "target_right": state.right,
            "measured": measured is not None, "encoder_mask": state.encoder_mask,
            "uptime_ms": state.uptime,
            "fault": state.fault, "imu_ready": bool(state.imu_ready), "yaw": yaw,
            "battery": measured[3] if measured else None}


def normalize_yaw_degrees(yaw):
    return (yaw + 180.0) % 360.0 - 180.0


def format_encoder_log(vehicle):
    measured = vehicle.measured
    if measured:
        left, right = f"{measured[0]:+.3f} m/s", f"{measured[1]:+.3f} m/s"
    else:
        left, right = "-- m/s", "-- m/s"
    left_seen = "đã có xung" if vehicle.encoder_seen_mask & 1 else "chưa thấy xung"
    right_seen = "đã có xung" if vehicle.encoder_seen_mask & 2 else "chưa thấy xung"
    counts = getattr(vehicle, "encoder_counts", None)
    if counts:
        connector = {0: "chưa chọn", 1: "J7 PA0/PA1", 2: "J8 PA6/PA7", 3: "J9 PB6/PB7"}[counts[2]]
        left += f" | Δxung={counts[0]:+d} | cổng={connector}"
        right += f" | Δxung={counts[1]:+d}"
    return (f"[ENCODER] trái={left} ({left_seen}) | "
            f"phải={right} ({right_seen})")


def format_imu_log(vehicle):
    state = vehicle.state
    measured = vehicle.measured
    if state.imu_ready and measured:
        value = f"sẵn sàng | yaw={normalize_yaw_degrees(measured[2]):+.1f}°"
    elif state.imu_ready:
        value = "sẵn sàng | đang chờ dữ liệu góc"
    else:
        value = "chưa sẵn sàng"
    return f"[IMU] {value}"


def format_battery_log(vehicle):
    measured = getattr(vehicle, "measured", None)
    if measured and len(measured) >= 4 and math.isfinite(measured[3]):
        v = measured[3]
        if v >= 9.0:
            percent = max(0, min(100, int(round((v - 11.2) / (12.6 - 11.2) * 100))))
            status = " (pin yếu, cần sạc!)" if v < 11.2 else ""
            return f"[PIN] {v:.2f} V ({percent}%){status}"
        return f"[PIN] {v:.2f} V"
    return "[PIN] -- V (chưa có dữ liệu)"



class SerialVehicle:
    def __init__(self, port, baud=1500000):
        if serial is None:
            raise RuntimeError("Cần pyserial: python3 -m pip install pyserial")
        self.port = port
        self.link = serial.Serial(port=None, baudrate=baud, timeout=.01,
                                  write_timeout=.25, exclusive=True)
        self.link.dtr = False
        self.link.rts = False
        self.link.port = port
        self.link.open()
        self.state = None
        self.validated = False
        self.last_rx = 0
        self.measured = None
        self.measured_uptime = None
        self.encoder_seen_mask = 0
        self.encoder_counts = None
        self.pending = bytearray()
        self.dropping = False

    def poll(self):
        data = self.link.read(min(4096, max(1, self.link.in_waiting)))
        for byte in data:
            if byte in (10, 13):
                if self.pending and not self.dropping:
                    line = self.pending.decode("ascii", errors="replace")
                    state = parse_state(line)
                    if state:
                        if self.state and ((state.uptime - self.state.uptime) & 0xffffffff) > 0x80000000:
                            raise RuntimeError("Xe đã reset; thoát và chờ lệnh phím mới")
                        self.state = state
                        self.validated = True
                        self.last_rx = time.monotonic()
                        self.encoder_seen_mask |= state.encoder_mask
                    elif line.startswith("$TEL,"):
                        try:
                            values = tuple(float(x) for x in line.split(",")[1:])
                            if (len(values) == 4 and all(math.isfinite(x) for x in values)
                                and all(abs(x) <= 1.0 for x in values[:2])):
                                self.measured = values
                                self.measured_uptime = self.state.uptime if self.state else None
                                if abs(values[0]) > .001:
                                    self.encoder_seen_mask |= 0x1
                                if abs(values[1]) > .001:
                                    self.encoder_seen_mask |= 0x2
                        except ValueError:
                            pass
                    elif line.startswith("$ENC,"):
                        try:
                            values = tuple(int(x) for x in line.split(",")[1:])
                            if (len(values) == 3 and values[2] in (0, 1, 2, 3)
                                and all(abs(x) <= 32768 for x in values[:2])):
                                self.encoder_counts = values
                                if values[0]: self.encoder_seen_mask |= 1
                                if values[1]: self.encoder_seen_mask |= 2
                        except ValueError:
                            pass
                self.pending.clear()
                self.dropping = False
            elif not self.dropping:
                if len(self.pending) < 256:
                    self.pending.append(byte)
                else:
                    self.pending.clear()
                    self.dropping = True
        return self.state

    def send(self, command, speed=DEFAULT_DRIVE_SPEED):
        if not self.validated:
            raise RuntimeError("Chưa nhận diện firmware xe; không gửi dữ liệu vào cổng này")
        if command and time.monotonic() - self.last_rx > .5:
            raise RuntimeError("Mất phản hồi của xe; dừng điều khiển")
        data = encode_command(command, speed)
        try:
            written = self.link.write(data)
        except serial.SerialTimeoutException as error:
            raise RuntimeError("UART ghi lệnh quá 250 ms; kiểm tra cáp/adapter xe") from error
        if written != len(data):
            raise RuntimeError("Không gửi trọn lệnh tới xe")

    def stop_and_confirm(self, timeout=1):
        previous = self.state.sequence if self.state else None
        self.send(0)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.poll()
            if (state and state.sequence != previous and state.mode == 0
                and state.left == 0 and state.right == 0):
                return state
        raise RuntimeError("Xe chưa xác nhận lệnh dừng")

    def close(self):
        self.link.close()


def serial_candidates():
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    # Ưu tiên nhận dạng chip xe CH340 (1a86) hoặc symlink udev cố định
    vehicle_ports = [p for p in by_id if "1a86" in p.lower()]
    if os.path.exists("/dev/stm32"):
        vehicle_ports.append("/dev/stm32")
    # Các cổng by-id khác (bỏ qua LiDAR CP2102 và SEGGER J-Link)
    other_by_id = [p for p in by_id if "1a86" not in p.lower() and "cp2102" not in p.lower() and "segger" not in p.lower()]
    fallback = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))

    candidates = vehicle_ports + other_by_id + fallback
    seen_real = set()
    result = []
    for p in candidates:
        try:
            real = os.path.realpath(p)
            if real not in seen_real:
                seen_real.add(real)
                result.append(p)
        except Exception:
            if p not in result:
                result.append(p)
    return result


def connect_vehicle(port=None, baud=1500000):
    errors = []
    for candidate in ([port] if port else serial_candidates()):
        vehicle = None
        try:
            vehicle = SerialVehicle(candidate, baud)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                vehicle.poll()
                if vehicle.validated:
                    vehicle.stop_and_confirm()
                    return vehicle
            errors.append(f"{candidate}: không có chữ ký firmware xe")
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(f"{candidate}: {error}")
        if vehicle:
            vehicle.close()
    raise RuntimeError("Không tìm thấy xe UART. " + "; ".join(errors) +
                       "\nKiểm tra dây USB–UART và chạy make terminal-flash.")


def main(argv=None, event_sink=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Cổng xe; mặc định tự nhận diện bằng phản hồi firmware")
    parser.add_argument("--baud", type=int, default=1500000)
    parser.add_argument("--speed", type=float, default=DEFAULT_DRIVE_SPEED, help="Vận tốc tiến/lùi (0.10–0.36 m/s; mặc định 0.146 m/s)")
    parser.add_argument("--check", action="store_true", help="Chỉ nhận diện xe và kiểm tra dừng")
    args = parser.parse_args(argv)
    try:
        encode_command(0, args.speed)
        if args.baud <= 0:
            raise ValueError("Baud phải lớn hơn 0")
    except ValueError as error:
        parser.error(str(error))
    if not args.check and not sys.stdin.isatty():
        parser.error("Cần terminal tương tác; qua SSH hãy dùng ssh -t.")
    vehicle, settings = None, None
    result = 0
    stopped = False
    signal.signal(signal.SIGTERM, stop_on_signal)
    try:
        vehicle = connect_vehicle(args.port, args.baud)
        last_published_uptime = None
        print(f"Đã nối xe: {vehicle.port} @ {args.baud} baud; xác nhận DỪNG.")
        if args.check:
            print(f"IMU: {'sẵn sàng' if vehicle.state.imu_ready else 'chưa sẵn sàng'}; "
                  f"pin: {format_battery_log(vehicle).replace('[PIN] ', '')}; "
                  f"encoder trái: {'đã có xung' if vehicle.encoder_seen_mask & 1 else 'chưa thấy xung'}; "
                  f"encoder phải: {'đã có xung' if vehicle.encoder_seen_mask & 2 else 'chưa thấy xung'}.")
            return 0
        print("↑ Tiến  ↓ Lùi  ← Xoay trái  → Xoay phải | Space: Dừng | Q/Ctrl+C: Thoát")
        print(f"Giữ phím để chạy; thả phím dừng sau 0,65 s. Tốc độ tiến/lùi: {args.speed:.2f} m/s.")
        settings = termios.tcgetattr(sys.stdin.fileno())
        tty.setraw(sys.stdin.fileno())
        keys, lease = KeyDecoder(), KeyLease()
        next_send = 0
        next_sensor_log = 0
        while True:
            commands = []
            readable, _, _ = select.select([sys.stdin], [], [], .01)
            if readable:
                data = os.read(sys.stdin.fileno(), 1024)
                if not data:
                    break
                commands = keys.feed(data)
                if -1 in commands:
                    break
                for command in commands:
                    lease.update(command, time.monotonic())
                if commands:
                    next_send = 0
            state = vehicle.poll()
            now = time.monotonic()
            if (event_sink and state and state.uptime != last_published_uptime
                and vehicle.measured_uptime == state.uptime):
                event_sink(telemetry_event(state, vehicle.measured, now))
                last_published_uptime = state.uptime
            if now - vehicle.last_rx > .5:
                raise RuntimeError("Mất phản hồi của xe; gửi dừng và thoát")
            if now >= next_sensor_log:
                print(format_encoder_log(vehicle), end="\r\n", flush=True)
                print(format_imu_log(vehicle), end="\r\n", flush=True)
                print(format_battery_log(vehicle), end="\r\n", flush=True)
                next_sensor_log = now + 1.0
            for command in commands:
                print(f"[ĐIỀU KHIỂN] {NAMES[command]}", end="\r\n", flush=True)
                print(format_encoder_log(vehicle), end="\r\n", flush=True)
                print(format_imu_log(vehicle), end="\r\n", flush=True)
                print(format_battery_log(vehicle), end="\r\n", flush=True)
            if now >= next_send:
                vehicle.send(lease.command(now), args.speed)
                next_send = now + .05
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        print(f"\r\nLỗi: {error}", file=sys.stderr)
        result = 1
    finally:
        if vehicle:
            try:
                vehicle.stop_and_confirm(.3)
                stopped = True
            except (OSError, RuntimeError, ValueError):
                pass
            vehicle.close()
        if settings is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, settings)
            print("\nXe đã xác nhận dừng." if stopped else
                  "\nĐã thoát; firmware tự dừng khi không nhận lệnh trong 0,5 s.")
    return result


if __name__ == "__main__":
    sys.exit(main())
