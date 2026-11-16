#!/usr/bin/env python3
"""Điều khiển phím mũi tên qua UART của firmware gialong; bánh đảo cực và tốc độ ×3."""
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


@dataclass(frozen=True)
class VehicleState:
    sequence: int
    mode: int
    fault: int
    left: float
    right: float
    imu_ready: int
    uptime: int
    encoder_port: int


def parse_state(line):
    fields = line.strip().split(",")
    if len(fields) != 11 or fields[:3] != ["$STATE", "BING_SERIAL", "1"]:
        return None
    try:
        state = VehicleState(int(fields[3]), int(fields[4]), int(fields[5]),
            float(fields[6]), float(fields[7]), int(fields[8]), int(fields[9]), int(fields[10]))
    except ValueError:
        return None
    if (not 0 <= state.sequence <= 0xffffffff or not 0 <= state.uptime <= 0xffffffff
        or state.mode not in range(6) or state.fault not in range(3)
        or state.imu_ready not in (0, 1) or state.encoder_port not in (0, 1, 3)
        or not all(math.isfinite(x) and abs(x) <= 1 for x in (state.left, state.right))):
        return None
    return state


def encode_command(command, speed, turn):
    if command not in NAMES or not (.10 <= speed <= .35) or not (.1 <= turn <= 3):
        raise ValueError("Lệnh/tốc độ ngoài giới hạn")
    if command == 0:
        return b"CMD,STOP\n"
    linear = {1: speed, 2: -speed}.get(command, 0)
    angular = {3: turn, 4: -turn}.get(command, 0)
    return f"CMD,VEL,{linear:.3f},{angular:.3f}\n".encode("ascii")


def telemetry_event(state, measured, timestamp):
    yaw = math.radians(measured[2]) if state.imu_ready and measured else None
    return {"timestamp": timestamp, "left": state.left, "right": state.right,
            "fault": state.fault, "imu_ready": bool(state.imu_ready), "yaw": yaw,
            "battery": measured[3] if measured else None}



class SerialVehicle:
    def __init__(self, port, baud=1500000):
        if serial is None:
            raise RuntimeError("Cần pyserial: python3 -m pip install pyserial")
        self.port = port
        self.link = serial.Serial(port=None, baudrate=baud, timeout=.01,
                                  write_timeout=.1, exclusive=True)
        self.link.dtr = False
        self.link.rts = False
        self.link.port = port
        self.link.open()
        self.state = None
        self.validated = False
        self.last_rx = 0
        self.measured = None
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
                    elif line.startswith("$TEL,"):
                        try:
                            values = tuple(float(x) for x in line.split(",")[1:])
                            if len(values) == 4 and all(math.isfinite(x) for x in values):
                                self.measured = values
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

    def send(self, command, speed=.12, turn=1.2):
        if not self.validated:
            raise RuntimeError("Chưa nhận diện firmware xe; không gửi dữ liệu vào cổng này")
        if command and time.monotonic() - self.last_rx > .5:
            raise RuntimeError("Mất phản hồi của xe; dừng điều khiển")
        data = encode_command(command, speed, turn)
        if self.link.write(data) != len(data):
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
    ports = sorted(glob.glob("/dev/serial/by-id/*"))
    ports += sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return list(dict.fromkeys(os.path.realpath(port) for port in ports))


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
    parser.add_argument("--speed", type=float, default=.12, help="Vận tốc lệnh gốc (0.10–0.35 m/s); firmware nhân tốc độ bánh ×3, có giới hạn driver")
    parser.add_argument("--turn", type=float, default=1.3, help="Lệnh xoay (0.1–3 rad/s)")
    parser.add_argument("--check", action="store_true", help="Chỉ nhận diện xe và kiểm tra dừng")
    args = parser.parse_args(argv)
    try:
        encode_command(0, args.speed, args.turn)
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
                  f"encoder trái: {vehicle.state.encoder_port or 'chưa có xung'}.")
            return 0
        print("↑ Tiến  ↓ Lùi  ← Xoay trái  → Xoay phải | Space: Dừng | Q/Ctrl+C: Thoát")
        print(f"Giữ phím để chạy; thả phím dừng sau 0,65 s. Lệnh tiến/lùi gốc: {args.speed:.2f} m/s; tốc độ bánh ×3 trong firmware.")
        settings = termios.tcgetattr(sys.stdin.fileno())
        tty.setraw(sys.stdin.fileno())
        keys, lease = KeyDecoder(), KeyLease()
        next_send = 0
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
            if event_sink and state and state.uptime != last_published_uptime:
                event_sink(telemetry_event(state, vehicle.measured, now))
                last_published_uptime = state.uptime
            if now - vehicle.last_rx > .5:
                raise RuntimeError("Mất phản hồi của xe; gửi dừng và thoát")
            for command in commands:
                action = NAMES[command]
                battery = f"{vehicle.measured[3]:.2f} V" if vehicle.measured else "-- V"
                print(f"{action:<12} | Pin {battery}\r", flush=True)
            if now >= next_send:
                vehicle.send(lease.command(now), args.speed, args.turn)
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
