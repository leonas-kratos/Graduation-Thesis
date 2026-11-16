#!/usr/bin/env python3
"""Arrow-key control over ST-Link; Python standard library only, no ROS."""
import argparse
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import time
import tty

MAGIC = 0x54454C32
NAMES = {0: "DỪNG", 1: "TIẾN", 2: "LÙI", 3: "XOAY TRÁI", 4: "XOAY PHẢI"}
ROOT = Path(__file__).resolve().parent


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
                    commands.append({65: 1, 66: 2, 67: 4, 68: 3}.get(self.pending[2], 0))
                    self.pending = self.pending[3:]
                    continue
                commands.append(0)
                self.pending = self.pending[1:]
                continue
            char = self.pending[0]
            self.pending = self.pending[1:]
            commands.append(-1 if char in (3, ord("q"), ord("Q")) else 0)
        return commands


class KeyLease:
    def __init__(self):
        self.current = 0
        self.expires = 0

    def update(self, command, now):
        self.current = command
        self.expires = now + .650

    def command(self, now):
        return self.current if now < self.expires else 0


class TclConnection:
    def __init__(self, sock):
        self.sock = sock
        self.sock.settimeout(.5)
        self.pending = b""

    def execute(self, command):
        self.sock.sendall(command.encode("ascii") + b"\x1a")
        while b"\x1a" not in self.pending:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("OpenOCD đã ngắt kết nối")
            self.pending += chunk
            if len(self.pending) > 65536:
                raise ConnectionError("Phản hồi OpenOCD quá dài")
        response, self.pending = self.pending.split(b"\x1a", 1)
        return response.decode("ascii").strip()


class Mailbox:
    def __init__(self, connection, address):
        self.connection = connection
        self.address = address
        self.sequence = 0
        self.validated = False

    def read(self):
        response = self.connection.execute(f"read_memory {self.address:#x} 32 10")
        try:
            words = [int(word, 0) for word in response.split()]
        except ValueError as error:
            self.validated = False
            raise RuntimeError(f"Không đọc được STM32: {response}") from error
        if len(words) != 10 or words[0] != MAGIC:
            self.validated = False
            raise RuntimeError("Xe chưa có đúng firmware ST-Link. Chạy make terminal-swd-flash.")
        return words

    def validate(self):
        words = self.read()
        self.sequence = words[1] >> 8
        self.validated = True
        return words

    def send(self, command):
        if not self.validated:
            raise RuntimeError("Chưa xác nhận firmware; không được ghi lệnh vào RAM")
        if command not in NAMES:
            raise ValueError("Lệnh điều khiển không hợp lệ")
        self.sequence = (self.sequence + 1) & 0xFFFFFF
        # One aligned 32-bit write prevents command/sequence generations mixing.
        input_word = (self.sequence << 8) | command
        response = self.connection.execute(
            f"mww {self.address + 4:#x} {input_word}")
        if response:
            raise RuntimeError(f"Không gửi được lệnh: {response}")


def mailbox_address(nm_output):
    for line in nm_output.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == "g_terminal_mailbox":
            address = int(parts[0], 16)
            if 0x20000000 <= address <= 0x20020000 - 40 and address % 4 == 0:
                return address
    raise RuntimeError("ELF không chứa mailbox ST-Link hợp lệ. Chạy make terminal-swd-build.")


class OpenOcd:
    def __init__(self, port):
        self.port = port
        self.process = None
        self.sock = None
        self.log = tempfile.TemporaryFile(mode="w+b")

    def start(self):
        # Refuse an occupied port rather than sharing someone else's debugger.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", self.port))
        self.process = subprocess.Popen([
            "openocd", "-c", "bindto 127.0.0.1",
            "-c", f"tcl_port {self.port}", "-c", "gdb_port disabled",
            "-c", "telnet_port disabled", "-f", "interface/stlink.cfg",
            "-f", "target/stm32f4x.cfg", "-c", "adapter speed 1800", "-c", "init",
        ], stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.log.seek(0)
                detail = self.log.read().decode(errors="replace")[-1800:]
                raise RuntimeError(f"Không mở được ST-Link:\n{detail}")
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=.2)
                return TclConnection(self.sock)
            except OSError:
                time.sleep(.05)
        raise RuntimeError("OpenOCD không sẵn sàng sau 5 giây")

    def close(self):
        if self.sock:
            self.sock.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        self.log.close()


def stop_on_signal(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elf", type=Path, default=ROOT / "build/terminal/micro_ros_firmware.elf")
    parser.add_argument("--tcl-port", type=int, default=6767)
    parser.add_argument("--check", action="store_true", help="Kiểm tra kết nối và lệnh dừng; không chạy xe")
    args = parser.parse_args()
    if not args.check and not sys.stdin.isatty():
        parser.error("Hãy chạy trong terminal tương tác (SSH: ssh -t).")
    if not args.elf.is_file():
        parser.error(f"Chưa có {args.elf}. Chạy make terminal-swd-build.")
    if not 1024 <= args.tcl_port <= 65535:
        parser.error("Cổng TCL phải từ 1024 đến 65535")
    bridge = OpenOcd(args.tcl_port)
    box = None
    settings = None
    result = 0
    signal.signal(signal.SIGTERM, stop_on_signal)
    try:
        symbols = subprocess.check_output(["arm-none-eabi-nm", str(args.elf)], text=True, timeout=5)
        address = mailbox_address(symbols)
        connection = bridge.start()
        box = Mailbox(connection, address)
        words = box.validate()
        deadline = time.monotonic() + 7
        while not words[3]:
            if time.monotonic() >= deadline:
                raise RuntimeError("STM32 chưa sẵn sàng sau 7 giây")
            time.sleep(.1)
            words = box.validate()
        box.send(0)
        time.sleep(.05)
        words = box.read()
        if words[4] != box.sequence or words[5] != 0 or words[7:9] != [0, 0]:
            raise RuntimeError("STM32 chưa xác nhận lệnh dừng; không mở điều khiển")
        if args.check:
            print("ST-Link OK; firmware terminal sẵn sàng; STM32 đã xác nhận DỪNG.")
            return 0
        print("↑ Tiến  ↓ Lùi  ← Xoay trái  → Xoay phải | Space: Dừng | Q/Ctrl+C: Thoát")
        print("Giữ phím để chạy. Thả phím: dừng sau khoảng 0,65 s. Tốc độ bánh: 0,12 m/s.")
        settings = termios.tcgetattr(sys.stdin.fileno())
        tty.setraw(sys.stdin.fileno())
        decoder, lease = KeyDecoder(), KeyLease()
        last_status = -1
        next_send = 0
        while True:
            readable, _, _ = select.select([sys.stdin], [], [], .02)
            if readable:
                data = os.read(sys.stdin.fileno(), 1024)
                if not data:
                    break
                commands = decoder.feed(data)
                if -1 in commands:
                    break
                for command in commands:
                    lease.update(command, time.monotonic())
                if commands:
                    next_send = 0  # Space/changed direction is sent immediately.
            now = time.monotonic()
            if now >= next_send:
                box.send(lease.command(now))
                words = box.read()
                # If the board reset, do not restart motion using old key events.
                if words[3] != 1:
                    raise RuntimeError("STM32 đã khởi động lại; thoát để giữ xe dừng")
                status = words[5]
                if status != last_status:
                    print(f"\r{NAMES.get(status, 'DỪNG')}                    ", end="", flush=True)
                    last_status = status
                next_send = time.monotonic() + .05
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"\r\nLỗi: {error}", file=sys.stderr)
        result = 1
    finally:
        if box:
            try:
                box.send(0)
            except (OSError, RuntimeError):
                pass  # Independent firmware timeout also stops a lost connection.
        if settings is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, settings)
        bridge.close()
        if settings is not None:
            print("\nĐã gửi lệnh dừng và thoát điều khiển.")
    return result


if __name__ == "__main__":
    sys.exit(main())
