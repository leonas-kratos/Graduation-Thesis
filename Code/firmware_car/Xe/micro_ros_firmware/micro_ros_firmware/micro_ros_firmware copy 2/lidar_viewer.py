"""Read-only LiDAR/estimated-path dashboard for the terminal controller."""
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import threading
import time

from command_path import CommandPath
from lidar_packets import YdPacketDecoder

try:
    import serial
except ImportError:
    serial = None


def select_lidar_port(override=None):
    vehicle = {os.path.realpath(path) for path in glob.glob("/dev/serial/by-id/*1a86*")}
    if override:
        if "1a86" in override.lower() or os.path.realpath(override) in vehicle:
            raise ValueError("Cổng đã chọn là UART của xe, không phải LiDAR")
        return override
    ports = sorted(glob.glob("/dev/serial/by-id/*CP2102*"))
    return ports[0] if ports else None


class ViewerState:
    def __init__(self):
        self.lock = threading.Lock()
        self.decoder = YdPacketDecoder()
        self.path = CommandPath()
        self.partial = []
        self.scan = []
        self.scan_time = None
        self.last_packet = None
        self.connected = False
        self.error = ""
        self.battery = None
        self.scan_hz = None
        self.point_rate = 0
        self._rate_time = None
        self._rate_count = 0

    def feed_lidar(self, data, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            for packet in self.decoder.feed(data):
                self.connected = True
                self.error = ""
                self.last_packet = now
                self._rate_count += len(packet.points)
                if self._rate_time is None:
                    self._rate_time = now
                elif now - self._rate_time >= 1:
                    self.point_rate = round(self._rate_count / (now - self._rate_time))
                    self._rate_count = 0
                    self._rate_time = now
                if packet.start:
                    if self.partial:
                        self.scan = self.partial[-3000:]
                        self.scan_time = now
                    self.partial = []
                    self.scan_hz = packet.scan_hz
                self.partial.extend(packet.points)
                self.partial = self.partial[-3000:]

    def set_disconnected(self, error=""):
        with self.lock:
            self.connected = False
            self.error = error
            self.partial = []
            self.scan = []
            self.scan_time = None
            self.decoder = YdPacketDecoder()

    def feed_vehicle(self, event):
        with self.lock:
            self.path.update(event["timestamp"], event["left"], event["right"], event["fault"],
                             yaw_rad=event.get("yaw"))
            self.battery = event.get("battery")

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            age = None if self.scan_time is None else max(0, now - self.scan_time)
            live = self.connected and self.last_packet is not None and now - self.last_packet <= 1
            status = "disconnected" if not self.connected else "connected" if live else "stale"
            result = self.path.snapshot(now)
            result.update({"scan": self.scan[:] if live and age is not None and age <= 1 else [],
                           "scan_age": age, "scan_time": self.scan_time, "lidar_status": status,
                           "lidar_error": self.error, "scan_hz": self.scan_hz,
                           "point_rate": self.point_rate if live else 0,
                           "battery": self.battery})
            return result


def make_server(port, state, host="0.0.0.0"):
    page = Path(__file__).with_name("lidar_view.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body, kind = page, "text/html; charset=utf-8"
            elif self.path == "/api/state":
                body = json.dumps(state.snapshot(), allow_nan=False).encode()
                kind = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.send_error(405)

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def run_viewer(lidar_port, view_port, event_queue, ready_pipe):
    try:
        port = select_lidar_port(lidar_port)
        state = ViewerState()
        server = make_server(view_port, state)
    except (OSError, ValueError) as error:
        ready_pipe.send((False, str(error)))
        ready_pipe.close()
        return 1

    def read_lidar():
        if serial is None:
            state.set_disconnected("Thiếu pyserial")
            return
        while True:
            if not port:
                state.set_disconnected("Không tìm thấy CP2102 LiDAR")
                time.sleep(1)
                continue
            try:
                with serial.Serial(port, baudrate=115200, timeout=.2, exclusive=True) as link:
                    while True:
                        data = link.read(max(1, min(link.in_waiting, 4096)))
                        if data:
                            state.feed_lidar(data)
                        elif state.last_packet and time.monotonic() - state.last_packet > 1:
                            with state.lock:
                                state.connected = True
            except (OSError, serial.SerialException) as error:
                state.set_disconnected(str(error))
                time.sleep(1)

    def read_events():
        while True:
            try:
                state.feed_vehicle(event_queue.get())
            except (EOFError, OSError):
                return

    threading.Thread(target=read_lidar, daemon=True).start()
    threading.Thread(target=read_events, daemon=True).start()
    ready_pipe.send((True, server.server_port))
    ready_pipe.close()
    try:
        server.serve_forever(poll_interval=.1)
    finally:
        server.server_close()
    return 0
