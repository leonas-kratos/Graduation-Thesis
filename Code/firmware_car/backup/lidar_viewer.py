#!/usr/bin/env python3
"""Read-only LiDAR/map HTTP view used alongside the terminal controller."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import glob
import json
import os
from pathlib import Path
import socket
import threading
import time

from lidar_core import PathEstimator, ScanAssembler
from occupancy_grid import OccupancyGrid

try:
    import serial
except ImportError:
    serial = None


ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "lidar_view.html"


def select_lidar_port(override=None):
    vehicle = {os.path.realpath(path) for path in glob.glob("/dev/serial/by-id/*1a86*")}
    if override:
        if "1a86" in override.lower() or os.path.realpath(override) in vehicle:
            raise ValueError("Cổng đã chọn là UART xe CH340, không phải LiDAR")
        return os.path.realpath(override)
    candidates = sorted(glob.glob("/dev/serial/by-id/*CP2102*"))
    if not candidates:
        return None
    path = os.path.realpath(candidates[0])
    if path in vehicle:
        raise ValueError("Cổng CP2102 trỏ nhầm vào UART xe CH340")
    return path


def local_ip_address():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))
        address = probe.getsockname()[0]
        return None if address.startswith("127.") else address
    except OSError:
        return None
    finally:
        probe.close()


class ViewerState:
    def __init__(self):
        self.lock = threading.RLock()
        self.decoder = ScanAssembler()
        self.path = PathEstimator()
        self.grid = OccupancyGrid()
        self.scan = []
        self.scan_time = None
        self.last_packet = None
        self.connected = False
        self.error = ""
        self.battery = None
        self.scan_hz = 0.0
        self.point_rate = 0.0
        self._rate_time = time.monotonic()
        self._rate_count = 0

    def feed_lidar(self, data, timestamp=None):
        now = time.monotonic() if timestamp is None else timestamp
        with self.lock:
            completed = self.decoder.feed(data)
            self.connected = True
            self.error = ""
            self.last_packet = now
            if not completed:
                return
            self.scan = completed
            self.scan_time = now
            self.scan_hz = self.decoder.scan_hz
            snapshot = self.path.snapshot(now)
            self.grid.integrate_scan(snapshot["pose"], completed)
            self._rate_count += len(completed)
            elapsed = now - self._rate_time
            if elapsed >= 1.0:
                self.point_rate = self._rate_count / elapsed
                self._rate_count = 0
                self._rate_time = now

    def feed_vehicle(self, event):
        with self.lock:
            self.path.update(event)
            if event.get("battery") is not None:
                self.battery = event["battery"]

    def set_disconnected(self, error=""):
        with self.lock:
            self.connected = False
            self.error = str(error)
            self.decoder.reset()

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            scan_age = None if self.scan_time is None else max(0.0, now - self.scan_time)
            live = self.connected and scan_age is not None and scan_age <= .5
            path = self.path.snapshot(now)
            return {
                "scan": self.scan if live else [],
                "scan_age": scan_age,
                "live": live,
                "status": "connected" if self.connected else "disconnected",
                "error": self.error,
                "scan_hz": self.scan_hz,
                "point_rate": self.point_rate,
                "battery": self.battery,
                "pose": path["pose"],
                "path": path["path"],
                "stale": path["stale"],
                "map": self.grid.ros_data(),
            }


class LidarViewer:
    def __init__(self, lidar_port=None, view_port=8765, state=None):
        self.lidar_port = lidar_port
        self.view_port = view_port
        self.state = state or ViewerState()
        self.httpd = None
        self.http_thread = None
        self.lidar_thread = None
        self.stop_event = threading.Event()
        self.url = None
        self.lan_url = None

    def feed_vehicle(self, event):
        self.state.feed_vehicle(event)

    def make_server(self, host="0.0.0.0"):
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = PAGE.read_bytes()
                    content_type = "text/html; charset=utf-8"
                elif self.path == "/api/state":
                    body = json.dumps(state.snapshot(), allow_nan=False).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _format, *_args):
                return

        return ThreadingHTTPServer((host, self.view_port), Handler)

    def _read_lidar(self):
        port = self.lidar_port or select_lidar_port()
        link = None
        next_open = 0.0
        while not self.stop_event.is_set():
            if serial is None:
                self.state.set_disconnected("cần cài pyserial")
                return
            if link is None:
                now = time.monotonic()
                if now < next_open:
                    self.stop_event.wait(min(.2, next_open - now))
                    continue
                next_open = now + 1.0
                if port is None:
                    port = select_lidar_port()
                if not port:
                    self.state.set_disconnected("không tìm thấy LiDAR CP2102")
                    continue
                try:
                    link = serial.Serial(port, baudrate=115200, timeout=0, exclusive=True)
                    self.state.decoder.reset()
                except (OSError, serial.SerialException) as error:
                    self.state.set_disconnected(error)
                    continue
            try:
                data = link.read(max(1, min(link.in_waiting, 4096)))
                if data:
                    self.state.feed_lidar(data)
                else:
                    self.stop_event.wait(.005)
            except (OSError, serial.SerialException) as error:
                self.state.set_disconnected(error)
                link.close()
                link = None
        if link is not None:
            link.close()

    def start(self):
        if not PAGE.is_file():
            raise RuntimeError("Không tìm thấy lidar_view.html")
        try:
            self.httpd = self.make_server()
        except OSError as error:
            raise RuntimeError(f"Không mở được cổng xem LiDAR {self.view_port}: {error}") from error
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        address = local_ip_address()
        self.lan_url = f"http://{address}:{port}" if address else None
        self.http_thread = threading.Thread(target=self.httpd.serve_forever,
                                            name="lidar-http", daemon=True)
        self.lidar_thread = threading.Thread(target=self._read_lidar,
                                             name="lidar-serial", daemon=True)
        self.http_thread.start()
        self.lidar_thread.start()

    def stop(self):
        self.stop_event.set()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        for thread in (self.lidar_thread, self.http_thread):
            if thread is not None:
                thread.join(timeout=2)
