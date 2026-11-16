#!/usr/bin/env python3
"""Read-only LiDAR/map HTTP view used alongside the terminal controller."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from bisect import bisect_right
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlsplit

from lidar_core import PathEstimator, ScanAssembler
from lidar_scan_match import ScanMatcher
from mapping_worker import LatestFrameWorker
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
        return override
    candidates = sorted(glob.glob("/dev/serial/by-id/*CP2102*"))
    if not candidates:
        if os.path.exists("/dev/ydlidar") and os.path.realpath("/dev/ydlidar") not in vehicle:
            return "/dev/ydlidar"
        return None
    path = candidates[0]
    if os.path.realpath(path) in vehicle:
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


MAX_LIDAR_RANGE = float(os.environ.get("AGV_LIDAR_MAX_RANGE", "8.0"))


def filter_scan_points(points, phases=None, max_range=None):
    """Filter out non-finite returns, out-of-range rays, and isolated far spikes (noise)."""
    if not points:
        return ([], []) if phases is not None else []

    if max_range is None:
        max_range = MAX_LIDAR_RANGE

    has_phases = phases is not None and len(phases) == len(points)

    # 1. Range bounds and finite check
    valid_indices = []
    for idx, (angle_deg, dist) in enumerate(points):
        if math.isfinite(angle_deg) and math.isfinite(dist) and 0.08 <= dist <= max_range:
            valid_indices.append(idx)

    # Do not apply speckle filter to short / synthetic test scans (< 20 points)
    if len(valid_indices) < 20:
        kept = [points[i] for i in valid_indices]
        if phases is not None:
            kept_phases = [phases[i] for i in valid_indices] if has_phases else None
            return kept, kept_phases
        return kept

    # Sort indices by normalized angle [0, 360) for neighborhood inspection
    sorted_indices = sorted(valid_indices, key=lambda i: points[i][0] % 360.0)
    m = len(sorted_indices)

    # 2. Speckle / Outward Spike Filter:
    # Real walls/objects have multiple neighboring rays at similar distance.
    # Outward noise spikes are isolated rays that shoot far beyond surrounding points.
    kept_set = set()
    for pos, idx in enumerate(sorted_indices):
        angle, dist = points[idx]
        angle = angle % 360.0

        # Points close to the robot (< 1.2m) are always kept to protect close obstacles
        if dist < 1.2:
            kept_set.add(idx)
            continue

        close_neighbors = 0
        min_surrounding_dist = dist
        neighbor_count = 0

        # Check up to 3 neighbors on left and right in angular sequence
        for step in (-3, -2, -1, 1, 2, 3):
            n_idx = sorted_indices[(pos + step) % m]
            n_angle, n_dist = points[n_idx]
            n_angle = n_angle % 360.0

            ang_diff = abs(angle - n_angle)
            if ang_diff > 180.0:
                ang_diff = 360.0 - ang_diff

            if ang_diff <= 3.0:
                neighbor_count += 1
                min_surrounding_dist = min(min_surrounding_dist, n_dist)
                tol = max(0.20, 0.08 * dist)
                if abs(dist - n_dist) <= tol:
                    close_neighbors += 1

        # Check if this point is an outward noise spike:
        # - 0 close neighbors within +/- 3 deg, and shooting > 0.4m farther than surroundings (or isolated at > 2.5m)
        # - or 1 close neighbor (2-point spike) while shooting > 0.8m farther than surroundings at dist > 3m
        is_spike = False
        if close_neighbors == 0:
            if dist > min_surrounding_dist + 0.4 or neighbor_count == 0 or dist > 2.5:
                is_spike = True
        elif close_neighbors == 1 and dist > 3.0:
            if dist > min_surrounding_dist + 0.8:
                is_spike = True

        if not is_spike:
            kept_set.add(idx)

    final_points = [points[i] for i in valid_indices if i in kept_set]
    if phases is not None:
        final_phases = [phases[i] for i in valid_indices if i in kept_set] if has_phases else None
        return final_points, final_phases
    return final_points


class ViewerState:
    def __init__(self):
        self.lock = threading.RLock()
        self.map_lock = threading.RLock()
        self.decoder = ScanAssembler()
        self.path = PathEstimator()
        self.pose_history = []
        self.vehicle_stationary = True
        self.grid = OccupancyGrid(auto_expand=True)
        self.map_has_landmarks = False
        self.unmatched_frames = 0
        self.last_recovery_time = -math.inf
        self.scan_matcher = ScanMatcher()
        self.previous_scan = None
        self.previous_odom_pose = None
        self.map_pose = None
        self.reference_map_pose = None
        self.mapped_scan = []
        self.scan_world = []
        self.mapped_scan_time = None
        self.scan_frame = 0
        self.map_path = [(0.0, 0.0)]
        self.path_bounds = {"min_x": -6.0, "max_x": 6.0, "min_y": -6.0, "max_y": 6.0}
        self.mapping_status = "stationary"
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

    def feed_lidar(self, data, timestamp=None, mapping_sink=None):
        now = time.monotonic() if timestamp is None else timestamp
        with self.lock:
            completed = self.decoder.feed(data, timestamp=now)
            self.connected = True
            self.error = ""
            self.last_packet = now
            if not completed:
                return
            sample_phases = self.decoder.completed_phases[:]
            filtered_scan, filtered_phases = filter_scan_points(completed, sample_phases)
            self.scan = filtered_scan
            self.scan_time = now
            self.scan_hz = self.decoder.scan_hz
            scan_hz = self.scan_hz
            scan_end = self.decoder.completed_time
            scan_end = now if scan_end is None else scan_end
            sample_phases = filtered_phases if filtered_phases is not None else sample_phases
            scan_duration = self.decoder.completed_duration
            path_snapshot = self.path.snapshot(now)
            odom_pose = path_snapshot["pose"]
            stale_vehicle = path_snapshot["stale"] and bool(self.pose_history)
            pose_history = self.pose_history[:]
            vehicle_stationary = self.vehicle_stationary
            if pose_history:
                odom_pose = self._pose_at(pose_history, scan_end)
        frame = (filtered_scan, now, scan_hz, scan_end, sample_phases, scan_duration,
                 odom_pose, stale_vehicle, pose_history, vehicle_stationary)
        if mapping_sink is not None:
            mapping_sink((self, frame))
        else:
            self._map_scan(*frame)

    def _map_scan(self, completed, now, scan_hz, scan_end, sample_phases,
                  scan_duration, odom_pose, stale_vehicle, pose_history, vehicle_stationary):
        with self.map_lock:
            previous_scan = self.previous_scan
            previous_odom = dict(self.previous_odom_pose) if self.previous_odom_pose else None
            previous_map_pose = dict(self.reference_map_pose) if self.reference_map_pose else None

        if stale_vehicle:
            with self.map_lock:
                self.mapping_status = "stale"
            return

        mapping_scan = self._deskew_scan(completed, scan_end, scan_hz, odom_pose,
                                         pose_history, sample_phases, scan_duration)
        accept_map = True

        # Scan matching is CPU-heavy. Run it outside the shared state lock so
        # the terminal's vehicle telemetry callback can never wait for it.
        if previous_map_pose is None:
            map_pose = dict(odom_pose)
            map_path_point = (odom_pose["x"], odom_pose["y"])
            mapping_status = "odometry"
        else:
            previous_odom = previous_odom or odom_pose
            previous_yaw = previous_map_pose["yaw"]
            dx_world = odom_pose["x"] - previous_odom["x"]
            dy_world = odom_pose["y"] - previous_odom["y"]
            cosine, sine = math.cos(previous_odom["yaw"]), math.sin(previous_odom["yaw"])
            prior = (cosine * dx_world + sine * dy_world,
                     -sine * dx_world + cosine * dy_world,
                     (odom_pose["yaw"] - previous_odom["yaw"] + math.pi) % math.tau - math.pi)
            if (vehicle_stationary and math.hypot(prior[0], prior[1]) < 0.005
                    and abs(prior[2]) < 0.005):
                # Consecutive scans differ slightly even with a fixed sensor.
                # Never turn that measurement noise into accumulated map motion.
                relative = (0.0, 0.0, 0.0)
                mapping_status = "stationary"
            else:
                relative = prior
                mapping_status = "odometry"
            dx, dy, dyaw = relative
            cosine, sine = math.cos(previous_yaw), math.sin(previous_yaw)
            map_pose = {"x": previous_map_pose["x"] + cosine * dx - sine * dy,
                        "y": previous_map_pose["y"] + sine * dx + cosine * dy,
                        "yaw": previous_yaw + dyaw}
            if (not vehicle_stationary or math.hypot(prior[0], prior[1]) >= .005
                    or abs(prior[2]) >= .005):
                landmarks = self.grid.reference_points(map_pose)
                self.map_has_landmarks = self.map_has_landmarks or len(landmarks) >= 30
                aligned = self.scan_matcher.match_map(landmarks, mapping_scan, map_pose)
                recovered = False
                if (aligned is None and self.unmatched_frames >= 3
                        and now - self.last_recovery_time >= 1.0):
                    self.last_recovery_time = now
                    aligned = self.scan_matcher.match_map(
                        landmarks, mapping_scan, map_pose, recovery=True)
                    recovered = aligned is not None
                if aligned is not None:
                    map_pose = aligned
                    mapping_status = "relocalized" if recovered else "aligned"
                elif len(landmarks) < 30 and not self.map_has_landmarks:
                    # Bootstrapping before confirmed landmarks exist: scan-to-scan matching
                    relative = self.scan_matcher.match(previous_scan, mapping_scan, prior)
                    if relative is not None:
                        dx, dy, dyaw = relative
                        map_pose = {"x": previous_map_pose["x"] + cosine * dx - sine * dy,
                                    "y": previous_map_pose["y"] + sine * dx + cosine * dy,
                                    "yaw": previous_yaw + dyaw}
                        mapping_status = "aligned"
                    else:
                        mapping_status = "odometry"
                else:
                    # Landmarks exist in map or map match failed: try scan-to-scan matching
                    relative = self.scan_matcher.match(previous_scan, mapping_scan, prior)
                    if relative is not None:
                        dx, dy, dyaw = relative
                        map_pose = {"x": previous_map_pose["x"] + cosine * dx - sine * dy,
                                    "y": previous_map_pose["y"] + sine * dx + cosine * dy,
                                    "yaw": previous_yaw + dyaw}
                        mapping_status = "aligned"
                    else:
                        accept_map = False
                        mapping_status = "unmatched"
            dx = map_pose["x"] - previous_map_pose["x"]
            dy = map_pose["y"] - previous_map_pose["y"]
            dyaw = (map_pose["yaw"] - previous_yaw + math.pi) % math.tau - math.pi
            append_path = math.hypot(dx, dy) >= 0.005 or abs(dyaw) >= 0.005
            map_path_point = (map_pose["x"], map_pose["y"]) if append_path else None

        # LiDAR and the vehicle arrow share exactly the same origin. Publish
        # deskewed returns, their pose and the grid as one completed frame.
        scan_world = []
        for angle_deg, distance in mapping_scan:
            if not math.isfinite(angle_deg) or not math.isfinite(distance) or not .08 <= distance <= MAX_LIDAR_RANGE:
                continue
            angle = map_pose["yaw"] - math.radians(angle_deg)
            scan_world.append((map_pose["x"] + math.cos(angle) * distance,
                               map_pose["y"] + math.sin(angle) * distance))

        with self.map_lock:
            ray_stride = max(1, math.ceil(len(mapping_scan) / 360))
            if accept_map:
                self.grid.integrate_scan(map_pose, mapping_scan[::ray_stride])
            self.map_pose = map_pose
            self.mapped_scan = mapping_scan
            self.scan_world = scan_world
            self.mapped_scan_time = now
            self.scan_frame += 1
            self.mapping_status = mapping_status
            if accept_map and previous_map_pose is None:
                self.map_path = [map_path_point]
            elif accept_map and map_path_point is not None:
                self.map_path.append(map_path_point)
                self.map_path = self.map_path[-2000:]
            for axis in ("x", "y"):
                self.path_bounds["min_" + axis] = min(self.path_bounds["min_" + axis], math.floor(map_pose[axis] - 1.0))
                self.path_bounds["max_" + axis] = max(self.path_bounds["max_" + axis], math.ceil(map_pose[axis] + 1.0))
            if accept_map:
                self.unmatched_frames = 0
                self.reference_map_pose = dict(map_pose)
                self.previous_odom_pose = dict(odom_pose)
            else:
                self.unmatched_frames += 1
                if self.unmatched_frames >= 5:
                    # Auto-reanchor odometry dead-reckoning to avoid perpetual freeze
                    self.reference_map_pose = dict(map_pose)
                    self.previous_odom_pose = dict(odom_pose)
                    self.unmatched_frames = 0
                    accept_map = True
                    self.grid.integrate_scan(map_pose, mapping_scan[::ray_stride])
            self.previous_scan = mapping_scan
            self._rate_count += len(completed)
            elapsed = now - self._rate_time
            if elapsed >= 1.0:
                self.point_rate = self._rate_count / elapsed
                self._rate_count = 0
                self._rate_time = now

    def feed_vehicle(self, event):
        with self.lock:
            self.path.update(event)
            # Command targets gate activity only; translation still uses the
            # measured wheels. A slow pivot must not discard real IMU yaw.
            self.vehicle_stationary = not self.path.was_moving
            timestamp = event.get("timestamp")
            if timestamp is not None and math.isfinite(timestamp):
                pose = self.path.snapshot(timestamp)["pose"]
                self.pose_history.append((timestamp, pose))
                cutoff = timestamp - 3.0
                while len(self.pose_history) > 2 and self.pose_history[1][0] < cutoff:
                    self.pose_history.pop(0)
            if event.get("battery") is not None:
                self.battery = event["battery"]

    @staticmethod
    def _pose_at(history, timestamp, times=None):
        if not history:
            return None
        if times is None:
            times = [sample[0] for sample in history]
        index = bisect_right(times, timestamp)
        if index == 0:
            return history[0][1]
        if index >= len(history):
            # Telemetry is typically one 50 ms tick behind the newest scan.
            # Continue the last measured velocity/yaw rate briefly rather than
            # clamping every recent beam to an outdated pose. Never extrapolate
            # across stale telemetry or a large gap between measurements.
            if (len(history) < 2 or timestamp - history[-1][0] > .1
                    or history[-1][0] - history[-2][0] > .2):
                return history[-1][1]
            index = len(history) - 1
        t0, before = history[index - 1]
        t1, after = history[index]
        if t1 <= t0:
            return after
        amount = (timestamp - t0) / (t1 - t0)
        yaw_delta = (after["yaw"] - before["yaw"] + math.pi) % math.tau - math.pi
        return {"x": before["x"] + (after["x"] - before["x"]) * amount,
                "y": before["y"] + (after["y"] - before["y"]) * amount,
                "yaw": before["yaw"] + yaw_delta * amount}

    @classmethod
    def _deskew_scan(cls, scan, end_time, scan_hz, end_pose, history,
                     sample_phases=None, scan_duration=None):
        if not scan or (scan_duration is None and scan_hz <= 0) or len(history) < 2:
            return scan
        duration = min(0.3, scan_duration if scan_duration is not None else 1.0 / scan_hz)
        end_cos, end_sin = math.cos(end_pose["yaw"]), math.sin(end_pose["yaw"])
        times = [sample[0] for sample in history]
        corrected = []
        last_index = len(scan) - 1
        for index, (angle_deg, distance) in enumerate(scan):
            if not math.isfinite(angle_deg) or not math.isfinite(distance) or distance <= 0:
                corrected.append((angle_deg, distance))
                continue
            phase = (sample_phases[index] if sample_phases is not None
                     and len(sample_phases) == len(scan) else index / max(1, last_index))
            timestamp = end_time - duration * (1.0 - phase)
            pose = cls._pose_at(history, timestamp, times)
            if pose is None:
                corrected.append((angle_deg, distance))
                continue
            angle = math.radians(angle_deg)
            local_x, local_y = distance * math.cos(angle), -distance * math.sin(angle)
            world_x = pose["x"] + math.cos(pose["yaw"]) * local_x - math.sin(pose["yaw"]) * local_y
            world_y = pose["y"] + math.sin(pose["yaw"]) * local_x + math.cos(pose["yaw"]) * local_y
            rel_x = end_cos * (world_x - end_pose["x"]) + end_sin * (world_y - end_pose["y"])
            rel_y = -end_sin * (world_x - end_pose["x"]) + end_cos * (world_y - end_pose["y"])
            corrected.append((math.degrees(math.atan2(-rel_y, rel_x)) % 360,
                              math.hypot(rel_x, rel_y)))
        return corrected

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
            result = {
                "scan": self.scan if live else [],
                "scan_age": scan_age,
                "live": live,
                "status": "connected" if self.connected else "disconnected",
                "error": self.error,
                "scan_hz": self.scan_hz,
                "point_rate": self.point_rate,
                "battery": self.battery,
                "stale": path["stale"],
                "travel_distance": path["travel_distance"],
            }
        # Neither ray tracing nor full-grid JSON preparation holds the terminal
        # telemetry lock. Pose and grid geometry are sampled together.
        with self.map_lock:
            pose = dict(self.map_pose) if self.map_pose is not None else path["pose"]
            frame_age = None if self.mapped_scan_time is None else max(0.0, now - self.mapped_scan_time)
            scan_live = (result["live"] and frame_age is not None and frame_age <= .5
                         and self.mapping_status != "stale")
            result.update(pose=pose, scan_pose=dict(pose), scan_frame=self.scan_frame,
                          scan_live=scan_live, scan_frame_age=frame_age,
                          scan=self.mapped_scan if scan_live else [],
                          scan_world=self.scan_world if scan_live else [],
                          path=self.map_path[:], path_bounds=dict(self.path_bounds),
                          mapping_status=self.mapping_status, map=self.grid.ros_data())
        return result


class LidarViewer:
    def __init__(self, lidar_port=None, view_port=8765, state=None):
        self.lidar_port = lidar_port
        self.view_port = view_port
        self.state = state or ViewerState()
        self.httpd = None
        self.http_thread = None
        self.lidar_thread = None
        self.stop_event = threading.Event()
        self.mapping_worker = None
        self.url = None
        self.lan_url = None
        self.view_revision = hashlib.sha256(
            Path(__file__).read_bytes() + PAGE.read_bytes()
            + (ROOT / "occupancy_grid.py").read_bytes()).hexdigest()[:12]

    def feed_vehicle(self, event):
        self.state.feed_vehicle(event)

    def make_server(self, host="0.0.0.0"):
        state = self.state
        revision = self.view_revision

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                route = urlsplit(self.path).path
                if route in ("/", "/index.html"):
                    body = PAGE.read_bytes().replace(b"__VIEW_REVISION__", revision.encode("ascii"))
                    content_type = "text/html; charset=utf-8"
                elif route == "/api/state":
                    snapshot = state.snapshot()
                    snapshot["view_revision"] = revision
                    body = json.dumps(snapshot, allow_nan=False).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _format, *_args):
                return

        return ThreadingHTTPServer((host, self.view_port), Handler)

    def _read_lidar(self):
        self.mapping_worker = LatestFrameWorker(self._consume_frame)
        self.mapping_worker.start()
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
                    # Mapping may leave bytes buffered while scan matching
                    # runs. Date this chunk by wire arrival, not processing.
                    received_time = time.monotonic() - link.in_waiting * 10 / 115200
                    self.state.feed_lidar(data, timestamp=received_time,
                                          mapping_sink=self.mapping_worker.submit)
                else:
                    self.stop_event.wait(.005)
            except (OSError, serial.SerialException) as error:
                self.state.set_disconnected(error)
                link.close()
                link = None
        if link is not None:
            link.close()

    def _consume_frame(self, item):
        state, frame = item
        try:
            state._map_scan(*frame)
        except Exception as error:
            with state.map_lock:
                state.mapping_status = 'error'
            with state.lock:
                state.error = 'mapping: ' + str(error)
            print('Mapping worker error:', repr(error), flush=True)

    def start(self):
        if not PAGE.is_file():
            raise RuntimeError("Không tìm thấy lidar_view.html")
        try:
            self.httpd = self.make_server()
        except OSError as error:
            raise RuntimeError(f"Không mở được cổng xem LiDAR {self.view_port}: {error}") from error
        port = self.httpd.server_address[1]
        query = f"/?v={self.view_revision}&session={time.time_ns()}"
        self.url = f"http://127.0.0.1:{port}{query}"
        address = local_ip_address()
        self.lan_url = f"http://{address}:{port}{query}" if address else None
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
        if self.mapping_worker is not None:
            self.mapping_worker.stop()
