"""ROS-independent scan and path conversion helpers for the RViz node."""
import math

from command_path import CommandPath
from lidar_packets import YdPacketDecoder


SCAN_BINS = 3600
SCAN_INCREMENT = math.tau / SCAN_BINS


class ScanAssembler:
    def __init__(self):
        self.decoder = YdPacketDecoder()
        self.started = False
        self.points = []
        self.scan_hz = 0.0

    def feed(self, data):
        completed = None
        for packet in self.decoder.feed(data):
            if packet.scan_hz is not None:
                self.scan_hz = packet.scan_hz
            if packet.start:
                if self.started and self.points:
                    completed = self.points
                self.points = []
                self.started = True
            if self.started:
                self.points.extend(packet.points)
                self.points = self.points[-SCAN_BINS:]
        return completed

    def reset(self):
        self.decoder = YdPacketDecoder()
        self.started = False
        self.points = []
        self.scan_hz = 0.0


def laser_scan_fields(points):
    ranges = [float("nan")] * SCAN_BINS
    for angle_degrees, distance in points:
        if not math.isfinite(angle_degrees) or not math.isfinite(distance) or not .08 <= distance <= 10:
            continue
        index = int(round((angle_degrees % 360) * SCAN_BINS / 360)) % SCAN_BINS
        if math.isnan(ranges[index]) or distance < ranges[index]:
            ranges[index] = distance
    return {"angle_min": 0.0, "angle_max": (SCAN_BINS - 1) * SCAN_INCREMENT,
            "angle_increment": SCAN_INCREMENT, "time_increment": 0.0,
            "scan_time": 0.0, "range_min": .08, "range_max": 10.0,
            "ranges": ranges}


class PathEstimator:
    def __init__(self):
        self.path = CommandPath()
        self.yaw_origin = None

    def update(self, event):
        yaw = event.get("yaw") if event.get("imu_ready") else None
        if yaw is not None and math.isfinite(yaw):
            if self.yaw_origin is None:
                self.yaw_origin = yaw
            yaw = (yaw - self.yaw_origin + math.pi) % math.tau - math.pi
        else:
            yaw = None
        return self.path.update(event["timestamp"], event["left"], event["right"],
                                event["fault"], yaw_rad=yaw)

    def snapshot(self, now):
        return self.path.snapshot(now)
