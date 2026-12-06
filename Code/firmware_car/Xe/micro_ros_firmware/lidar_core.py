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
        self.phases = []
        self.completed_phases = []
        self.start_angle = 0.0
        self.boundary_time = None
        self.completed_time = None
        self.completed_duration = None

    def feed(self, data, timestamp=None):
        completed = None
        for packet in self.decoder.feed(data):
            if packet.scan_hz is not None:
                self.scan_hz = packet.scan_hz
            if packet.start:
                # timestamp refers to the last byte in this UART chunk, not
                # the first sample of the next revolution. Remove queued wire
                # time before assigning the completed scan its capture time.
                boundary = (None if timestamp is None else timestamp
                            - (packet.wire_size + packet.bytes_after) * 10 / 115200)
                if self.started and self.points:
                    completed = self.points
                    self.completed_phases = self.phases
                    self.completed_time = boundary
                    duration = (None if boundary is None or self.boundary_time is None
                                else boundary - self.boundary_time)
                    self.completed_duration = duration if duration is not None and .03 <= duration <= .3 else None
                self.points = []
                self.phases = []
                self.start_angle = packet.first_angle
                self.boundary_time = boundary
                self.started = True
            if self.started:
                self.points.extend(packet.points)
                self.phases.extend((angle - self.start_angle) % 360 / 360
                                   for angle in packet.sample_angles)
                self.points = self.points[-SCAN_BINS:]
                self.phases = self.phases[-SCAN_BINS:]
        return completed

    def reset(self):
        self.__init__()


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
        self.previous_yaw = None
        self.previous_uptime = None
        self.was_moving = False

    def update(self, event):
        yaw = event.get("yaw") if event.get("imu_ready") else None
        measured_motion = abs(event["left"]) >= .005 or abs(event["right"]) >= .005
        commanded_motion = (not event['fault'] and
                            (abs(event.get('target_left', 0.0)) >= .005
                             or abs(event.get('target_right', 0.0)) >= .005))
        moving = measured_motion or commanded_motion
        was_moving = self.was_moving
        if yaw is not None and math.isfinite(yaw):
            if self.yaw_origin is None:
                self.yaw_origin = yaw
            delta = 0.0 if self.previous_yaw is None else (yaw - self.previous_yaw + math.pi) % math.tau - math.pi
            self.previous_yaw = yaw
            # Discard IMU drift while the measured wheels are stopped. Keep
            # the latest raw sample so restarting cannot reintroduce that drift.
            yaw = self.path.pose.yaw_rad + (delta if moving or self.was_moving else 0.0)
        else:
            yaw = None
            self.previous_yaw = None
        self.was_moving = moving
        uptime = event.get("uptime_ms")
        elapsed = None
        if uptime is not None and self.previous_uptime is not None:
            elapsed = ((uptime - self.previous_uptime) & 0xffffffff) / 1000.0
        self.previous_uptime = uptime
        return self.path.update(event["timestamp"], event["left"], event["right"],
                                event["fault"], yaw_rad=yaw, elapsed_override=elapsed,
                                allow_stationary_yaw=moving or was_moving)

    def snapshot(self, now):
        return self.path.snapshot(now)
