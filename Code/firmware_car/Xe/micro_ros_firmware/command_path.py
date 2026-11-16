"""Bounded dead reckoning from wheel velocities supplied by the caller."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Pose:
    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0


class CommandPath:
    def __init__(self, max_points=2000):
        self.pose = Pose()
        self.path = [(0.0, 0.0)]
        self.max_points = max_points
        self.previous = None
        self.travel_distance = 0.0

    def update(self, timestamp, left_m_s, right_m_s, fault, yaw_rad=None, elapsed_override=None,
               allow_stationary_yaw=False):
        if not all(map(math.isfinite, (timestamp, left_m_s, right_m_s))):
            return self.pose
        imu_yaw = yaw_rad if yaw_rad is not None and math.isfinite(yaw_rad) else None
        if self.previous is not None:
            previous_time, left, right, previous_fault = self.previous
            elapsed = timestamp - previous_time
            if elapsed_override is not None:
                elapsed = elapsed_override
            if 0 < elapsed <= .5 and not previous_fault:
                dt = min(elapsed, .2)
                velocity = (left + right) / 2
                self.travel_distance += abs(velocity) * dt
                prev_yaw = self.pose.yaw_rad
                if imu_yaw is not None:
                    yaw_delta = (imu_yaw - prev_yaw + math.pi) % math.tau - math.pi
                    if velocity == 0 and abs(yaw_delta) < 0.008 and not allow_stationary_yaw:
                        next_yaw = prev_yaw
                        yaw_delta = 0.0
                    else:
                        next_yaw = (prev_yaw + yaw_delta + math.pi) % math.tau - math.pi
                    midpoint = prev_yaw + yaw_delta / 2
                else:
                    angular = (right - left) / .175
                    midpoint = prev_yaw + angular * dt / 2
                    next_yaw = prev_yaw + angular * dt
                self.pose = Pose(self.pose.x_m + velocity * dt * math.cos(midpoint),
                                 self.pose.y_m + velocity * dt * math.sin(midpoint),
                                 next_yaw)
                if velocity or (imu_yaw is not None and abs(next_yaw - prev_yaw) > 1e-4) or (left != right):
                    self.path.append((self.pose.x_m, self.pose.y_m))
                    self.path = self.path[-self.max_points:]
        elif imu_yaw is not None:
            self.pose = Pose(self.pose.x_m, self.pose.y_m, imu_yaw)
        self.previous = (timestamp, left_m_s, right_m_s, fault)
        return self.pose

    def snapshot(self, now):
        return {"pose": {"x": self.pose.x_m, "y": self.pose.y_m, "yaw": self.pose.yaw_rad},
                "path": self.path[:],
                "travel_distance": self.travel_distance,
                "stale": self.previous is None or now - self.previous[0] > .5}
