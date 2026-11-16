"""Dependency-free log-odds occupancy grid for ROS OccupancyGrid messages."""
import math


class OccupancyGrid:
    def __init__(self, width=320, height=320, resolution=0.04):
        if width <= 0 or height <= 0 or not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("Grid dimensions and resolution must be positive")
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin_x = -width * resolution / 2
        self.origin_y = -height * resolution / 2
        self.odds = [0] * (width * height)

    def clear(self):
        self.odds[:] = [0] * len(self.odds)

    def _cell(self, x, y):
        col = math.floor(self.width / 2 - y / self.resolution)
        row = math.floor(self.height / 2 - x / self.resolution)
        return col, row

    def _inside(self, col, row):
        return 0 <= col < self.width and 0 <= row < self.height

    def _ray(self, start, end):
        x0, y0 = start
        x1, y1 = end
        dx, sx = abs(x1 - x0), 1 if x0 < x1 else -1
        dy, sy = -abs(y1 - y0), 1 if y0 < y1 else -1
        error = dx + dy
        x, y = x0, y0
        while (x, y) != (x1, y1):
            if self._inside(x, y):
                index = y * self.width + x
                self.odds[index] = max(-100, self.odds[index] - 18)
            twice = 2 * error
            if twice >= dy:
                error += dy
                x += sx
            if twice <= dx:
                error += dx
                y += sy
        if self._inside(x1, y1):
            index = y1 * self.width + x1
            self.odds[index] = min(100, max(0, self.odds[index]) + 35)

    def integrate_scan(self, pose, points):
        values = (pose["x"], pose["y"], pose["yaw"])
        if not all(math.isfinite(value) for value in values):
            return
        origin = self._cell(pose["x"], pose["y"])
        for angle_deg, distance in points:
            if not math.isfinite(angle_deg) or not math.isfinite(distance) or not 0.08 <= distance <= 10.0:
                continue
            angle = pose["yaw"] - math.radians(angle_deg)
            hit = self._cell(pose["x"] + math.cos(angle) * distance,
                             pose["y"] + math.sin(angle) * distance)
            self._ray(origin, hit)

    def ros_data(self):
        data = [-1 if value > -10 and value < 20 else 0 if value <= -10 else 100
                for value in self.odds]
        return {"width": self.width, "height": self.height, "resolution": self.resolution,
                "origin": [self.origin_x, self.origin_y, 0.0], "data": data}
