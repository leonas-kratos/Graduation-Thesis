"""Occupancy evidence in a fixed world frame, optionally growing with travel."""
import math
import threading


class OccupancyGrid:
    def __init__(self, width=320, height=320, resolution=0.04, auto_expand=False):
        if width <= 0 or height <= 0 or not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("Grid dimensions and resolution must be positive")
        self.width = width
        self.height = height
        self.resolution = resolution
        self.world_top = height / 2
        self.world_left = width / 2
        # Storage is north-up: columns run toward -world Y, rows toward -world X.
        self.origin_x = -height * resolution / 2
        self.origin_y = -width * resolution / 2
        self.auto_expand = auto_expand
        self.odds = [0] * (width * height)
        self.known_free = bytearray(width * height)
        self.pending_hits = {}
        self.occupied = set()
        self.lock = threading.RLock()

    def clear(self):
        with self.lock:
            self.odds = [0] * len(self.odds)
            self.known_free = bytearray(len(self.odds))
            self.pending_hits = {}
            self.occupied = set()

    def _cell(self, x, y):
        col = math.floor(self.world_left - y / self.resolution)
        row = math.floor(self.world_top - x / self.resolution)
        return col, row

    def _inside(self, col, row):
        return 0 <= col < self.width and 0 <= row < self.height

    def _expand(self, positions):
        if not self.auto_expand:
            return
        size, chunk, margin = self.resolution, 64, .4
        max_x = self.origin_x + self.height * size
        max_y = self.origin_y + self.width * size
        def padding(distance):
            return max(0, math.ceil(distance / (size * chunk))) * chunk
        top = padding(max(x for x, _ in positions) + margin - max_x)
        bottom = padding(self.origin_x - min(x for x, _ in positions) + margin)
        left = padding(max(y for _, y in positions) + margin - max_y)
        right = padding(self.origin_y - min(y for _, y in positions) + margin)
        if not any((top, bottom, left, right)):
            return
        old_width, old_height = self.width, self.height
        width, height = old_width + left + right, old_height + top + bottom
        odds = [0] * (width * height)
        known_free = bytearray(width * height)
        for row in range(old_height):
            dest = (row + top) * width + left
            odds[dest:dest + old_width] = self.odds[row * old_width:(row + 1) * old_width]
            known_free[dest:dest + old_width] = self.known_free[row * old_width:(row + 1) * old_width]
        self.occupied = {(index // old_width + top) * width + index % old_width + left
                         for index in self.occupied}
        self.pending_hits = {(index // old_width + top) * width + index % old_width + left: count
                             for index, count in self.pending_hits.items()}
        self.world_top += top
        self.world_left += left
        self.origin_x = (self.world_top - height) * size
        self.origin_y = (self.world_left - width) * size
        self.width, self.height, self.odds = width, height, odds
        self.known_free = known_free

    @staticmethod
    def _ray(start, end):
        x, y = start
        x1, y1 = end
        dx, sx = abs(x1 - x), 1 if x < x1 else -1
        dy, sy = -abs(y1 - y), 1 if y < y1 else -1
        error = dx + dy
        while (x, y) != (x1, y1):
            yield x, y
            twice = 2 * error
            if twice >= dy:
                error += dy
                x += sx
            if twice <= dx:
                error += dx
                y += sy

    def integrate_scan(self, pose, points):
        values = (pose["x"], pose["y"], pose["yaw"])
        if not all(math.isfinite(value) for value in values):
            return
        hits_world = []
        for angle_deg, distance in points:
            if not math.isfinite(angle_deg) or not math.isfinite(distance) or not .08 <= distance <= 10.0:
                continue
            angle = pose["yaw"] - math.radians(angle_deg)
            hits_world.append((pose["x"] + math.cos(angle) * distance,
                               pose["y"] + math.sin(angle) * distance))
        with self.lock:
            self._expand([(pose["x"], pose["y"])] + hits_world)
            origin = self._cell(pose["x"], pose["y"])
            free, hits = set(), set()
            for position in hits_world:
                hit = self._cell(*position)
                if self._inside(*hit):
                    hits.add(hit[1] * self.width + hit[0])
                for col, row in self._ray(origin, hit):
                    if self._inside(col, row):
                        free.add(row * self.width + col)
            # A cell gets one update per revolution. A return always wins over
            # rays crossing the same cell; dense rays cannot erase a wall.
            odds = self.odds.copy()
            known_free = self.known_free.copy()
            occupied = self.occupied.copy()
            pending_hits = {}
            for index in free - hits:
                # A measured beam passing through a cell proves it is free.
                # Clear obsolete obstacle evidence in this same revolution.
                odds[index] = -30
                known_free[index] = 1
                occupied.discard(index)
            for index in hits:
                if index in occupied:
                    odds[index] = 100
                    continue
                count = self.pending_hits.get(index, 0) + 1
                required = 3 if known_free[index] else 2
                if count >= required:
                    odds[index] = 100
                    occupied.add(index)
                else:
                    # Keep the old committed free/unknown color while waiting
                    # for consecutive returns. Unseen cells are never aged.
                    pending_hits[index] = count
            self.odds, self.known_free = odds, known_free
            self.occupied, self.pending_hits = occupied, pending_hits

    def reference_points(self, pose, radius=8.0, limit=500):
        """Confirmed world landmarks near the predicted LiDAR position."""
        with self.lock:
            indices = sorted(self.occupied)
            width, size = self.width, self.resolution
            world_top, world_left = self.world_top, self.world_left
        points = []
        for index in indices:
            x = (world_top - index // width - .5) * size
            y = (world_left - index % width - .5) * size
            if (x - pose["x"]) ** 2 + (y - pose["y"]) ** 2 <= radius ** 2:
                points.append((x, y))
        stride = max(1, math.ceil(len(points) / limit))
        return points[::stride]

    def ros_data(self):
        with self.lock:
            odds = self.odds
            known_free = self.known_free
            width, height = self.width, self.height
            origin_x, origin_y, size = self.origin_x, self.origin_y, self.resolution
        # Convert outside the lock; published odds lists are immutable.
        data = [100 if value >= 50 else 0 if known_free[index] else -1
                for index, value in enumerate(odds)]
        return {"width": width, "height": height, "resolution": size,
                "origin": [origin_x, origin_y, 0.0], "data": data,
                "bounds": {"min_x": origin_x, "max_x": origin_x + height * size,
                           "min_y": origin_y, "max_y": origin_y + width * size},
                "storage": "north_up"}
