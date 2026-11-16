"""Small dependency-free LiDAR scan matcher for correcting dead reckoning."""
import math


def _wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def _cloud(scan):
    points = []
    # Keep CPU use bounded on the Pi; the matcher needs room-scale shape,
    # not every raw return from a full revolution.
    stride = max(1, math.ceil(len(scan) / 60))
    for index, (angle_deg, distance) in enumerate(scan):
        if index % stride or not math.isfinite(angle_deg) or not math.isfinite(distance):
            continue
        if not 0.15 <= distance <= 8.0:
            continue
        angle = math.radians(angle_deg)
        points.append((distance * math.cos(angle), -distance * math.sin(angle)))
    return points


class ScanMatcher:
    """Estimate the current scan pose in the previous scan's local frame."""

    def __init__(self, cell_size=0.20):
        self.cell_size = cell_size

    def _index(self, points):
        cells = {}
        size = self.cell_size
        for point in points:
            key = (math.floor(point[0] / size), math.floor(point[1] / size))
            cells.setdefault(key, []).append(point)
        return cells

    def _score(self, current, previous_index, pose, prior):
        dx, dy, yaw = pose
        cosine, sine = math.cos(yaw), math.sin(yaw)
        size = self.cell_size
        total = 0.0
        inlier_error = 0.0
        inliers = 0
        for x, y in current:
            px = dx + cosine * x - sine * y
            py = dy + sine * x + cosine * y
            cx, cy = math.floor(px / size), math.floor(py / size)
            nearest = 0.30 * 0.30
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for qx, qy in previous_index.get((cx + ox, cy + oy), ()):
                        distance = (px - qx) ** 2 + (py - qy) ** 2
                        if distance < nearest:
                            nearest = distance
            total += nearest
            if nearest < 0.16 * 0.16:
                inliers += 1
                inlier_error += nearest

        if not current:
            return math.inf, 0, math.inf
        # A weak motion prior resolves repeated/feature-poor geometry without
        # overpowering a clear LiDAR match.
        prior_cost = (0.04 * ((dx - prior[0]) ** 2 + (dy - prior[1]) ** 2)
                      + 0.20 * _wrap(yaw - prior[2]) ** 2)
        mean_error = inlier_error / inliers if inliers else math.inf
        return total / len(current) + prior_cost, inliers, mean_error

    def match(self, previous_scan, current_scan, prior_pose):
        """Return a corrected relative pose, or None when the match is weak."""
        previous = _cloud(previous_scan)
        current = _cloud(current_scan)
        return self._match_points(previous, current, prior_pose)

    def match_map(self, reference_points, current_scan, predicted_pose, recovery=False):
        """Align to confirmed world landmarks instead of accumulating scan drift."""
        if len(reference_points) < 20:
            return None
        x, y, yaw = predicted_pose["x"], predicted_pose["y"], predicted_pose["yaw"]
        cosine, sine = math.cos(yaw), math.sin(yaw)
        reference = [(cosine * (px - x) + sine * (py - y),
                      -sine * (px - x) + cosine * (py - y))
                     for px, py in reference_points]
        current = _cloud(current_scan)
        correction = self._match_points(reference, current, (0.0, 0.0, 0.0), recovery)
        if correction is None:
            return None
        index = self._index(reference)
        _, inliers, error = self._score(current, index, correction, (0.0, 0.0, 0.0))
        max_err = (.10 ** 2) if recovery else (.085 ** 2)
        min_inliers = max(20, math.ceil(len(current) * .4)) if recovery else max(25, math.ceil(len(current) * .5))
        if inliers < min_inliers or error > max_err:
            return None
        baseline, baseline_inliers, baseline_error = self._score(
            current, index, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        score, _, _ = self._score(current, index, correction, (0.0, 0.0, 0.0))
        if (not recovery
                and baseline_inliers >= min_inliers
                and baseline_error <= max_err
                and baseline - score < max(.0001, baseline * .05)):
            correction = (0.0, 0.0, 0.0)
        dx, dy, dyaw = correction
        return {"x": x + cosine * dx - sine * dy,
                "y": y + sine * dx + cosine * dy,
                "yaw": _wrap(yaw + dyaw)}

    def _match_points(self, previous, current, prior_pose, recovery=False):
        if len(previous) < 20 or len(current) < 20:
            return None
        previous_index = self._index(previous)
        prior = (float(prior_pose[0]), float(prior_pose[1]), _wrap(float(prior_pose[2])))

        best_pose, best_score = None, math.inf
        if recovery:
            # Bounded relocalization, using geometry rather than a strong prior.
            for ix in range(-2, 3):
                for iy in range(-2, 3):
                    for it in range(-5, 6):
                        candidate = (prior[0] + ix * .2, prior[1] + iy * .2,
                                     _wrap(prior[2] + it * .06))
                        score, _, _ = self._score(current, previous_index, candidate, candidate)
                        if score < best_score:
                            best_pose, best_score = candidate, score
            coarse = best_pose
            for ix in range(-1, 2):
                for iy in range(-1, 2):
                    for it in range(-1, 2):
                        candidate = (coarse[0] + ix * .05, coarse[1] + iy * .05,
                                     _wrap(coarse[2] + it * .03))
                        score, _, _ = self._score(current, previous_index, candidate, candidate)
                        if score < best_score:
                            best_pose, best_score = candidate, score
        # Coarse search around the odometry prediction. Keep this small enough
        # to run comfortably beside the terminal's 20 Hz control loop.
        for ix in range(-1, 2):
            for iy in range(-1, 2):
                for it in range(-1, 2):
                    candidate = (prior[0] + ix * 0.10, prior[1] + iy * 0.10,
                                 _wrap(prior[2] + it * 0.06))
                    score, _, _ = self._score(current, previous_index, candidate,
                                               candidate if recovery else prior)
                    if score < best_score:
                        best_pose, best_score = candidate, score

        # Refine around the best coarse candidate at map-relevant resolution.
        coarse = best_pose
        for ix in range(-1, 2):
            for iy in range(-1, 2):
                for it in range(-1, 2):
                    candidate = (coarse[0] + ix * 0.025, coarse[1] + iy * 0.025,
                                 _wrap(coarse[2] + it * 0.015))
                    score, _, _ = self._score(current, previous_index, candidate,
                                               candidate if recovery else prior)
                    if score < best_score:
                        best_pose, best_score = candidate, score

        _, inliers, mean_error = self._score(current, previous_index, best_pose, prior)
        correction = math.hypot(best_pose[0] - prior[0], best_pose[1] - prior[1])
        angle_correction = abs(_wrap(best_pose[2] - prior[2]))
        if (inliers < max(20, len(current) // 5) or mean_error > 0.09 * 0.09
                or correction > (0.65 if recovery else 0.13)
                or angle_correction > (0.36 if recovery else 0.08)):
            return None
        return best_pose
