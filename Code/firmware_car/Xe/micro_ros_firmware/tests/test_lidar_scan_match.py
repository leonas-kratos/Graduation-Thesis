import math
import json
from pathlib import Path
import unittest
from unittest import mock

from lidar_scan_match import ScanMatcher


class RecoveryTests(unittest.TestCase):
    def test_live_scan_with_wall_noise_can_recover(self):
        data = json.loads((Path(__file__).parent / 'fixtures' / 'live_unmatched_scan.json').read_text())
        result = ScanMatcher().match_map(data['reference'], data['scan'],
                                         data['predicted'], recovery=True)
        self.assertIsNotNone(result)
        # Recorded cloud: 39/53 inliers; room-scale correction near 27.5 cm.
        self.assertGreater(math.hypot(result['x'] - data['predicted']['x'],
                                     result['y'] - data['predicted']['y']), .2)

    def test_recovery_cannot_replace_valid_correction_with_invalid_prior(self):
        scan = [(degree, 2.) for degree in range(360)]
        reference = [(math.cos(math.radians(degree)) * 2. + .1,
                      -math.sin(math.radians(degree)) * 2.) for degree in range(360)]
        matcher = ScanMatcher()
        # Geometry is rotationally symmetric: yaw's prior penalty must not
        # cause the valid translation to be discarded for an invalid pose.
        with mock.patch.object(matcher, '_match_points', return_value=(.1, 0., .3)):
            result = matcher.match_map(reference, scan,
                                       {'x': 0., 'y': 0., 'yaw': 0.}, recovery=True)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result['x'], .1)

    def test_recovery_relocalizes_after_odometry_leaves_tracking_window(self):
        scan = []
        reference = []
        for degree in range(360):
            angle = math.radians(degree)
            distance = min(3 / max(.001, abs(math.cos(angle))),
                           2 / max(.001, abs(math.sin(angle))))
            scan.append((degree, distance))
            reference.append((distance * math.cos(angle), -distance * math.sin(angle)))
        matcher = ScanMatcher()
        predicted = {'x': .4, 'y': 0., 'yaw': .18}
        self.assertIsNone(matcher.match_map(reference, scan, predicted))
        recovered = matcher.match_map(reference, scan, predicted, recovery=True)
        self.assertIsNotNone(recovered)
        self.assertLess(abs(recovered['x']), .06)
        self.assertLess(abs(recovered['yaw']), .03)

    def test_recovery_still_rejects_unrelated_geometry(self):
        reference = [(3., index * .05) for index in range(-40, 41)]
        scan = [(degree, 1.) for degree in range(360)]
        self.assertIsNone(ScanMatcher().match_map(
            reference, scan, {'x': 0., 'y': 0., 'yaw': 0.}, recovery=True))
