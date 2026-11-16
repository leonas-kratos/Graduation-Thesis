import math
import unittest

from lidar_ros_bridge import ros_grid_fields, ros_scan_fields


class RosGeometryTests(unittest.TestCase):
    def test_clockwise_lidar_returns_match_ros_cartesian_axes(self):
        fields = ros_scan_fields([(90.0, 2.0), (270.0, 3.0), (0.0, 1.0)])
        self.assertEqual(fields['ranges'][2700], 2.0)
        self.assertEqual(fields['ranges'][900], 3.0)
        self.assertEqual(fields['ranges'][0], 1.0)
        self.assertTrue(math.isnan(fields['ranges'][1800]))

    def test_north_up_rectangular_grid_becomes_ros_row_major(self):
        source = {'width': 2, 'height': 3, 'resolution': .04,
                  'origin': [-.06, -.04, 0.0], 'data': [0, 1, 2, 3, 4, 5],
                  'storage': 'north_up'}
        grid = ros_grid_fields(source)
        self.assertEqual((grid['width'], grid['height']), (3, 2))
        self.assertEqual(grid['data'], [5, 3, 1, 4, 2, 0])
        self.assertEqual(grid['origin'], [-.06, -.04, 0.0])
        self.assertEqual(source['data'], [0, 1, 2, 3, 4, 5])

