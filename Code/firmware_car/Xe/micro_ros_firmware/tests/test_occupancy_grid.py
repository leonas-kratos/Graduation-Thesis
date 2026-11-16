import math
import unittest

from occupancy_grid import OccupancyGrid


class OccupancyGridTests(unittest.TestCase):
    def setUp(self):
        self.grid = OccupancyGrid(width=16, height=16, resolution=1.0)

    def test_hit_marks_occupied_cell(self):
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(0, 2.1)])
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(0, 2.1)])
        self.assertEqual(self.grid.ros_data()["data"][5 * 16 + 8], 100)

    def test_ray_marks_cells_before_hit_free(self):
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(0, 2.1)])
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(0, 2.1)])
        self.assertEqual(self.grid.ros_data()["data"][6 * 16 + 8], 0)

    def test_unknown_cells_remain_minus_one(self):
        self.assertEqual(set(self.grid.ros_data()["data"]), {-1})

    def test_map_data_is_row_major(self):
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(90, 2.1)])
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(90, 2.1)])
        self.assertEqual(self.grid.ros_data()["data"][8 * 16 + 10], 100)
        self.assertEqual(self.grid.ros_data()["origin"], [-8.0, -8.0, 0.0])

    def test_clear_resets_map(self):
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(0, 2.1)])
        self.grid.integrate_scan({"x": 0, "y": 0, "yaw": 0}, [(0, 2.1)])
        self.grid.clear()
        self.assertEqual(set(self.grid.ros_data()["data"]), {-1})

    def test_obstacle_remains_stationary_when_robot_turns(self):
        grid1 = OccupancyGrid(width=16, height=16, resolution=1.0)
        grid1.integrate_scan({"x": 0, "y": 0, "yaw": 0.0}, [(0, 2.1)])
        grid1.integrate_scan({"x": 0, "y": 0, "yaw": 0.0}, [(0, 2.1)])
        hit_idx = 5 * 16 + 8
        self.assertEqual(grid1.ros_data()["data"][hit_idx], 100)

        grid2 = OccupancyGrid(width=16, height=16, resolution=1.0)
        # Robot turns 90 deg left (yaw = pi/2).
        # Physical obstacle is at North, so relative to robot it is 90 deg to the right (CW: 90 deg).
        grid2.integrate_scan({"x": 0, "y": 0, "yaw": math.pi / 2}, [(90, 2.1)])
        grid2.integrate_scan({"x": 0, "y": 0, "yaw": math.pi / 2}, [(90, 2.1)])
        self.assertEqual(grid2.ros_data()["data"][hit_idx], 100)


if __name__ == "__main__":
    unittest.main()

