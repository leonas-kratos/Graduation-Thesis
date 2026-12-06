import math
import unittest

from command_path import CommandPath


class PathTests(unittest.TestCase):
    def test_forward_reverse_and_stop(self):
        path = CommandPath()
        path.update(1, .3, .3, 0)
        self.assertAlmostEqual(path.update(1.1, .3, .3, 0).x_m, .03)
        path.update(1.2, -.3, -.3, 0)
        self.assertAlmostEqual(path.update(1.3, 0, 0, 0).x_m, .03)
        self.assertAlmostEqual(path.update(1.4, .3, .3, 1).x_m, .03)

    def test_in_place_turns_have_opposite_heading(self):
        left = CommandPath()
        right = CommandPath()
        left.update(1, -.1, .1, 0)
        right.update(1, .1, -.1, 0)
        self.assertGreater(left.update(1.1, -.1, .1, 0).yaw_rad, 0)
        self.assertLess(right.update(1.1, .1, -.1, 0).yaw_rad, 0)

    def test_stale_gap_and_step_cap_do_not_jump(self):
        path = CommandPath()
        path.update(1, .3, .3, 0)
        self.assertAlmostEqual(path.update(1.4, .3, .3, 0).x_m, .06)
        self.assertAlmostEqual(path.update(2.1, .3, .3, 0).x_m, .06)
        self.assertTrue(path.snapshot(2.7)["stale"])

    def test_nonfinite_and_history_bound(self):
        path = CommandPath(max_points=5)
        path.update(1, .1, .1, 0)
        for index in range(1, 10):
            path.update(1 + index * .1, .1, .1, 0)
        self.assertLessEqual(len(path.snapshot(2)["path"]), 5)
        self.assertTrue(math.isfinite(path.update(2.1, math.nan, .1, 0).x_m))


    def test_imu_yaw_tracking(self):
        path = CommandPath()
        path.update(1.0, 0.0, 0.0, 0, yaw_rad=0.0)
        self.assertAlmostEqual(path.pose.yaw_rad, 0.0)
        # Even if wheel target is zero or noisy, yaw follows IMU
        path.update(1.1, 0.0, 0.0, 0, yaw_rad=math.pi / 2)
        self.assertAlmostEqual(path.pose.yaw_rad, math.pi / 2)
        self.assertGreater(len(path.path), 1)

    def test_stationary_jitter_suppressed(self):
        path = CommandPath()
        path.update(1.0, 0.0, 0.0, 0, yaw_rad=0.0)
        initial_points = len(path.path)
        # Small gyro flutter under deadband (e.g. 0.003 rad ~ 0.17 deg) while stationary
        path.update(1.1, 0.0, 0.0, 0, yaw_rad=0.003)
        self.assertEqual(path.pose.yaw_rad, 0.0)
        self.assertEqual(len(path.path), initial_points)
        path.update(1.2, 0.0, 0.0, 0, yaw_rad=-0.004)
        self.assertEqual(path.pose.yaw_rad, 0.0)
        self.assertEqual(len(path.path), initial_points)
        # Deliberate rotation (e.g. 0.05 rad ~ 2.9 deg) updates heading
        path.update(1.3, 0.0, 0.0, 0, yaw_rad=0.05)
        self.assertAlmostEqual(path.pose.yaw_rad, 0.05)


if __name__ == "__main__":
    unittest.main()

