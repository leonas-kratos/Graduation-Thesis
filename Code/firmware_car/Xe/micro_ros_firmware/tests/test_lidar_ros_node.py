"""Run with ROS installed; exercise real ROS messages and the Web mapping core."""
import time
import unittest
from unittest.mock import patch

try:
    import rclpy
except ImportError:
    rclpy = None

from test_lidar_packets import packet


@unittest.skipIf(rclpy is None, 'ROS integration runs in agv-rviz:humble')
class SharedMappingTests(unittest.TestCase):
    def test_reset_service_starts_empty_map_and_zero_pose(self):
        from lidar_ros_node import LidarMapNode
        from nav_msgs.msg import OccupancyGrid
        from rclpy.qos import QoSProfile, DurabilityPolicy
        from std_srvs.srv import Trigger

        rclpy.init()
        with patch('lidar_ros_node.LidarViewer._read_lidar', return_value=None):
            node = LidarMapNode()
        client = node.create_client(Trigger, '/agv/reset_map')
        maps = []
        node.create_subscription(OccupancyGrid, '/map', maps.append,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        try:
            now = time.monotonic()
            for timestamp in (now - .1, now):
                node.state.feed_vehicle({'timestamp': timestamp, 'left': .2, 'right': .2,
                                         'fault': 0, 'imu_ready': False})
            node.state.feed_lidar(packet([32000], ct=101), timestamp=now)
            node.state.feed_lidar(packet([32000], ct=101), timestamp=now)
            self.assertTrue(client.wait_for_service(timeout_sec=.3), 'Map reset service is missing')
            future = client.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=2)
            self.assertIsNotNone(future.result())
            self.assertTrue(future.result().success)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline and not maps:
                rclpy.spin_once(node, timeout_sec=.02)
            self.assertTrue(maps)
            self.assertEqual((maps[-1].info.width, maps[-1].info.height), (320, 320))
            self.assertTrue(all(value == -1 for value in maps[-1].data))
            self.assertEqual(node.frame['pose'], {'x': 0.0, 'y': 0.0, 'yaw': 0.0})
            self.assertEqual(node.frame['path'], [(0.0, 0.0)])
        finally:
            node.destroy_node()
            rclpy.shutdown()

    def test_ros_publishes_completed_web_frame_and_clears_stale_scan(self):
        from lidar_ros_node import LidarMapNode
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan
        from nav_msgs.msg import OccupancyGrid
        from tf2_msgs.msg import TFMessage

        rclpy.init()
        # This test injects real protocol bytes itself. Prevent autodetection
        # from opening hardware if tests run on a Pi with ROS installed.
        with patch('lidar_ros_node.LidarViewer._read_lidar', return_value=None):
            node = LidarMapNode()
        subscriber = rclpy.create_node('test_mapping_receiver')
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(subscriber)
        scans, maps, transforms = [], [], []
        subscriber.create_subscription(LaserScan, '/scan', scans.append, qos_profile_sensor_data)
        subscriber.create_subscription(OccupancyGrid, '/map', maps.append, 10)
        subscriber.create_subscription(TFMessage, '/tf', transforms.append, 10)
        try:
            self.assertTrue(hasattr(node, 'state'), 'ROS still uses the old separate mapping core')
            now = time.monotonic()
            for timestamp in (now - .1, now):
                node.state.feed_vehicle({'timestamp': timestamp, 'left': .2, 'right': .2,
                                         'fault': 0, 'imu_ready': False})
            node.state.feed_lidar(packet([4000, 8000], ct=101), timestamp=now)
            node.state.feed_lidar(packet([4000, 8000], ct=101), timestamp=now)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not (scans and maps and transforms):
                executor.spin_once(timeout_sec=.02)
            self.assertTrue(scans, 'No completed scan reached ROS')
            self.assertTrue(maps, 'No Web map reached ROS')
            self.assertEqual(scans[-1].header.frame_id, 'lidar_link')
            self.assertEqual(maps[-1].header.frame_id, 'map')
            self.assertTrue(any(value >= 0 for value in maps[-1].data))
            tf = [t for batch in transforms for t in batch.transforms
                  if t.child_frame_id == 'base_link'][-1]
            # The 14-byte boundary packet takes 1.215278 ms on 115200 UART.
            self.assertAlmostEqual(tf.transform.translation.x, .019756944444444445)
            self.assertEqual(tf.header.stamp, scans[-1].header.stamp)
            # Keep LiDAR fresh while telemetry expires. Stale vehicle data
            # must clear returns, even though valid serial packets keep arriving.
            count = len(scans)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                node.state.feed_lidar(packet([4000, 8000], ct=101))
                executor.spin_once(timeout_sec=.02)
                if len(scans) > count and all(value != value for value in scans[-1].ranges):
                    break
            self.assertGreater(len(scans), count)
            self.assertTrue(all(value != value for value in scans[-1].ranges))
        finally:
            executor.shutdown()
            subscriber.destroy_node()
            node.destroy_node()
            rclpy.shutdown()
