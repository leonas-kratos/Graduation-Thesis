#!/usr/bin/env python3
"""Publish the Web viewer's live mapping frames to RViz, without HTTP."""
import json
import math
import os
import socket
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid as OccupancyGridMessage
from nav_msgs.msg import Path as PathMessage
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from lidar_viewer import LidarViewer, ViewerState
from lidar_ros_bridge import ros_grid_fields, ros_scan_fields


class LidarMapNode(Node):
    def __init__(self):
        super().__init__('agv_lidar_map')
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        self.map_pub = self.create_publisher(OccupancyGridMessage, '/map', map_qos)
        self.path_pub = self.create_publisher(PathMessage, '/path', map_qos)
        self.tf_pub = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)
        self.state = ViewerState()
        self.frame = self.state.snapshot()
        self.last_frame = 0
        self.scan_visible = False
        self.last_scan_time = None
        self.last_snapshot_time = 0.0
        self.last_map_pub_time = 0.0
        self.last_path_pub_time = 0.0
        self.last_status = None
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(('127.0.0.1', 18765))
        self.udp.setblocking(False)
        self.reader = LidarViewer(os.environ.get('AGV_LIDAR_PORT') or None, state=self.state)
        # Reuse the Web serial + mapping worker. Heavy scan matching stays off
        # the ROS timer, allowing telemetry callbacks to continue at 20 Hz.
        self.reader.lidar_thread = threading.Thread(target=self.reader._read_lidar,
                                                    name='lidar-mapping', daemon=True)
        self.reader.lidar_thread.start()
        stamp = self.get_clock().now().to_msg()
        self._publish_static_transform()
        self._publish_tf(stamp)
        self._publish_grid(stamp)
        self.timer = self.create_timer(.05, self._tick)
        self.reset_service = self.create_service(Trigger, '/agv/reset_map', self._reset_map)
        ready_file = os.environ.get('AGV_READY_FILE')
        if ready_file:
            with open(ready_file, 'w', encoding='ascii') as ready:
                ready.write('ready\n')

    def _reset_map(self, request, response):
        # A fresh state also resets scan matching, yaw origin, pose history,
        # accumulated path and decoder. An in-flight worker keeps its old
        # state object until that call finishes; it cannot write into this one.
        self.state = ViewerState()
        self.reader.state = self.state
        self.frame = self.state.snapshot()
        self.last_frame = 0
        self.last_snapshot_time = 0.0
        self.last_scan_time = None
        self.scan_visible = False
        self.last_status = None
        stamp = self.get_clock().now().to_msg()
        self._publish_tf(stamp)
        self._publish_scan([], stamp, time.monotonic())
        self._publish_grid(stamp)
        self._publish_path(stamp)
        self.last_map_pub_time = time.monotonic()
        self.last_path_pub_time = time.monotonic()
        response.success = True
        response.message = 'Started a new map at pose (0, 0, 0)'
        self.get_logger().info(response.message)
        return response

    def _read_telemetry(self):
        # Bound work per tick so a busy UDP sender cannot starve publication.
        for _ in range(100):
            try:
                payload, _ = self.udp.recvfrom(2048)
            except BlockingIOError:
                break
            try:
                event = json.loads(payload.decode('utf-8'))
                if not isinstance(event, dict):
                    raise ValueError('Expected telemetry object')
                if not all(key in event for key in ('timestamp', 'left', 'right', 'fault', 'imu_ready')):
                    raise ValueError('Incomplete telemetry')
                if not all(math.isfinite(event[key]) for key in ('timestamp', 'left', 'right')):
                    raise ValueError('Nonfinite telemetry')
                if event.get('yaw') is not None and not math.isfinite(event['yaw']):
                    event['yaw'] = None
                self.state.feed_vehicle(event)
            except (UnicodeDecodeError, ValueError, TypeError, KeyError):
                self.get_logger().warning('Discarded malformed vehicle telemetry')

    def _publish_scan(self, points, stamp, monotonic_now):
        fields = ros_scan_fields(points)
        if self.last_scan_time is not None:
            fields['scan_time'] = max(0.0, monotonic_now - self.last_scan_time)
        self.last_scan_time = monotonic_now
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = 'lidar_link'
        for name, value in fields.items():
            setattr(scan, name, value)
        self.scan_pub.publish(scan)

    def _publish_grid(self, stamp):
        values = ros_grid_fields(self.frame['map'])
        message = OccupancyGridMessage()
        message.header.stamp = stamp
        message.header.frame_id = 'map'
        message.info.map_load_time = stamp
        message.info.resolution = values['resolution']
        message.info.width = values['width']
        message.info.height = values['height']
        message.info.origin.position.x, message.info.origin.position.y = values['origin'][:2]
        message.info.origin.orientation.w = 1.0
        message.data = values['data']
        self.map_pub.publish(message)

    def _publish_tf(self, stamp):
        pose = self.frame['pose']
        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = 'map'
        transform.child_frame_id = 'base_link'
        transform.transform.translation.x = pose['x']
        transform.transform.translation.y = pose['y']
        transform.transform.rotation.z = math.sin(pose['yaw'] / 2)
        transform.transform.rotation.w = math.cos(pose['yaw'] / 2)
        self.tf_pub.sendTransform(transform)

        # Broadcast base_link -> lidar_link in continuous TF stream to ensure RViz never drops it
        tf_lidar = TransformStamped()
        tf_lidar.header.stamp = stamp
        tf_lidar.header.frame_id = 'base_link'
        tf_lidar.child_frame_id = 'lidar_link'
        tf_lidar.transform.rotation.w = 1.0
        self.tf_pub.sendTransform(tf_lidar)

    def _publish_path(self, stamp):
        message = PathMessage()
        message.header.stamp = stamp
        message.header.frame_id = 'map'
        path_points = self.frame.get('path', [])
        # Downsample path points so we do not congest UDP buffers
        step = max(1, len(path_points) // 150)
        for x, y in path_points[::step]:
            item = PoseStamped()
            item.header = message.header
            item.pose.position.x = x
            item.pose.position.y = y
            item.pose.orientation.w = 1.0
            message.poses.append(item)
        self.path_pub.publish(message)

    def _publish_static_transform(self):
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'base_link'
        transform.child_frame_id = 'lidar_link'
        transform.transform.rotation.w = 1.0
        self.tf_static.sendTransform(transform)

    def _tick(self):
        try:
            now = time.monotonic()
            self._read_telemetry()
            # Copy scan, corrected pose and map together from one completed frame.
            # Limit full-grid copies to 10 Hz; TF remains available at 20 Hz.
            if now - self.last_snapshot_time >= .09:
                self.frame = self.state.snapshot(now)
                self.last_snapshot_time = now
            stamp = self.get_clock().now().to_msg()
            self._publish_tf(stamp)

            # Publish scan
            scan_points = self.frame.get('scan')
            if not scan_points and self.state.scan:
                scan_points = self.state.scan
            if scan_points and self.frame.get('scan_frame') != self.last_frame:
                self.last_frame = self.frame.get('scan_frame')
                self._publish_scan(scan_points, stamp, now)
            # Broadcast SLAM pose & scan to host on port 18766 for high-accuracy localization & obstacle avoidance
            try:
                msg_data = {
                    'pose': self.frame.get('pose'),
                    'mapping_status': self.frame.get('mapping_status'),
                    'scan': scan_points if (scan_points and self.frame.get('scan_live', True)) else []
                }
                payload = json.dumps(msg_data).encode('ascii')
                self.udp.sendto(payload, ('127.0.0.1', 18766))
            except Exception:
                pass
            if not self.frame.get('scan_live', True) and self.scan_visible:
                # Only blank if disconnected for more than 2.0s
                if self.frame.get('scan_frame_age', 0.0) is not None and self.frame.get('scan_frame_age', 0.0) > 2.0:
                    self._publish_scan([], stamp, now)
                    self.scan_visible = False

            # Throttled publish path (1 Hz) to prevent flooding UDP network
            if now - self.last_path_pub_time >= 1.0:
                self._publish_path(stamp)
                self.last_path_pub_time = now

            # Throttled publish map (every 1.5s) to prevent FastDDS Reliable queue overflow
            if now - self.last_map_pub_time >= 1.5:
                self._publish_grid(stamp)
                self.last_map_pub_time = now

            status = (self.frame['status'], self.frame['mapping_status'], self.frame['stale'])
            if status != self.last_status:
                self.get_logger().info(
                    f'LiDAR {status[0]}; mapping {status[1]}; telemetry '
                    + ('missing/stale' if status[2] else 'live'))
                self.last_status = status
        except Exception as e:
            self.get_logger().error(f"Error in _tick: {e}")

    def destroy_node(self):
        self.reader.stop()
        self.udp.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = LidarMapNode()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
