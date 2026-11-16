import io
import json
import math
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen
from unittest import mock

import lidar_viewer
import terminal_session
from lidar_viewer import ViewerState, select_lidar_port


def packet(samples, first=0, last=64, ct=1):
    fsa, lsa = (first << 1) | 1, (last << 1) | 1
    checksum = 0x55AA ^ fsa ^ lsa ^ ((len(samples) << 8) | ct)
    for sample in samples:
        checksum ^= sample
    return (b"\xaa\x55" + bytes((ct, len(samples))) + fsa.to_bytes(2, "little")
            + lsa.to_bytes(2, "little") + checksum.to_bytes(2, "little")
            + b"".join(value.to_bytes(2, "little") for value in samples))


class ViewerStateTests(unittest.TestCase):
    def test_latest_pose_samples_deskew_a_fixed_wall_during_rotation(self):
        history = [(1.0, {'x': 0.0, 'y': 0.0, 'yaw': 0.0}),
                   (1.05, {'x': 0.0, 'y': 0.0, 'yaw': .1}),
                   (1.075, {'x': 0.0, 'y': 0.0, 'yaw': .15})]
        # Three returns from the same world landmark while turning 2 rad/s.
        scan = [(0.0, 1.0), (math.degrees(.05), 1.0), (math.degrees(.18), 1.0)]
        result = ViewerState._deskew_scan(scan, 1.1, 10,
                    {'x': 0.0, 'y': 0.0, 'yaw': .2}, history, [0.0, .25, .9])
        for angle, distance in result:
            self.assertAlmostEqual(angle, math.degrees(.2))
            self.assertAlmostEqual(distance, 1.0)

    def test_latest_pose_samples_deskew_a_fixed_wall_during_translation(self):
        history = [(1.0, {'x': 0.0, 'y': 0.0, 'yaw': 0.0}),
                   (1.05, {'x': .01, 'y': 0.0, 'yaw': 0.0}),
                   (1.075, {'x': .015, 'y': 0.0, 'yaw': 0.0})]
        scan = [(0.0, 2.0), (0.0, 1.995), (0.0, 1.982)]
        result = ViewerState._deskew_scan(scan, 1.1, 10,
                    {'x': .02, 'y': 0.0, 'yaw': 0.0}, history, [0.0, .25, .9])
        for angle, distance in result:
            self.assertAlmostEqual(angle, 0.0)
            self.assertAlmostEqual(distance, 1.98)

    def test_unmatched_moving_scan_cannot_erase_confirmed_walls(self):
        def room_wire(changed=False):
            samples = []
            for degree in range(360):
                angle = math.radians(degree)
                distance = (1.0 if changed else min(
                    3.0 / max(.001, abs(math.cos(angle))),
                    2.0 / max(.001, abs(math.sin(angle)))))
                samples.append(round(distance * 4000))
            return b''.join(packet(samples[index:index+60], first=index*64,
                                    last=(index+59)*64, ct=101 if index == 0 else 0)
                            for index in range(0, 360, 60))

        state = ViewerState()
        for timestamp in (1.0, 1.1, 1.2, 1.3):
            state.feed_lidar(room_wire(), timestamp=timestamp)
        self.assertGreaterEqual(len(state.grid.reference_points({'x': 0, 'y': 0})), 30)
        event = {'left': .2, 'right': .2, 'fault': 0, 'imu_ready': False}
        state.feed_vehicle(dict(event, timestamp=1.35))
        state.feed_vehicle(dict(event, timestamp=1.45))
        state.feed_lidar(room_wire(changed=True), timestamp=1.5)
        before = state.grid.ros_data()['data']
        anchor = dict(state.previous_odom_pose)
        state.feed_vehicle(dict(event, timestamp=1.6))
        state.feed_lidar(packet([4000], ct=101), timestamp=1.6)
        self.assertEqual(state.grid.ros_data()['data'], before)
        self.assertEqual(state.previous_odom_pose, anchor)
        self.assertEqual(state.mapping_status, 'unmatched')
        # Losing all nearby landmarks must not re-enable map bootstrap.
        with state.lock:
            state.pose_history = [(1.7, {'x': 30.0, 'y': 0.0, 'yaw': 0.0})]
        state.feed_lidar(room_wire(changed=True), timestamp=1.8)
        state.feed_lidar(packet([4000], ct=101), timestamp=1.9)
        self.assertEqual(state.grid.ros_data()['data'], before)
        self.assertEqual(state.previous_odom_pose, anchor)
        self.assertEqual(state.mapping_status, 'unmatched')

    def test_pivot_is_not_frozen_when_measured_wheels_round_to_zero(self):
        state = ViewerState()
        event = {'left': 0.0, 'right': 0.0, 'target_left': -.05,
                 'target_right': .05, 'fault': 0, 'imu_ready': True}
        state.feed_vehicle(dict(event, timestamp=1.0, yaw=0.0))
        state.feed_vehicle(dict(event, timestamp=1.1, yaw=.03))
        self.assertFalse(state.vehicle_stationary)
        self.assertAlmostEqual(state.pose_history[-1][1]['yaw'], .03)

    def test_vehicle_telemetry_updates_estimated_path_and_battery(self):
        state = ViewerState()
        state.feed_vehicle({"timestamp": 1.0, "left": .2, "right": .2, "fault": 0,
                            "imu_ready": True, "yaw": 1.2, "battery": 12.4})
        state.feed_vehicle({"timestamp": 1.1, "left": .2, "right": .2, "fault": 0,
                            "imu_ready": True, "yaw": 1.2, "battery": 12.3})
        snapshot = state.snapshot(1.1)
        self.assertEqual(snapshot["battery"], 12.3)
        self.assertAlmostEqual(snapshot["pose"]["yaw"], 0.0)
        self.assertGreater(snapshot["pose"]["x"], 0)

    def test_only_complete_checksum_valid_revolutions_are_shown(self):
        state = ViewerState()
        start = packet([4000, 8000], ct=101)
        state.feed_lidar(start, timestamp=1.0)
        self.assertFalse(state.snapshot(1.0)["scan"])
        tail = bytearray(packet([4000, 8000], first=1, last=2, ct=0))
        tail[-1] ^= 1
        state.feed_lidar(bytes(tail), timestamp=1.1)
        self.assertFalse(state.snapshot(1.1)["scan"])
        state.feed_lidar(packet([4000, 8000], first=2, last=3, ct=0), timestamp=1.2)
        state.feed_lidar(packet([4000, 8000], first=0, last=64, ct=101), timestamp=1.3)
        snapshot = state.snapshot(1.3)
        self.assertEqual(len(snapshot["scan"]), 4)
        self.assertTrue(snapshot["live"])
        self.assertEqual(snapshot["status"], "connected")

    def test_stale_scan_is_hidden_and_disconnect_is_reported(self):
        state = ViewerState()
        state.scan = [(0.0, 1.0)]
        state.scan_time = 1.0
        state.connected = True
        self.assertFalse(state.snapshot(1.6)["live"])
        self.assertEqual(state.snapshot(1.6)["scan"], [])
        state.set_disconnected("serial unplugged")
        self.assertEqual(state.snapshot(1.6)["status"], "disconnected")
        self.assertEqual(state.snapshot(1.6)["error"], "serial unplugged")

    def test_vehicle_uart_is_rejected_as_lidar(self):
        with mock.patch("lidar_viewer.glob.glob", return_value=[
                "/dev/serial/by-id/usb-1a86_USB_Serial"]), \
             mock.patch("lidar_viewer.os.path.realpath", side_effect=lambda path:
                        "/dev/ttyUSB0" if "1a86" in path else path):
            with self.assertRaisesRegex(ValueError, "UART xe"):
                select_lidar_port("/dev/ttyUSB0")

    def test_http_serves_map_page_and_read_only_state(self):
        viewer = lidar_viewer.LidarViewer(view_port=0)
        server = viewer.make_server("127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(base + "/", timeout=2) as response:
                self.assertIn(b"AGV", response.read())
            with urlopen(base + "/api/state", timeout=2) as response:
                state = json.loads(response.read())
            self.assertEqual(state["status"], "disconnected")
            self.assertEqual(state["map"]["width"], 320)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_terminal_starts_browser_view_and_forwards_vehicle_events(self):
        calls = []

        class FakeViewer:
            url = "http://127.0.0.1:8765"

            def __init__(self, lidar, port):
                calls.append(("init", lidar, port))

            def start(self):
                calls.append(("start",))

            def feed_vehicle(self, event):
                calls.append(("event", event))

            def stop(self):
                calls.append(("stop",))

        event = {"timestamp": 1.0, "left": .2, "right": .2, "fault": 0,
                 "imu_ready": True, "yaw": 1.1, "battery": 12.0}
        output = io.StringIO()
        with mock.patch.object(terminal_session, "LidarViewer", FakeViewer), \
             mock.patch.object(terminal_session.serial_keyboard, "main",
                               side_effect=lambda args, event_sink:
                               (event_sink(event), 0)[1]), redirect_stdout(output):
            self.assertEqual(terminal_session.main([
                "--lidar-port", "/dev/ttyUSB2", "--view-port", "8766",
                "--port", "/dev/ttyUSB1"]), 0)
        self.assertIn(("init", "/dev/ttyUSB2", 8766), calls)
        self.assertIn(("event", event), calls)
        self.assertIn("http://127.0.0.1:8765", output.getvalue())

    def test_filter_scan_points_removes_far_noise_spikes_and_out_of_range(self):
        from lidar_viewer import filter_scan_points
        # Create a 360-sample room at 2.0m distance with 1 deg resolution
        room = [(float(deg), 2.0) for deg in range(360)]
        # Inject an isolated noise ray shooting far out to 7.8m at 45 deg
        room[45] = (45.0, 7.8)
        # Inject an out-of-range ray (> 8.0m) at 120 deg
        room[120] = (120.0, 9.5)
        # Inject a valid close obstacle at 200 deg (0.8m)
        room[200] = (200.0, 0.8)

        filtered = filter_scan_points(room, max_range=8.0)
        filtered_angles = {angle for angle, _ in filtered}
        filtered_dict = dict(filtered)

        # Noise ray at 45 deg shooting far out must be removed
        self.assertNotIn(45.0, filtered_angles)
        # Out-of-range ray at 120 deg must be removed
        self.assertNotIn(120.0, filtered_angles)
        # Close obstacle at 200 deg must be kept
        self.assertIn(200.0, filtered_angles)
        self.assertAlmostEqual(filtered_dict[200.0], 0.8)
        # Normal room wall at 44 deg and 46 deg must be kept
        self.assertIn(44.0, filtered_angles)
        self.assertIn(46.0, filtered_angles)
        self.assertAlmostEqual(filtered_dict[44.0], 2.0)
        self.assertAlmostEqual(filtered_dict[46.0], 2.0)


if __name__ == "__main__":
    unittest.main()
