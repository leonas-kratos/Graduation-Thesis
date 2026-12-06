import io
import json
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
        self.assertIn(("stop",), calls)
        self.assertIn("http://127.0.0.1:8765", output.getvalue())


if __name__ == "__main__":
    unittest.main()
