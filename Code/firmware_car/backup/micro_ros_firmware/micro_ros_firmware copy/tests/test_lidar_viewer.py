import http.client
import json
import threading
import time
import unittest

from lidar_viewer import ViewerState, make_server, select_lidar_port
from test_lidar_packets import packet


class ViewerTests(unittest.TestCase):
    def test_complete_scan_and_staleness(self):
        state = ViewerState()
        state.feed_lidar(packet([4000], ct=1), now=1)
        state.feed_lidar(packet([8000], ct=0), now=1.1)
        state.feed_lidar(packet([4000], ct=1), now=1.2)
        fresh = state.snapshot(1.3)
        self.assertEqual(fresh["lidar_status"], "connected")
        self.assertEqual(len(fresh["scan"]), 2)
        self.assertEqual(state.snapshot(2.3)["scan"], [])
        self.assertEqual(state.snapshot(2.3)["lidar_status"], "stale")

    def test_invalid_packets_and_disconnection(self):
        state = ViewerState()
        corrupt = bytearray(packet([4000], ct=1))
        corrupt[-1] ^= 1
        state.feed_lidar(bytes(corrupt), now=1)
        self.assertEqual(state.snapshot(1.1)["scan"], [])
        state.set_disconnected("cable removed")
        self.assertEqual(state.snapshot(1.1)["lidar_status"], "disconnected")

    def test_vehicle_port_rejected(self):
        with self.assertRaises(ValueError):
            select_lidar_port("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0")

    def test_read_only_http(self):
        state = ViewerState()
        server = make_server(0, state, host="127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
            connection.request("GET", "/api/state")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn("lidar_status", json.loads(response.read()))
            connection.request("GET", "/")
            self.assertIn(b"canvas", connection.getresponse().read())
            connection.request("POST", "/api/state")
            self.assertEqual(connection.getresponse().status, 405)
            connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)


if __name__ == "__main__":
    unittest.main()
