import json
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import patch

CHECK_ERROR_DIR = Path(__file__).resolve().parent.parent / "hardware" / "car_tools" / "check_error"
if str(CHECK_ERROR_DIR) not in sys.path:
    sys.path.insert(0, str(CHECK_ERROR_DIR))

import auto_return


class RosBridgeTests(unittest.TestCase):
    def test_session_does_not_stop_an_existing_terminal_container(self):
        session = auto_return.RosSession()
        with patch.object(auto_return.subprocess, 'check_output', return_value='agv_ros_lidar\n'), \
                patch.object(auto_return.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'make terminal'):
                session.start('/dev/fake-lidar')
            session.close()
            run.assert_not_called()

    def test_telemetry_reaches_ros_udp_port(self):
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(receiver.close)
        receiver.bind(('127.0.0.1', 18765))
        receiver.settimeout(1)
        session = auto_return.RosSession()
        self.addCleanup(session.close)
        event = dict(timestamp=1, left=0.1, right=0.2, fault=0, imu_ready=False)
        session.feed(event)
        self.assertEqual(json.loads(receiver.recvfrom(2048)[0]), event)

    def test_scan_receiver_uses_latest_packet_and_expires(self):
        reader = auto_return.RosLidarReader(port=0)
        self.addCleanup(reader.stop)
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sender.close)
        address = reader.sock.getsockname()
        sender.sendto(b'invalid', address)
        sender.sendto(json.dumps([[0, 1], [1, 2]]).encode(), address)
        self.assertEqual(reader.get_scan(), [[0, 1], [1, 2]])
        reader.last_scan_time -= 3
        self.assertEqual(reader.get_scan(), [])

    def test_estimator_forwards_telemetry_without_changing_pose(self):
        events = []
        estimator = auto_return.RosPathEstimator(events.append)
        event = dict(timestamp=1.0, left=0.0, right=0.0, fault=0, imu_ready=False)
        estimator.update(event)
        self.assertEqual(events, [event])
        self.assertEqual(estimator.snapshot(1.0)['pose']['x'], 0.0)


if __name__ == '__main__':
    unittest.main()
