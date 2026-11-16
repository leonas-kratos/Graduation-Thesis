import math
import unittest

from lidar_core import PathEstimator, ScanAssembler, laser_scan_fields
from test_lidar_packets import packet


class LidarRosCoreTests(unittest.TestCase):
    def test_commanded_pivot_keeps_imu_yaw_when_encoders_round_to_zero(self):
        path = PathEstimator()
        event = {'left': 0.0, 'right': 0.0, 'target_left': -.05,
                 'target_right': .05, 'fault': 0, 'imu_ready': True}
        for timestamp, yaw in ((1.0, 0.0), (1.05, .003), (1.1, .006)):
            path.update(dict(event, timestamp=timestamp, yaw=yaw))
        self.assertAlmostEqual(path.snapshot(1.1)['pose']['yaw'], .006)
        self.assertEqual(path.snapshot(1.1)['pose']['x'], 0.0)

    def test_complete_scan_preserves_timing_gaps_from_zero_returns(self):
        assembler = ScanAssembler()
        raw = packet([4000, 0, 4000, 0, 4000], first=0, last=180*64, ct=101)
        assembler.feed(raw)
        assembler.feed(packet([4000], ct=101))
        self.assertEqual(getattr(assembler, 'completed_phases', []), [0.0, .25, .5])

    def test_capture_time_accounts_for_trailing_uart_packets(self):
        assembler = ScanAssembler()
        marker = packet([4000], ct=101)
        assembler.feed(marker, timestamp=1.0)
        assembler.feed(marker + packet([4000], ct=0), timestamp=1.2)
        # Two 12-byte packets at 115200 baud occupy 2.083333 ms.
        self.assertAlmostEqual(assembler.completed_time, 1.1979166666666667)
        self.assertAlmostEqual(assembler.completed_duration, .19895833333333335)

    def test_scan_angles_and_ranges_follow_packet_order(self):
        scan = laser_scan_fields([(0.0, 1.0), (90.0, 2.0), (359.9, 3.0)])
        self.assertEqual(scan["angle_min"], 0.0)
        self.assertAlmostEqual(scan["angle_increment"], math.tau / 3600)
        self.assertEqual(scan["ranges"][0], 1.0)
        self.assertEqual(scan["ranges"][900], 2.0)
        self.assertAlmostEqual(scan["ranges"][3599], 3.0)
        self.assertEqual(len(scan["ranges"]), 3600)

    def test_incomplete_revolution_is_not_published(self):
        assembler = ScanAssembler()
        self.assertIsNone(assembler.feed(packet([4000], ct=1)))
        self.assertIsNone(assembler.feed(packet([8000], ct=0)))
        complete = assembler.feed(packet([6000], ct=1))
        self.assertEqual([point[1] for point in complete], [1.0, 2.0])
        self.assertAlmostEqual(complete[0][0], 353.2378, places=3)
        self.assertAlmostEqual(complete[1][0], 352.6228, places=3)

    def test_bad_checksum_never_reaches_scan(self):
        assembler = ScanAssembler()
        corrupt = bytearray(packet([4000], ct=1))
        corrupt[-1] ^= 1
        self.assertIsNone(assembler.feed(bytes(corrupt)))
        self.assertIsNone(assembler.feed(packet([8000], ct=1)))

    def test_first_ready_yaw_becomes_map_zero(self):
        path = PathEstimator()
        path.update({"timestamp": 1, "left": 0, "right": 0, "fault": 0,
                     "imu_ready": True, "yaw": 1.4})
        self.assertAlmostEqual(path.snapshot(1)["pose"]["yaw"], 0)
        path.update({"timestamp": 1.1, "left": -.12, "right": .12, "fault": 0,
                     "imu_ready": True, "yaw": 1.5})
        self.assertAlmostEqual(path.snapshot(1.1)["pose"]["yaw"], .1)

    def test_fault_and_stale_telemetry_do_not_create_path_jump(self):
        path = PathEstimator()
        event = {"left": .3, "right": .3, "fault": 0, "imu_ready": False, "yaw": 0}
        for timestamp in (1.0, 1.1):
            path.update(dict(event, timestamp=timestamp))
        self.assertAlmostEqual(path.snapshot(1.1)["pose"]["x"], .03)
        path.update(dict(event, timestamp=2.0))
        self.assertAlmostEqual(path.snapshot(2.0)["pose"]["x"], .03)
        path.update(dict(event, timestamp=2.1))
        self.assertAlmostEqual(path.snapshot(2.1)["pose"]["x"], .06)
        path.update(dict(event, timestamp=2.2, left=0, right=0, fault=1))
        path.update(dict(event, timestamp=2.3))
        self.assertAlmostEqual(path.snapshot(2.3)["pose"]["x"], .09)
        self.assertTrue(path.snapshot(2.9)["stale"])


if __name__ == "__main__":
    unittest.main()
