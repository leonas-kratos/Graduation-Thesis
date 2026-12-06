import contextlib
import csv
import io
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import mcc_config as config
import mcc_events
import mcc_offline as offline
import realtime_mcc as realtime
import uwb_common


class AdaptiveBandwidthTests(unittest.TestCase):
    def bandwidth(self, speed, distance=5000.0):
        x = np.array([2000., 4400., 0., 0.])
        return mcc_events.speed_adaptive_bandwidth(
            x, np.diag([100., 100., 10., .1]), offline.ANCHORS, 0,
            distance, .01, speed, 25., np.full((4, 32), 10.),
            np.full(4, 32, dtype=np.int64), np.full(4, .04))

    def test_speed_increases_bandwidth_and_reverse_is_symmetric(self):
        self.assertLess(self.bandwidth(0), self.bandwidth(146))
        self.assertLess(self.bandwidth(146), self.bandwidth(292))
        self.assertEqual(self.bandwidth(146), self.bandwidth(-146))

    def test_current_outlier_cannot_widen_its_own_kernel(self):
        self.assertEqual(self.bandwidth(146, 5000), self.bandwidth(146, 50000))

    def test_history_resists_an_isolated_outlier(self):
        x = np.array([2000., 4400., 0., 0.])
        history = np.full((4, 32), 10.)
        counts = np.full(4, 32, dtype=np.int64)
        ages = np.full(4, .04)
        args = (x, np.diag([100., 100., 10., .1]), offline.ANCHORS, 0)
        first = mcc_events.speed_adaptive_bandwidth(
            *args, 50000., .01, 146., 25., history, counts, ages)
        # Keep the same anchor age to isolate the outlier's effect on scale.
        ages[0] = .04
        second = mcc_events.speed_adaptive_bandwidth(
            *args, 5000., .01, 146., 25., history, counts, ages)
        self.assertEqual(first, second)

    def test_no_manual_sf_bandwidth_and_all_parameters_are_shared(self):
        import autotune
        self.assertNotIn('SFMCC_KERN_BW', autotune.COARSE_SPACES['SF-MCCUKF'])
        self.assertFalse(hasattr(realtime, 'SFMCC_KERN_BW'))
        for name, value in vars(config).items():
            if name.startswith(('SFKF_', 'UKF_', 'SFMCC_', 'MCC_', 'GUKF_')):
                self.assertEqual(getattr(realtime, name), value)
                self.assertEqual(getattr(offline, name), value)


class ImuVelocityTests(unittest.TestCase):
    def test_only_imu_updates_fusion_velocity_and_invalid_packets_are_ignored(self):
        stop = threading.Event()
        reader = uwb_common.RobotReader('fake-port', 1500000, stop)
        frames = iter([b'$TEL,99,99,100,12\n', b'$IMU,146,60\n',
                       b'$IMU,nan,70\n', b'$IMU,inf,70\n',
                       b'$IMU,-146,62\n', b'$TEL,99,99,100,12\n'])
        def read():
            try:
                return next(frames)
            except StopIteration:
                stop.set()
                return b''
        serial = MagicMock()
        serial.readline.side_effect = read
        with patch.object(uwb_common.serial, 'Serial', return_value=serial), \
                patch.object(uwb_common.time, 'sleep'):
            reader.run()
        velocity, heading, timestamp = reader.get_latest()
        self.assertEqual((velocity, heading), (-146., 2.))
        self.assertEqual(reader.count, 2)
        self.assertIsNotNone(timestamp)
        self.assertAlmostEqual(uwb_common.DEFAULT_TELEOP_SPEED, .146)

    def test_legacy_conversion_and_new_log_are_not_scaled_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'log.csv'
            path.write_text('timestamp,anchor_id,range_raw_3d,robot_v,robot_deg\n'
                            '1,0x1001,5000,332.31,30\n')
            with patch.object(offline, 'V_SCALE', config.LEGACY_IMU_SPEED_SCALE):
                self.assertAlmostEqual(offline.load_measurements(path)[0][3], 146.)
            path.write_text('timestamp,anchor_id,range_raw_3d,robot_v,robot_deg,robot_v_raw,imu_v_scale\n'
                            '1,0x1001,5000,146,30,332.31,0.439348800819\n')
            self.assertEqual(offline.load_measurements(path)[0][3], 146.)

    def test_cli_csv_logs_actual_filter_speed_and_bandwidth(self):
        class ReplayQueue(queue.Queue):
            def get(self, *args, **kwargs):
                if self.empty():
                    raise KeyboardInterrupt
                return super().get(*args, **kwargs)

        class Reader:
            def __init__(self, filename, fps, out_queue, stop_event):
                self.queue = out_queue
            def start(self):
                for i in range(8):
                    fields = [f'0x100{i%4+1}', str(5000+i)] + ['0']*7 + ['0000']*50
                    self.queue.put((100.+i*.02, ','.join(fields)))
            def get_latest(self):
                return 332.31, 0., 100.
            def join(self, timeout=None):
                pass

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'new.csv'
            argv = ['realtime_mcc.py', '--algo', 'SF-MCCUKF', '--sim', 'fake',
                    '--legacy-imu-speed', '-o', str(path)]
            with patch('sys.argv', argv), patch.object(realtime, 'Queue', ReplayQueue), \
                    patch.object(realtime, 'SimReaderThread', Reader), \
                    patch.object(realtime.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(realtime.main(), 0)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual(float(row['robot_v']), 146.)
                self.assertEqual(float(row['robot_v_raw']), 332.31)
                self.assertGreater(float(row['sfmcc_bw_mm']), 0.)
            self.assertEqual(offline.load_measurements(path)[0][3], 146.)


if __name__ == '__main__':
    unittest.main()
