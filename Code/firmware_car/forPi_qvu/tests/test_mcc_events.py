import tempfile
import unittest
import queue
import threading
from unittest.mock import patch
from pathlib import Path

import numpy as np
import mcc_offline as offline
import realtime_mcc as realtime


class MeasurementTests(unittest.TestCase):
    def test_primary_runs_before_independent_lse_on_every_event(self):
        anchors = {f'0x{key}': offline.ANCHORS[i] for i, key in enumerate(offline.ANCHOR_IDS)}
        for name in realtime.ALL_ALGOS:
            rt = realtime.RealtimeTracker(name, anchors)
            if name == 'LSE':
                self.assertIs(rt.core, rt.lse_core)
                with patch.object(rt.core, 'step', wraps=rt.core.step) as step:
                    rt.process_measurement(1., '0x1001', 5000., 0., 0.)
                    self.assertEqual(step.call_count, 1)
                continue

            self.assertIsNot(rt.core, rt.lse_core)
            self.assertFalse(np.shares_memory(rt.core.ranges, rt.lse_core.ranges))
            calls = []
            primary_step, lse_step = rt.core.step, rt.lse_core.step

            def primary(*args):
                calls.append('primary')
                return primary_step(*args)

            def reference(*args):
                calls.append('LSE')
                return lse_step(*args)

            expected_lse = realtime.LSETracker()
            with patch.object(rt.core, 'step', side_effect=primary), patch.object(rt.lse_core, 'step', side_effect=reference):
                for i, aid in enumerate([0, 1, 2, 3, 0]):
                    raw = 5000.+i*100.
                    _, pos_lse, _ = rt.process_measurement(1.+i*.02, f'0x{offline.ANCHOR_IDS[aid]}', raw, 0., 0.)
                    expected = expected_lse.step(.02, aid, rt.project_3d_to_2d(raw), 0., 0.)
                    np.testing.assert_allclose(pos_lse, expected)
                    self.assertEqual(calls[-2:], ['primary', 'LSE'])
                    self.assertEqual(np.isfinite(pos_lse).all(), i >= 3)
            self.assertEqual(len(calls), 10)

    def test_named_columns_and_legacy_rejection(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory)/'data.csv'
            path.write_text('timestamp,X_MCCUKF_mm,robot_deg,anchor_id,range_raw_3d,robot_v\n'
                            '10,999,30,0x1002,5000,100\n'
                            '11,999,30,unknown,5000,100\n')
            rows = offline.load_measurements(path)
            self.assertEqual(len(rows), 1)
            ts, aid, distance, v, theta = rows[0]
            self.assertEqual((ts, aid, v, theta), (10, 1, 100, -30))
            self.assertAlmostEqual(distance, offline.slant_to_ground(5000))
            path.write_text('timestamp,d1,d2,d3,d4,v,theta\n0,1,2,3,4,0,0\n')
            with self.assertRaises(ValueError):
                offline.load_measurements(path)

    def test_realtime_and_offline_update_each_measurement(self):
        anchors = {f'0x{key}': offline.ANCHORS[i] for i, key in enumerate(offline.ANCHOR_IDS)}
        # Repeated anchor, missing anchor, equal timestamp, heading wrap, outlier.
        events = [(10, 0, 5000, 100, 179), (10, 0, 5050, 100, -179),
                  (10.03, 2, 6000, 150, -178), (10.07, 0, 18000, 0, 170)]
        for name in realtime.ALL_ALGOS:
            if name == 'LSE':
                continue
            rt = realtime.RealtimeTracker(name, anchors)
            tracker = getattr(offline, realtime.TRACKERS[name].__name__)()
            prev = None
            for ts, aid, raw, v, deg in events:
                pos, _, _ = rt.process_measurement(ts, f'0x{offline.ANCHOR_IDS[aid]}', raw, v, deg)
                expected = tracker.step(ts-prev if prev else .05, aid, offline.slant_to_ground(raw), v, offline.wrap_deg(-deg))
                np.testing.assert_allclose(pos, expected, atol=1e-7)
                self.assertTrue(np.isfinite(pos).all())
                prev = ts
            self.assertFalse(np.isfinite(tracker.ranges[1]))
            self.assertEqual(len(tracker.history[2]), 1)

    def test_error_analysis_keeps_each_measurement(self):
        import error_analysis
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory)/'result.csv'
            path.write_text('timestamp,elapsed_sec,X_MCCUKF_mm,Y_MCCUKF_mm,robot_v,robot_deg,anchor_id,range_raw_3d\n'
                            '1,0,100,200,0,0,0x1001,3000\n'
                            '2,1,100,200,0,0,0x1002,3000\n')
            self.assertEqual(error_analysis.parse_log(path).shape, (2, 2))
            path = Path(directory)/'result.txt'
            path.write_text('[MCCUKF] x=100.00  y=200.00\n'*2)
            self.assertEqual(error_analysis.parse_log(path).shape, (2, 2))

    def test_offline_reader_does_not_drop_ranges(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory)/'data.csv'
            path.write_text('timestamp,anchor_id,range_raw_3d,robot_v,robot_deg\n' +
                            ''.join(f'{i},0x1001,5000,0,0\n' for i in range(20)))
            data_queue = queue.Queue(maxsize=1)
            stop = threading.Event()
            thread = threading.Thread(target=offline.data_reader, args=(path, data_queue, 0, stop), daemon=True)
            thread.start()
            timestamps = []
            while True:
                item = data_queue.get(timeout=5)
                if item is None:
                    break
                timestamps.append(item[0])
            thread.join(timeout=5)
            self.assertEqual(timestamps, list(range(20)))
            self.assertFalse(thread.is_alive())

    def test_jit_matches_python(self):
        import jit_trackers
        rows = np.array([(i*.02, [0, 0, 2, 3, 1][i % 5], 4000.+i*3, 80., 179. if i % 2 else -179.) for i in range(25)])
        for name, cls, run in jit_trackers._build_checks(offline, rows):
            tracker = cls()
            expected = np.array([tracker.step(.05 if i == 0 else rows[i, 0]-rows[i-1, 0], int(row[1]), *row[2:]) for i, row in enumerate(rows)])
            np.testing.assert_allclose(run(), expected, atol=1e-3, rtol=1e-5, err_msg=name)


if __name__ == '__main__':
    unittest.main()
