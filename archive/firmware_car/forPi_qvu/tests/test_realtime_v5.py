import unittest
from unittest.mock import patch
import numpy as np
import realtime_mcc as v1
import realtime_mccV5 as v5


class RealtimeV5Tests(unittest.TestCase):
    def test_non_lse_selection_never_constructs_or_runs_lse(self):
        anchors = {f'0x100{i+1}': np.array(a, dtype=float) for i, a in enumerate(
            [(0, 0), (0, 8800), (4000, 8800), (4000, 0)])}
        with patch.object(v5, 'LSETracker', side_effect=AssertionError('Unexpected LSE construction')):
            for name in v5.ALL_ALGOS:
                if name == 'LSE':
                    continue
                tracker = v5.RealtimeTracker(name, anchors)
                with patch.object(tracker.core, 'step', wraps=tracker.core.step) as step:
                    for i in range(5):
                        _, reference, _ = tracker.process_measurement(i*.01, list(anchors)[i%4], 5000., 0., 0.)
                        self.assertIsNone(reference)
                    self.assertEqual(step.call_count, 5)

    def test_reference_anchor_linear_solution_with_noise_and_translated_origin(self):
        anchors = np.array([[500., 700.], [500., 9500.], [4500., 9500.], [4500., 700.]])
        setup = {f'0x100{i+1}': a for i, a in enumerate(anchors)}
        ranges = np.linalg.norm(anchors-[1300., 1100.], axis=1)+[40., -30., 60., -20.]
        tracker = v5.RealtimeTracker('LSE', setup)
        for i, key in enumerate(setup):
            raw = np.sqrt(ranges[i]**2+1200.**2)
            pos, reference, _ = tracker.process_measurement(i*.01, key, raw, 999., 90.)
            if i < 3:
                self.assertTrue(np.isnan(pos).all())
        A = 2*(anchors[1:]-anchors[0])
        b = ranges[0]**2-ranges[1:]**2+(anchors[1:]**2).sum(1)-(anchors[0]**2).sum()
        expected = np.linalg.lstsq(A, b, rcond=None)[0]
        np.testing.assert_allclose(pos, expected, atol=1e-9)
        np.testing.assert_array_equal(pos, reference)
        # Repeated/missing anchors after initialization must not impose a barrier.
        for j, aid in enumerate([0, 0, 2, 1, 3]):
            raw = 5000.+j*100.
            updated, _, _ = tracker.process_measurement(.1+j*.01, list(setup)[aid], raw, 0., 0.)
            ranges[aid] = tracker.project_3d_to_2d(raw)
            b = ranges[0]**2-ranges[1:]**2+(anchors[1:]**2).sum(1)-(anchors[0]**2).sum()
            expected = np.linalg.lstsq(A, b, rcond=None)[0]
            np.testing.assert_allclose(updated, expected, atol=1e-9)
            self.assertFalse(np.array_equal(updated, pos))
            pos = updated.copy()

    def test_every_filter_and_parameter_other_than_lse_is_unchanged(self):
        anchors = {f'0x100{i+1}': np.array(a, dtype=float) for i, a in enumerate(
            [(0, 0), (0, 8800), (4000, 8800), (4000, 0)])}
        for name in v1.ALL_ALGOS:
            if name == 'LSE':
                continue
            old, new = v1.RealtimeTracker(name, anchors), v5.RealtimeTracker(name, anchors)
            for i in range(30):
                args = (i*.01, list(anchors)[i%4], 5000.+i*3., 146., 30.)
                p, _, _ = old.process_measurement(*args)
                q, _, _ = new.process_measurement(*args)
                np.testing.assert_array_equal(p, q)
                np.testing.assert_array_equal(old.core.P, new.core.P)
        for name in vars(v1):
            if name.startswith(('SFKF_', 'UKF_', 'SFMCC_', 'MCC_', 'GUKF_')):
                self.assertEqual(getattr(v1, name), getattr(v5, name), name)


if __name__ == '__main__':
    unittest.main()
