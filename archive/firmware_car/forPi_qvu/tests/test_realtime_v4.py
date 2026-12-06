import hashlib
import json
import unittest
from pathlib import Path
import numpy as np
import realtime_mcc as v1
import realtime_mccV4 as v4

ANCHORS = {f'0x100{i+1}': np.array(p, dtype=float) for i, p in enumerate(
    [(0, 0), (0, 8800), (4000, 8800), (4000, 0)])}


def event(i):
    key = list(ANCHORS)[i % 4]
    position = np.array([1000.+i*.2, 1000.])
    distance = np.sqrt(np.sum((position-ANCHORS[key])**2)+1200.**2)
    return key, distance


class RealtimeV4Tests(unittest.TestCase):
    def test_all_sf_states_are_independent_of_measured_speed(self):
        for name in v4.USES_IMU:
            a = v4.RealtimeTracker(name, ANCHORS)
            b = v4.RealtimeTracker(name, ANCHORS)
            for i in range(240):
                key, distance = event(i)
                a.process_measurement(i*.01, key, distance, 0., 0.)
                b.process_measurement(i*.01, key, distance, [146., -5000., 1e6][i % 3], 0.)
                np.testing.assert_array_equal(a.core.x, b.core.x)
                np.testing.assert_array_equal(a.core.P, b.core.P)
            self.assertTrue(np.isfinite(a.core.x).all())
            self.assertGreater(abs(a.core.x[2]), .1, name)

    def test_heading_still_updates_all_sf(self):
        for name in v4.USES_IMU:
            a = v4.RealtimeTracker(name, ANCHORS, theta_sign=1.)
            b = v4.RealtimeTracker(name, ANCHORS, theta_sign=1.)
            key, distance = event(0)
            a.process_measurement(1., key, distance, 0., 0.)
            b.process_measurement(1., key, distance, 0., 90.)
            self.assertGreater(abs(b.core.x[3]-a.core.x[3]), .001, name)

    def test_pure_uwb_algorithms_and_parameters_match_v1(self):
        for name in ['LSE', 'MCCUKF', 'GUKF']:
            a = v1.RealtimeTracker(name, ANCHORS)
            b = v4.RealtimeTracker(name, ANCHORS)
            for i in range(80):
                key, distance = event(i)
                p, lse, _ = a.process_measurement(i*.01, key, distance, 146., 30.)
                q, reference, _ = b.process_measurement(i*.01, key, distance, 146., 30.)
                np.testing.assert_array_equal(p, q)
                np.testing.assert_array_equal(lse, reference)
        for name in vars(v1):
            if name.startswith(('SFKF_', 'UKF_', 'SFMCC_', 'MCC_', 'GUKF_')):
                self.assertEqual(getattr(v1, name), getattr(v4, name), name)


if __name__ == '__main__':
    unittest.main()
