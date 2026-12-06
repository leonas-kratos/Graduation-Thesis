import ast
import hashlib
import logging
import math
from pathlib import Path
import unittest

import numpy as np
import realtime_mccV2 as realtime


ANCHORS = {'0x1001': np.array([0., 0.]), '0x1002': np.array([0., 8800.]),
           '0x1003': np.array([4000., 8800.]), '0x1004': np.array([4000., 0.])}


def cycle(tracker, timestamp, heading, position=(1000., 1000.), speed=0.):
    for i, key in enumerate(ANCHORS):
        distance = np.sqrt(np.sum((ANCHORS[key]-position)**2)+1400.**2)
        result = tracker.process_measurement(timestamp+i*.01, key, distance, speed, heading)
    return result[0]


class RealtimeV2Tests(unittest.TestCase):
    def test_all_algorithms_produce_finite_positions(self):
        for name in realtime.ALL_ALGOS:
            tracker = realtime.RealtimeTracker(name, ANCHORS, theta_sign=1.)
            for k in range(15):
                pos = cycle(tracker, k*.04, 90.)
            self.assertTrue(np.isfinite(pos).all(), name)
            self.assertLess(np.linalg.norm(pos-[1000., 1000.]), 5., name)

    def test_absolute_heading_is_initialized_and_wraps_without_full_turn(self):
        for name in realtime.USES_IMU:
            tracker = realtime.RealtimeTracker(name, ANCHORS, theta_sign=1.)
            for k in range(5):
                pos = cycle(tracker, k*.04, 179.)
                self.assertTrue(np.isnan(pos).all())
            self.assertTrue(tracker.initialized)
            core = tracker.core.core
            self.assertAlmostEqual(core.x[4], math.radians(179.))
            self.assertEqual(core.x[3], 0.)
            pos = cycle(tracker, .2, -179.)
            self.assertTrue(np.isfinite(pos).all())
            self.assertLess(abs(realtime.wrap_rad(core.x[4]-math.pi)), math.radians(5.))

    def test_yaw_is_an_angle_not_an_integrated_rate(self):
        for name in realtime.USES_IMU:
            tracker = realtime.RealtimeTracker(name, ANCHORS, theta_sign=1.)
            for k in range(80):
                cycle(tracker, k*.04, 90.)
            theta = tracker.core.core.x[4]
            self.assertLess(abs(realtime.wrap_rad(theta-math.pi/2)), math.radians(1.))

    def test_batch_barrier_and_no_fake_initial_position(self):
        tracker = realtime.RealtimeTracker('LSE', ANCHORS)
        for key in ['0x1001', '0x1001', '0x1002', '0x1003']:
            p, _, _ = tracker.process_measurement(1., key, 5000., 0., 0.)
            self.assertTrue(np.isnan(p).all())
        p, _, _ = tracker.process_measurement(1., '0x1004', 5000., 0., 0.)
        held = p.copy()
        p, _, _ = tracker.process_measurement(1.02, '0x1001', 7000., 0., 0.)
        np.testing.assert_array_equal(p, held)

    def test_pure_uwb_matches_offline_source_and_ignores_heading(self):
        path = Path(realtime.__file__).with_name('mcc_offlineV2.py')
        tree = ast.parse(path.read_text())
        # Load numerical source definitions only, without importing its GUI.
        selected = [node for node in tree.body if isinstance(node, (ast.Assign, ast.FunctionDef, ast.ClassDef))
                    and (isinstance(node, ast.Assign)
                         or getattr(node, 'name', '') in ['lse_weighted', 'LSETracker', 'MCCUKFTracker'])]
        namespace = {'np': np, 'math': math, 'logging': logging, 'log': logging.getLogger('reference')}
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
        namespace['ANCHORS'] = np.array(list(ANCHORS.values()))
        for label in ['LSE', 'MCCUKF']:
            tracker = realtime.RealtimeTracker(label, ANCHORS)
            reference = namespace[label+'Tracker']()
            for k in range(20):
                pos = np.array([1000.+k*2., 1000.])
                actual = cycle(tracker, k*.04, 170., pos, 900.)
                distances = np.linalg.norm(namespace['ANCHORS']-pos, axis=1)
                expected = reference.step(.05 if k == 0 else .04, distances, -900., -170.)
                np.testing.assert_allclose(actual, expected, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
