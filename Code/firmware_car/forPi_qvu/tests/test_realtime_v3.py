import math
import unittest
import numpy as np

import realtime_mccV3 as realtime
from mcc_events_v3 import EventTracker


ANCHORS = np.array([[0., 0.], [0., 8800.], [4000., 8800.], [4000., 0.]])
SETUP = {f'0x100{i+1}': a for i, a in enumerate(ANCHORS)}


def filter_at_known_position(mode=2, bandwidth=10000.):
    core = EventTracker(ANCHORS, mode, [1., 1., .01, 1e-6], 4.,
                        bw=bandwidth, limits=(1., 20.))
    core.initialized = True
    core.x = np.array([1000., 0., 0., 0.])
    core.P = np.diag([100., 100., 1., 1e-6])
    return core


class RealtimeV3Tests(unittest.TestCase):
    def test_prefit_error_controls_same_step_fading(self):
        factors = []
        for error in [0., 20., 50.]:
            core = filter_at_known_position()
            core._update_range(0, 1000.+error)
            factors.append(core._adapt_lam)
        self.assertEqual(factors[0], 1.)
        self.assertLess(factors[0], factors[1])
        self.assertLess(factors[1], factors[2])

    def test_innovation_energy_uses_prior_not_posterior_residual(self):
        core = filter_at_known_position()
        core._update_range(0, 1020.)
        posterior = 1020.-np.linalg.norm(core.x[:2])
        self.assertAlmostEqual(core._innovation_energy[0], core.last_innovation**2)
        self.assertGreater(core._innovation_energy[0], posterior**2)

    def test_saturated_outlier_changes_neither_state_covariance_nor_energy(self):
        core = filter_at_known_position(bandwidth=50.)
        before_x, before_p = core.x.copy(), core.P.copy()
        core._update_range(0, 10000.)
        np.testing.assert_array_equal(core.x, before_x)
        np.testing.assert_array_equal(core.P, before_p)
        self.assertFalse(core._energy_ready[0])
        self.assertEqual(core._adapt_lam, 1.)

    def test_gaussian_limit_matches_ukf_when_fading_is_disabled(self):
        robust = filter_at_known_position(bandwidth=1e15)
        robust.limits = (1., 1.)
        ordinary = filter_at_known_position(mode=1)
        robust._update_range(0, 1020.)
        ordinary._update_range(0, 1020.)
        np.testing.assert_allclose(robust.x, ordinary.x, atol=1e-9)
        np.testing.assert_allclose(robust.P, ordinary.P, atol=1e-9)

    def test_duplicate_timestamps_add_no_process_noise(self):
        for mode in [0, 1, 2, 3, 4]:
            core = filter_at_known_position(mode)
            before = core.P.copy()
            core._predict(0.)
            np.testing.assert_array_equal(before, core.P)

    def test_repeated_imu_sample_is_used_only_once(self):
        tracker = realtime.RealtimeTracker('SF-MCCUKF', SETUP, theta_sign=1.)
        pos = np.array([1000., 1000.])
        distances = np.sqrt(np.sum((ANCHORS-pos)**2, axis=1)+1200.**2)
        for i in range(8):
            tracker.process_measurement(i*.01, list(SETUP)[i%4], distances[i%4], 0., 179., imu_timestamp=1.)
        self.assertEqual(tracker.core.imu_updates, 1)
        tracker.process_measurement(.09, '0x1001', distances[0], 0., -179., imu_timestamp=2.)
        self.assertEqual(tracker.core.imu_updates, 2)
        self.assertLess(abs(realtime.wrap_rad(tracker.core.x[3]-math.pi)), math.radians(5.))

    def test_all_algorithms_initialize_without_fake_position_and_remain_psd(self):
        for name in realtime.ALL_ALGOS:
            tracker = realtime.RealtimeTracker(name, SETUP, theta_sign=1.)
            for i in range(160):
                pos = np.array([1000.+i*.2, 1000.])
                aid = i%4
                distance = np.sqrt(np.sum((ANCHORS[aid]-pos)**2)+1200.**2)
                result, _, _ = tracker.process_measurement(i*.01, list(SETUP)[aid], distance, 20., 0.)
                if i < 3:
                    self.assertTrue(np.isnan(result).all(), name)
                else:
                    self.assertTrue(np.isfinite(result).all(), name)
                self.assertGreater(np.linalg.eigvalsh(tracker.core.P).min(), 0., name)
            self.assertGreater(tracker.core.x[0], 1010., name)

    def test_gukf_transports_old_measurements_to_current_time(self):
        core = filter_at_known_position(mode=4)
        core.x = np.array([1000., 0., 100., 0.])
        core.elapsed = 0.
        core._gaussian_range(0, 1000.)
        core.x[0] = 1100.
        core.elapsed = 1.
        self.assertAlmostEqual(core._gaussian_range(0, 1100.), 1100., places=8)


if __name__ == '__main__':
    unittest.main()
