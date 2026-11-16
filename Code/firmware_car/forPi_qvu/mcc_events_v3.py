"""Independent realtime V3 filters. Units: mm, seconds, radians internally.

SF-KF is an EKF; SF-UKF is a UKF. SF-MCCUKF/MCCUKF use pre-fit MCC
weights and bounded covariance fading. Bandwidth is always fixed.
"""
import math
import numpy as np
from uwb_common import solve_lse_full


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def covariance(matrix):
    matrix = (matrix + matrix.T) * .5
    values, vectors = np.linalg.eigh(matrix)
    if values[0] < 1e-10:
        matrix = (vectors * np.maximum(values, 1e-10)) @ vectors.T
    return (matrix + matrix.T) * .5


def fading_factor(energy, spread, effective_r, limits):
    """Match innovation variance to lambda*spread + R, not lambda*Q.

    energy is a causal average of PRE-FIT innovations squared. Rejecting
    outliers before updating that statistic prevents outliers driving fading.
    """
    if spread <= 1e-12:
        return 1.0
    return float(np.clip((energy-effective_r)/spread, limits[0], limits[1]))


class EventTracker:
    reference_dt = .05  # Q is the covariance added over this many seconds.

    def __init__(self, anchors, mode, q, r, rv=1., rt=1., alpha=1e-3,
                 beta=2., kappa=0., bw=1., limits=(1., 1.), sigma=30., window=10):
        self.anchors = np.asarray(anchors, dtype=float).copy()
        self.mode = mode
        self.fusion = mode in (0, 1, 2)
        self.robust = mode in (2, 3)
        self.r, self.rv, self.rt = float(r), float(rv), float(rt)
        self.alpha, self.beta, self.kappa = alpha, beta, kappa
        self.bw = float(bw)
        self.limits = tuple(map(float, limits))
        if (not np.isfinite([self.r, self.rv, self.rt, self.bw, alpha, beta, kappa]).all()
                or min(self.r, self.rv, self.rt, self.bw) <= 0):
            raise ValueError('Measurement variances and bandwidth must be positive')
        if self.robust and not (1. <= self.limits[0] <= self.limits[1]):
            raise ValueError('V3 covariance fading requires 1 <= LAM_MIN <= LAM_MAX')
        self.Q = np.diag(np.asarray(q, dtype=float))
        if not np.isfinite(self.Q).all() or (np.diag(self.Q) < 0).any():
            raise ValueError('Process variances must be finite and nonnegative')
        self.x = np.zeros(len(q))
        self.P = np.diag([500.**2, 500.**2] +
                         ([200.**2, math.radians(45)**2 if self.fusion else 200.**2]
                          if len(q) == 4 else []))
        self.initialized = False
        self.ranges = np.full(len(anchors), np.nan)
        self._adapt_lam = 1.
        self._innovation_energy = np.zeros(len(anchors))
        self._energy_ready = np.zeros(len(anchors), dtype=bool)
        self.history = [[] for _ in anchors]
        self.sigma, self.window = max(float(sigma), 1e-6), max(1, int(window))
        self.elapsed = 0.
        self.imu_fresh = True
        self.imu_available = True
        self.last_innovation = np.nan
        self.last_weight = 1.
        self.last_gain = np.zeros(len(q))
        self.imu_updates = 0

    def _sigma_points(self):
        n = len(self.x)
        scale = self.alpha**2*(n+self.kappa)
        if scale <= 0:
            raise ValueError('Invalid unscented transform parameters')
        root = np.linalg.cholesky(scale*covariance(self.P))
        points = np.vstack([self.x, self.x+root.T, self.x-root.T])
        mean_weights = np.full(2*n+1, .5/scale)
        mean_weights[0] = (scale-n)/scale
        covariance_weights = mean_weights.copy()
        covariance_weights[0] += 1.-self.alpha**2+self.beta
        return points, mean_weights, covariance_weights

    def _difference(self, points, mean):
        delta = points-mean
        if self.fusion:
            delta[..., 3] = (delta[..., 3]+math.pi) % (2*math.pi)-math.pi
        return delta

    def _predict(self, dt):
        if dt == 0:
            return
        noise = self.Q*(dt/self.reference_dt)
        if self.mode == 0:
            c, s = math.cos(self.x[3]), math.sin(self.x[3])
            F = np.eye(4)
            F[0, 2], F[1, 2] = c*dt, s*dt
            F[0, 3], F[1, 3] = -self.x[2]*s*dt, self.x[2]*c*dt
            self.x[:2] += self.x[2]*np.array([c, s])*dt
            self.P = covariance(F @ self.P @ F.T+noise)
            return
        points, wm, wc = self._sigma_points()
        reference = points[0].copy()
        if self.fusion:
            points[:, 0] += points[:, 2]*np.cos(points[:, 3])*dt
            points[:, 1] += points[:, 2]*np.sin(points[:, 3])*dt
        else:
            points[:, :2] += points[:, 2:4]*dt
        mean = wm @ points
        if self.fusion:
            # Local tangent mean avoids cancellation with negative UKF weights.
            mean[3] = wrap(reference[3]+wm @ ((points[:, 3]-reference[3]+math.pi) % (2*math.pi)-math.pi))
        delta = self._difference(points, mean)
        self.x = mean
        self.P = covariance(np.einsum('i,ij,ik->jk', wc, delta, delta)+noise)

    def _update_imu(self, velocity, heading):
        if not self.fusion or not self.imu_fresh:
            return
        for index, measurement, variance in [(2, velocity, self.rv), (3, heading, self.rt)]:
            H = np.zeros(len(self.x)); H[index] = 1.
            residual = measurement-self.x[index]
            if index == 3:
                residual = wrap(residual)
            gain = self.P[:, index]/(self.P[index, index]+variance)
            self.x += gain*residual
            I_KH = np.eye(len(self.x))-np.outer(gain, H)
            self.P = covariance(I_KH @ self.P @ I_KH.T+np.outer(gain, gain)*variance)
        self.x[3] = wrap(self.x[3])
        self.imu_updates += 1

    def _range_moments(self, aid):
        anchor = self.anchors[aid]
        if self.mode == 0:
            delta = self.x[:2]-anchor
            predicted = max(float(np.linalg.norm(delta)), 1e-9)
            H = np.zeros(len(self.x)); H[:2] = delta/predicted
            cross = self.P @ H
            return predicted, max(0., float(H @ cross)), cross
        points, wm, wc = self._sigma_points()
        distances = np.linalg.norm(points[:, :2]-anchor, axis=1)
        predicted = float(wm @ distances)
        dz = distances-predicted
        cross = np.einsum('i,ij,i->j', wc, self._difference(points, self.x), dz)
        spread = max(0., float(wc @ (dz*dz)))
        return predicted, spread, cross

    def _update_range(self, aid, distance):
        predicted, spread, cross = self._range_moments(aid)
        innovation = distance-predicted
        # Freeze the MCC weight before correction: do not let an outlier
        # become an inlier by pulling the estimate towards itself in a loop.
        weight = max(math.exp(-.5*(innovation/self.bw)**2), 1e-4) if self.robust else 1.
        effective_r = self.r/weight
        self.last_innovation, self.last_weight = innovation, weight
        self._adapt_lam = 1.
        if self.robust and weight <= 1e-4:
            # Saturated kernel: reject gross outliers rather than letting
            # a large startup covariance overpower the finite R/weight cap.
            self.last_gain.fill(0.)
            return
        if self.robust and weight > .1:
            if self._energy_ready[aid]:
                self._innovation_energy[aid] = .9*self._innovation_energy[aid]+.1*innovation**2
            else:
                self._innovation_energy[aid] = innovation**2
                self._energy_ready[aid] = True
            factor = fading_factor(self._innovation_energy[aid], spread, effective_r, self.limits)
            self._adapt_lam = factor
            if factor > 1.:
                # Same-step fading applies to the predicted covariance, and
                # range moments are recalculated after covariance inflation.
                self.P = covariance(factor*self.P)
                predicted, spread, cross = self._range_moments(aid)
                innovation = distance-predicted
        denominator = spread+effective_r
        gain = cross/max(denominator, 1e-12)
        self.last_gain = gain.copy()
        self.x += gain*innovation
        self.P = covariance(self.P-np.outer(cross, cross)/max(denominator, 1e-12))
        if self.fusion:
            self.x[3] = wrap(self.x[3])

    def _gaussian_range(self, aid, distance):
        """Causal GUKF smoothing, transporting old ranges to the current time.

        Transport uses the current constant-velocity estimate; this is a
        motion-compensation approximation, not an independent measurement.
        Keep the original R floor rather than claiming independent samples.
        """
        history = self.history[aid]
        history.append((self.elapsed, distance))
        del history[:-self.window]
        anchor = self.anchors[aid]
        current = np.linalg.norm(self.x[:2]-anchor)
        values, weights = [], []
        for j, (timestamp, measured) in enumerate(history):
            past = self.x[:2]-self.x[2:4]*(self.elapsed-timestamp)
            values.append(measured+current-np.linalg.norm(past-anchor))
            weights.append(math.exp(-.5*((len(history)-1-j)/self.sigma)**2))
        return max(1e-9, float(np.dot(values, weights)/np.sum(weights)))

    def step(self, dt, anchor_index, distance, v_mm_s, theta_deg):
        aid = int(anchor_index)
        if not (np.isfinite([dt, distance, v_mm_s, theta_deg]).all() and distance > 0):
            raise ValueError('V3 requires finite time/range/IMU inputs and positive range')
        dt = float(np.clip(dt, 0., .5))
        self.elapsed += dt
        self.ranges[aid] = distance
        if not self.initialized:
            if not np.isfinite(self.ranges).all():
                return np.full(2, np.nan)
            keys = tuple(range(len(self.anchors)))
            position = solve_lse_full(keys, dict(enumerate(self.anchors)), dict(enumerate(self.ranges)))
            if not np.isfinite(position).all():
                return np.full(2, np.nan)
            self.x[:2] = position
            if self.fusion and self.imu_available:
                self.x[2:] = [v_mm_s, wrap(math.radians(theta_deg))]
                self.imu_updates += 1  # initial state consumes this IMU sample
            self.initialized = True
            return self.x[:2].copy()
        self._predict(dt)
        self._update_imu(v_mm_s, math.radians(theta_deg))
        if self.mode == 4:
            distance = self._gaussian_range(aid, distance)
        self._update_range(aid, distance)
        return self.x[:2].copy()

    def step_with_lse(self, dt, anchor_index, distance, v_mm_s, theta_deg, lse_tracker):
        pos = self.step(dt, anchor_index, distance, v_mm_s, theta_deg)
        reference = pos.copy() if lse_tracker is self else lse_tracker.step(dt, anchor_index, distance, v_mm_s, theta_deg)
        return pos, reference

    def get_log_str(self):
        return (f'[{self.label}] x={self.x[0]:.2f} y={self.x[1]:.2f} '
                f'lam={self._adapt_lam:.3f} weight={self.last_weight:.4f} '
                f'innovation={self.last_innovation:.2f}mm')
