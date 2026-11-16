"""Realtime-only V2 algorithms ported from mcc_offlineV2.py.
SF state: [x,y,v,omega,theta]; omega is latent, measured input is yaw deg.
R_IMU_THETA copies the numerical source R_IMU_THETA value, now in rad^2.
Only complete sets of four anchors enter these batch algorithms.
"""
import math
import logging
import numpy as np
log = logging.getLogger(__name__)
ANCHORS = np.zeros((4,2))

def wrap_rad(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi

SFKF_Q_XY      = 1e-3

SFKF_Q_V       = 1e-3

SFKF_Q_OMG     = 1e-1

SFKF_Q_THETA   = 1e-3

SFKF_R_UWB     = 500.0

SFKF_R_IMU_V   = 30.0

SFKF_R_IMU_THETA = 30.0

UKF_Q_XY        = 1e-3

UKF_Q_V         = 1e-3

UKF_Q_OMG       = 1e-1

UKF_Q_THETA     = 1e-3

UKF_R_IMU_V     = 25.0

UKF_R_IMU_THETA   = 35.0

UKF_R_UWB_BASE  = 5.0

UKF_ALPHA       = 1e-3

UKF_BETA        = 2.0

UKF_KAPPA       = 0.0

SFMCC_Q_XY      = 5e-2

SFMCC_Q_V       = 5e-2

SFMCC_Q_OMG     = 1e-1

SFMCC_Q_THETA   = 1e-3

SFMCC_R_IMU_V   = 0.1

SFMCC_R_IMU_THETA = 1.0

SFMCC_R_UWB     = 5.0

SFMCC_KERN_BW   = 40

SFMCC_LAM_MIN   = 1e-2

SFMCC_LAM_MAX   = 20.0

SFMCC_ALPHA     = 1e-3

SFMCC_BETA      = 2.0

SFMCC_KAPPA     = 0.0

MCC_Q_XY        = 5e-2

MCC_Q_VXY       = 5e-1

MCC_R_UWB       = 35.0

MCC_KERN_BW     = 1000

MCC_LAM_MIN     = 1e-2

MCC_LAM_MAX     = 25.0

MCC_ALPHA       = 1e-3

MCC_BETA        = 2.0

MCC_KAPPA       = 0.0

def lse_weighted(distances: np.ndarray,
                 weights: np.ndarray) -> np.ndarray:
    """Weighted Least Squares từ 4 anchor. Trả về [x, y] hoặc [nan, nan]."""
    x0, y0 = ANCHORS[0]; d0 = distances[0]; w0 = weights[0]
    rows, b, w = [], [], []
    for i in range(1, 4):
        xi, yi = ANCHORS[i]; di = distances[i]
        rows.append([2*(xi-x0), 2*(yi-y0)])
        b.append((d0**2 - di**2) - (x0**2 - xi**2) - (y0**2 - yi**2))
        w.append(min(weights[i], w0))
    A = np.array(rows); bv = np.array(b); W = np.diag(w)
    try:
        pos, *_ = np.linalg.lstsq(A.T @ W @ A, A.T @ W @ bv, rcond=None)
        return pos
    except Exception:
        return np.array([np.nan, np.nan])

class LSETracker:
    def __init__(self):
        self._last = np.array([np.nan, np.nan])

    def step(self, dt: float, distances: np.ndarray,
             v_mm_s: float, theta_deg: float) -> np.ndarray:
        pos = lse_weighted(distances, np.ones(4))
        if not np.any(np.isnan(pos)):
            self._last = pos.copy()
        return self._last.copy()

    def get_log_str(self) -> str:
        return (f"[LSE]      x={self._last[0]:.0f}  y={self._last[1]:.0f}")

class SFKFTracker:
    N = 5   # [x, y, v, omega, theta]

    def __init__(self):
        self.x = np.zeros(self.N)
        self.P = np.diag([500.**2, 500.**2, 200.**2, math.radians(30)**2, math.radians(45)**2])
        self.Q = np.diag([SFKF_Q_XY, SFKF_Q_XY, SFKF_Q_V, SFKF_Q_OMG, SFKF_Q_THETA])
        self.R_uwb = np.eye(2) * SFKF_R_UWB
        self.R_v   = np.array([[SFKF_R_IMU_V]])
        self.R_theta = np.array([[SFKF_R_IMU_THETA]])

        self._last_heading = 0.0
        self.initialized = False
        self._lse_buf: list = []

    def _F_and_predict(self, dt: float):
        x, y, v, omega, theta = self.x
        c = math.cos(theta)
        s = math.sin(theta)
        
        # Phi tuyến hóa việc cập nhật trạng thái trực tiếp
        self.x[0] = x + v * c * dt
        self.x[1] = y + v * s * dt
        self.x[2] = v
        self.x[3] = omega
        self.x[4] = theta + omega * dt
        
        # Ma trận Jacobian F dùng cho lan truyền sai số P
        F = np.array([
            [1, 0, c*dt, 0, -v*s*dt],
            [0, 1, s*dt, 0,  v*c*dt],
            [0, 0, 1,    0,  0     ],
            [0, 0, 0,    1,  0     ],
            [0, 0, 0,    dt, 1     ],
        ], dtype=float)
        return F

    @staticmethod
    def _reg(P: np.ndarray) -> np.ndarray:
        return (P + P.T) / 2 + np.eye(5) * 1e-9

    def step(self, dt: float, distances: np.ndarray,
             v_mm_s: float, theta_deg: float) -> np.ndarray:
        self._last_heading = theta_deg

        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), 0., 0., math.radians(theta_deg)])
                    self.P = np.diag([300.**2, 300.**2, 100.**2, math.radians(20)**2, math.radians(20)**2])
                    self.initialized = True
                    self._lse_buf.clear()
                    log.info(f"[SF-KF] init: pos=({self.x[0]:.0f},{self.x[1]:.0f})")
            return np.array([np.nan, np.nan])

        dt = max(1e-4, min(dt, 0.5))

        # ── PREDICT ──
        F = self._F_and_predict(dt)
        self.P = F @ self.P @ F.T + self.Q

        # ── UPDATE 1: Gyro → omega ──
        theta_rad = math.radians(theta_deg)
        H_theta     = np.array([[0., 0., 0., 0., 1.]])
        innov_theta = np.array([wrap_rad(theta_rad - self.x[4])])
        S_theta     = H_theta @ self.P @ H_theta.T + self.R_theta
        K_theta     = self.P @ H_theta.T @ np.linalg.inv(S_theta)
        self.x    = self.x + K_theta @ innov_theta.ravel()
        self.P    = (np.eye(self.N) - K_theta @ H_theta) @ self.P

        # ── UPDATE 2: UWB → LSE → [x, y] ──
        pos_lse = lse_weighted(distances, np.ones(4))
        if not np.any(np.isnan(pos_lse)):
            H_pos       = np.array([[1., 0., 0., 0., 0.],
                                    [0., 1., 0., 0., 0.]])
            innov       = pos_lse - H_pos @ self.x
            S           = H_pos @ self.P @ H_pos.T + self.R_uwb
            K           = self.P @ H_pos.T @ np.linalg.inv(S)
            self.x      = self.x + K @ innov
            self.P      = (np.eye(self.N) - K @ H_pos) @ self.P

        # ── UPDATE 3: Encoder → v ──
        H_v       = np.array([[0., 0., 1., 0., 0.]])
        innov_v   = np.array([v_mm_s]) - H_v @ self.x
        S_v       = H_v @ self.P @ H_v.T + self.R_v
        K_v       = self.P @ H_v.T @ np.linalg.inv(S_v)
        self.x    = self.x + K_v @ innov_v.ravel()
        self.P    = (np.eye(self.N) - K_v @ H_v) @ self.P

        self.P = self._reg(self.P)
        self.x[4] = wrap_rad(self.x[4])
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        th_deg = math.degrees(self.x[4])
        return (f"[SF-KF]    x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={self.x[2]:.1f}mm/s  yaw={self._last_heading:.1f}deg  th={th_deg:.1f}deg")

class SFUKFTracker:
    N = 5  # [x, y, v, omega, theta]

    def __init__(self):
        n   = self.N
        lam = UKF_ALPHA**2 * (n + UKF_KAPPA) - n
        self._lam = lam

        self.Wm    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wc    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = lam / (n + lam) + (1.0 - UKF_ALPHA**2 + UKF_BETA)

        self.x      = np.zeros(n)
        self.P      = np.diag([500.**2, 500.**2, 200.**2, math.radians(30)**2, math.radians(45)**2])
        self.Q      = np.diag([UKF_Q_XY, UKF_Q_XY, UKF_Q_V, UKF_Q_OMG, UKF_Q_THETA])
        self.R_imu  = np.diag([UKF_R_IMU_V, UKF_R_IMU_THETA])

        self.initialized = False
        self._lse_buf: list = []

    def _sigma_points(self) -> np.ndarray:
        n = self.N; lam = self._lam
        try:
            L = np.linalg.cholesky((n + lam) * self.P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky((n + lam) * (self.P + np.eye(n)*1e-6))
        sp      = np.empty((2*n + 1, n))
        sp[0]   = self.x
        for i in range(n):
            sp[i + 1]     = self.x + L[:, i]
            sp[n + i + 1] = self.x - L[:, i]
        return sp

    def _process_sigma(self, sigma: np.ndarray, dt: float) -> np.ndarray:
        xs, ys, vs, ws, th = sigma
        th_new = th + ws * dt
        return np.array([xs + vs * math.cos(th) * dt,
                         ys + vs * math.sin(th) * dt,
                         vs, ws, th_new])

    def _predict(self, dt: float):
        dt = max(1e-4, min(dt, 0.5))
        n  = self.N
        sp  = self._sigma_points()
        spf = np.array([self._process_sigma(s, dt) for s in sp])
        xp  = np.dot(self.Wm, spf)
        Pp  = self.Q.copy()
        for i in range(2*n + 1):
            d  = spf[i] - xp
            Pp = Pp + self.Wc[i] * np.outer(d, d)
        self.x = xp
        self.P = Pp

    def _update_imu(self, v: float, theta_rad: float):
        H     = np.array([[0., 0., 1., 0., 0.],
                          [0., 0., 0., 0., 1.]])
        z     = np.array([v, theta_rad])
        innov = z - H @ self.x
        innov[1] = wrap_rad(innov[1])
        S     = H @ self.P @ H.T + self.R_imu
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(self.N) - K @ H) @ self.P
        self.x[4] = wrap_rad(self.x[4])

    def _update_uwb_single(self, d_meas: float,
                           anchor_xy: np.ndarray, r_uwb: float):
        n  = self.N
        ax, ay = anchor_xy
        sp = self._sigma_points()
        zs = np.array([math.sqrt((s[0]-ax)**2 + (s[1]-ay)**2) + 1e-9
                       for s in sp])
        zp  = np.dot(self.Wm, zs)
        Pzz = r_uwb; Pxz = np.zeros(n)
        for i in range(2*n + 1):
            dz   = zs[i] - zp
            dx   = sp[i]  - self.x
            Pzz += self.Wc[i] * dz * dz
            Pxz += self.Wc[i] * dx * dz
        K       = Pxz / Pzz
        self.x  = self.x + K * (d_meas - zp)
        self.P  = self.P - np.outer(K, K) * Pzz

    def step(self, dt: float, distances: np.ndarray,
             v_mm_s: float, theta_deg: float) -> np.ndarray:
        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), v_mm_s, 0., math.radians(theta_deg)])
                    self.P = np.diag([300.**2, 300.**2, 150.**2, math.radians(20)**2, math.radians(20)**2])
                    self.initialized = True
                    self._lse_buf.clear()
                    log.info(f"[SF-UKF] init: pos=({self.x[0]:.0f},{self.x[1]:.0f})")
            return np.array([np.nan, np.nan])

        dt = max(1e-4, min(dt, 0.5))
        theta_rad = math.radians(theta_deg)
        self._predict(dt)
        self._update_imu(v_mm_s, theta_rad)
        for i in range(4):
            self._update_uwb_single(distances[i], ANCHORS[i], UKF_R_UWB_BASE)
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        omega = math.degrees(self.x[3])
        v     = self.x[2]
        th    = math.degrees(self.x[4])
        return (f"[SF-UKF]   x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={v:.1f}mm/s  omega={omega:.1f}dps  th={th:.1f}deg")

class SFMCCUKFTracker:
    N = 5  # [x, y, v, omega, theta]

    def __init__(self):
        n  = self.N
        al = SFMCC_ALPHA; be = SFMCC_BETA; ka = SFMCC_KAPPA
        lam = al**2 * (n + ka) - n
        self._lam_ukf = lam

        self.Wm    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wc    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = lam / (n + lam) + (1.0 - al**2 + be)

        self.x      = np.zeros(n)
        self.P      = np.diag([500.**2, 500.**2, 200.**2, math.radians(30)**2, math.radians(45)**2])
        self.Q      = np.diag([SFMCC_Q_XY, SFMCC_Q_XY, SFMCC_Q_V, SFMCC_Q_OMG, SFMCC_Q_THETA])
        self.R_imu  = np.diag([SFMCC_R_IMU_V, SFMCC_R_IMU_THETA])
        self.R_uwb  = np.diag([SFMCC_R_UWB] * 4)

        self._adapt_lam = 1.0
        self._bw2       = SFMCC_KERN_BW ** 2
        self._P_star    = self.P.copy()

        self.initialized = False
        self._lse_buf: list = []

    def _sigma_points(self) -> np.ndarray:
        n = self.N; lam = self._lam_ukf
        try:
            L = np.linalg.cholesky((n + lam) * self.P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky((n + lam) * (self.P + np.eye(n)*1e-6))
        sp      = np.empty((2*n + 1, n))
        sp[0]   = self.x
        for i in range(n):
            sp[i + 1]     = self.x + L[:, i]
            sp[n + i + 1] = self.x - L[:, i]
        return sp

    def _process_sigma(self, sigma: np.ndarray, dt: float) -> np.ndarray:
        xs, ys, vs, ws, th = sigma
        th_new = th + ws * dt
        return np.array([xs + vs * math.cos(th) * dt,
                         ys + vs * math.sin(th) * dt,
                         vs, ws, th_new])

    def _predict(self, dt: float):
        dt = max(1e-4, min(dt, 0.5))
        n  = self.N
        sp  = self._sigma_points()
        spf = np.array([self._process_sigma(s, dt) for s in sp])
        xp  = np.dot(self.Wm, spf)
        P_star = np.zeros((n, n))
        for i in range(2*n + 1):
            d      = spf[i] - xp
            P_star = P_star + self.Wc[i] * np.outer(d, d)
        self.x       = xp
        self._P_star = P_star
        self.P       = P_star + self._adapt_lam * self.Q

    def _update_imu(self, v: float, theta_rad: float):
        H     = np.array([[0., 0., 1., 0., 0.],
                          [0., 0., 0., 0., 1.]])
        z     = np.array([v, theta_rad])
        innov = z - H @ self.x
        innov[1] = wrap_rad(innov[1])
        S     = H @ self.P @ H.T + self.R_imu
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(self.N) - K @ H) @ self.P
        self.x[4] = wrap_rad(self.x[4])

    @staticmethod
    def _hfun(s: np.ndarray) -> np.ndarray:
        px, py = s[0], s[1]
        return np.array([math.sqrt((px-ax)**2 + (py-ay)**2) + 1e-9
                         for ax, ay in ANCHORS])

    @staticmethod
    def _hjac(x: np.ndarray) -> np.ndarray:
        px, py = x[0], x[1]
        H = np.zeros((4, 5))  # Kích thước 4x5 do N=5
        for j, (ax, ay) in enumerate(ANCHORS):
            dx = px - ax; dy = py - ay
            r  = max(math.sqrt(dx**2 + dy**2), 1e-8)
            H[j, 0] = dx / r; H[j, 1] = dy / r
        return H

    @staticmethod
    def _reg(P: np.ndarray) -> np.ndarray:
        return (P + P.T) / 2 + np.eye(5) * 1e-9

    def _update_uwb_mcc(self, distances: np.ndarray):
        n  = self.N
        sp = self._sigma_points()
        zs = np.array([self._hfun(s) for s in sp])
        zp = np.dot(self.Wm, zs)

        S_sp = np.zeros((4, 4)); Pxz = np.zeros((n, 4))
        for j in range(2*n + 1):
            dz   = zs[j] - zp
            dx   = sp[j]  - self.x
            S_sp = S_sp + self.Wc[j] * np.outer(dz, dz)
            Pxz  = Pxz  + self.Wc[j] * np.outer(dx, dz)

        innov   = distances - zp
        G_vec   = np.maximum(np.exp(-innov**2 / (2. * self._bw2)), 1e-9)
        R_tilde = np.diag(np.diag(self.R_uwb) / G_vec)
        Pzz_mcc = S_sp + R_tilde
        Kg      = Pxz @ np.linalg.inv(Pzz_mcc)

        self.x = self.x + Kg @ innov

        H_lin = self._hjac(self.x)
        IKH   = np.eye(n) - Kg @ H_lin
        self.P = IKH @ self.P @ IKH.T + Kg @ self.R_uwb @ Kg.T
        self.P = self._reg(self.P)

        # ── Thích nghi hệ số lam ──
        inlier = G_vec > 0.1
        if np.sum(inlier) >= 2:
            H_in   = H_lin[inlier]
            R_in   = np.diag(np.diag(self.R_uwb)[inlier])
            inn_in = innov[inlier]
            alpha  = float(inn_in @ inn_in) \
                     - np.trace(H_in @ self._P_star @ H_in.T) \
                     - np.trace(R_in)
            beta   = np.trace(H_in @ self.Q @ H_in.T)
            if abs(beta) > 1e-12:
                self._adapt_lam = float(np.clip(alpha / beta,
                                                SFMCC_LAM_MIN,
                                                SFMCC_LAM_MAX))

    def step(self, dt: float, distances: np.ndarray,
             v_mm_s: float, theta_deg: float) -> np.ndarray:
        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), v_mm_s, 0., math.radians(theta_deg)])
                    self.P = np.diag([300.**2, 300.**2, 150.**2, math.radians(20)**2, math.radians(20)**2])
                    self.initialized = True
                    self._lse_buf.clear()
                    log.info(f"[SF-MCCUKF] init: pos=({self.x[0]:.0f},{self.x[1]:.0f})")
            return np.array([np.nan, np.nan])

        dt = max(1e-4, min(dt, 0.5))
        theta_rad = math.radians(theta_deg)
        self._predict(dt)
        self._update_imu(v_mm_s, theta_rad)
        self._update_uwb_mcc(distances)
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        omega = math.degrees(self.x[3])
        v     = class_v = self.x[2]
        th    = math.degrees(self.x[4])
        return (f"[SF-MCCUKF] x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={v:.1f}mm/s  omega={omega:.1f}dps  "
                f"lam={self._adapt_lam:.3f}  th={th:.1f}deg")

class MCCUKFTracker:
    N = 4  # [x, y, vx, vy]

    def __init__(self):
        n  = self.N
        al = MCC_ALPHA; be = MCC_BETA; ka = MCC_KAPPA
        lam = al**2 * (n + ka) - n
        self._lam_ukf = lam

        self.Wm    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wc    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = lam / (n + lam) + (1.0 - al**2 + be)

        self.x = np.zeros(n)
        self.P = np.diag([500.**2, 500.**2, 300.**2, 300.**2])
        self.Q = np.diag([MCC_Q_XY, MCC_Q_XY, MCC_Q_VXY, MCC_Q_VXY])
        self.R_uwb = np.diag([MCC_R_UWB] * 4)

        self._adapt_lam = 1.0
        self._bw2       = MCC_KERN_BW ** 2
        self._P_star    = self.P.copy()

        self.initialized = False
        self._lse_buf: list = []

    def _sigma_points(self) -> np.ndarray:
        n = self.N; lam = self._lam_ukf
        try:
            L = np.linalg.cholesky((n + lam) * self.P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky((n + lam) * (self.P + np.eye(n)*1e-6))
        sp      = np.empty((2*n + 1, n))
        sp[0]   = self.x
        for i in range(n):
            sp[i + 1]     = self.x + L[:, i]
            sp[n + i + 1] = self.x - L[:, i]
        return sp

    @staticmethod
    def _process_sigma(sigma: np.ndarray, dt: float) -> np.ndarray:
        xs, ys, vxs, vys = sigma
        return np.array([xs + vxs * dt,
                         ys + vys * dt,
                         vxs, vys])

    def _predict(self, dt: float):
        dt = max(1e-4, min(dt, 0.5))
        n  = self.N
        sp  = self._sigma_points()
        spf = np.array([self._process_sigma(s, dt) for s in sp])
        xp  = np.dot(self.Wm, spf)
        P_star = np.zeros((n, n))
        for i in range(2*n + 1):
            d      = spf[i] - xp
            P_star = P_star + self.Wc[i] * np.outer(d, d)
        self.x       = xp
        self._P_star = P_star
        self.P       = P_star + self._adapt_lam * self.Q

    @staticmethod
    def _hfun(s: np.ndarray) -> np.ndarray:
        px, py = s[0], s[1]
        return np.array([math.sqrt((px-ax)**2 + (py-ay)**2) + 1e-9
                         for ax, ay in ANCHORS])

    @staticmethod
    def _hjac(x: np.ndarray) -> np.ndarray:
        px, py = x[0], x[1]
        H = np.zeros((4, 4))  # 4 đo x 4 trạng thái [x,y,vx,vy]
        for j, (ax, ay) in enumerate(ANCHORS):
            dx = px - ax; dy = py - ay
            r  = max(math.sqrt(dx**2 + dy**2), 1e-8)
            H[j, 0] = dx / r; H[j, 1] = dy / r
        return H

    @staticmethod
    def _reg(P: np.ndarray) -> np.ndarray:
        return (P + P.T) / 2 + np.eye(4) * 1e-9

    def _update_uwb_mcc(self, distances: np.ndarray):
        n  = self.N
        sp = self._sigma_points()
        zs = np.array([self._hfun(s) for s in sp])
        zp = np.dot(self.Wm, zs)

        S_sp = np.zeros((4, 4)); Pxz = np.zeros((n, 4))
        for j in range(2*n + 1):
            dz   = zs[j] - zp
            dx   = sp[j]  - self.x
            S_sp = S_sp + self.Wc[j] * np.outer(dz, dz)
            Pxz  = Pxz  + self.Wc[j] * np.outer(dx, dz)

        innov   = distances - zp
        G_vec   = np.maximum(np.exp(-innov**2 / (2. * self._bw2)), 1e-9)
        R_tilde = np.diag(np.diag(self.R_uwb) / G_vec)
        Pzz_mcc = S_sp + R_tilde
        Kg      = Pxz @ np.linalg.inv(Pzz_mcc)

        self.x = self.x + Kg @ innov

        H_lin = self._hjac(self.x)
        IKH   = np.eye(n) - Kg @ H_lin
        self.P = IKH @ self.P @ IKH.T + Kg @ self.R_uwb @ Kg.T
        self.P = self._reg(self.P)

        # ── Thích nghi hệ số lam ──
        inlier = G_vec > 0.1
        if np.sum(inlier) >= 2:
            H_in   = H_lin[inlier]
            R_in   = np.diag(np.diag(self.R_uwb)[inlier])
            inn_in = innov[inlier]
            alpha  = float(inn_in @ inn_in) \
                     - np.trace(H_in @ self._P_star @ H_in.T) \
                     - np.trace(R_in)
            beta   = np.trace(H_in @ self.Q @ H_in.T)
            if abs(beta) > 1e-12:
                self._adapt_lam = float(np.clip(alpha / beta,
                                                MCC_LAM_MIN,
                                                MCC_LAM_MAX))

    def step(self, dt: float, distances: np.ndarray,
             v_mm_s: float, theta_deg: float) -> np.ndarray:
        # v_mm_s, theta_deg bị bỏ qua hoàn toàn — tracker này KHÔNG dùng IMU.
        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    # vx, vy ước lượng thô từ chênh lệch 2 điểm LSE đầu/cuối buffer
                    dp = self._lse_buf[-1] - self._lse_buf[0]
                    n_steps = max(len(self._lse_buf) - 1, 1)
                    vx0 = float(dp[0]) / n_steps / max(dt, 1e-3)
                    vy0 = float(dp[1]) / n_steps / max(dt, 1e-3)
                    self.x = np.array([float(ip[0]), float(ip[1]), vx0, vy0])
                    self.P = np.diag([300.**2, 300.**2, 200.**2, 200.**2])
                    self.initialized = True
                    self._lse_buf.clear()
                    log.info(f"[MCCUKF] init: pos=({self.x[0]:.0f},{self.x[1]:.0f})")
            return np.array([np.nan, np.nan])

        dt = max(1e-4, min(dt, 0.5))
        self._predict(dt)
        self._update_uwb_mcc(distances)
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        vx, vy = self.x[2], self.x[3]
        speed  = math.hypot(vx, vy)
        return (f"[MCCUKF]   x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"vx={vx:.1f}mm/s  vy={vy:.1f}mm/s  |v|={speed:.1f}mm/s  "
                f"lam={self._adapt_lam:.3f}")


def make_tracker(name, anchors, parameters=None):
    """Each tracker owns an anchor namespace, avoiding cross-instance globals."""
    namespace = dict(globals())
    namespace['ANCHORS'] = np.asarray(anchors, dtype=float).copy()
    namespace.update(parameters or {})
    # Bind source functions to instance-specific anchor globals.
    import types
    namespace['lse_weighted'] = types.FunctionType(lse_weighted.__code__, namespace)
    original = globals()[name]
    attributes = {}
    for key, value in original.__dict__.items():
        if isinstance(value, staticmethod):
            fn = value.__func__
            attributes[key] = staticmethod(types.FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__))
        elif isinstance(value, types.FunctionType):
            attributes[key] = types.FunctionType(value.__code__, namespace, value.__name__, value.__defaults__)
        elif key not in ('__dict__', '__weakref__'):
            attributes[key] = value
    return type(original.__name__, (), attributes)()
