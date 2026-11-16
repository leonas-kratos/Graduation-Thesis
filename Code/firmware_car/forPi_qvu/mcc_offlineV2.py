# -*- coding: utf-8 -*-
"""
mcc_offline.py  --  Chay tren LAPTOP (khong can Raspberry Pi / serial)
=======================================================================
ĐÃ CẬP NHẬT: Tích hợp Theta trực tiếp vào State Vector [x, y, v, omega, theta]
"""

import argparse
import sys
import time
import math
import threading
import queue
import logging
import os

import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("mcc_offline")

# ──────────────────────────────────────────────────────────────────────
#  Auto-clear trail config
# ──────────────────────────────────────────────────────────────────────
AUTO_CLEAR_INTERVAL_S = 1   # giây giữa các lần auto-clear
CLEAR_CHUNK_SIZE      = 200   # điểm xoá mỗi 20ms (hiệu ứng dần dần)

# ══════════════════════════════════════════════════════════════════════
#  ANCHOR CONFIG
# ══════════════════════════════════════════════════════════════════════
ANCHORS = np.array([
    [4000, 8800],
    [0,    8800],
    [0,    0   ],
    [4000, 0   ],
], dtype=float)

ANCHOR_IDS    = ['1001', '1002', '1003', '1004']
ANCHOR_HEIGHT = 1400.0   # mm


def slant_to_ground(d_slant: float) -> float:
    """Chuyển khoảng cách nghiêng 3D → khoảng cách mặt phẳng 2D."""
    s2 = d_slant * d_slant
    h2 = ANCHOR_HEIGHT * ANCHOR_HEIGHT
    return math.sqrt(s2 - h2) if s2 > h2 else 0.0


# ══════════════════════════════════════════════════════════════════════
#  NOISE PARAMS — SF-KF (Cập nhật cho 5 trạng thái)
# ══════════════════════════════════════════════════════════════════════
SFKF_Q_XY      = 1e-3       # Process noise pos    (mm²)
SFKF_Q_V       = 1e-3      # Process noise vel    (mm²/s²)
SFKF_Q_OMG     = 1e-1      # Process noise omega  (rad²/s²)
SFKF_Q_THETA   = 1e-3      # Process noise theta  (rad²)
SFKF_R_UWB     = 500.0   # LSE pos variance (Sửa lại default theo tuning guide của bạn)
SFKF_R_IMU_V   = 30.0     # Encoder variance     (mm²/s²)
SFKF_R_IMU_OMG = 30.0      # Gyro variance        (rad²/s²)

# ══════════════════════════════════════════════════════════════════════
#  NOISE PARAMS — SF-UKF (Cập nhật cho 5 trạng thái)
# ══════════════════════════════════════════════════════════════════════
UKF_Q_XY        = 1e-3
UKF_Q_V         = 1e-3
UKF_Q_OMG       = 1e-1
UKF_Q_THETA     = 1e-3
UKF_R_IMU_V     = 25.0
UKF_R_IMU_OMG   = 35.0
UKF_R_UWB_BASE  = 5.0
UKF_ALPHA       = 1e-3
UKF_BETA        = 2.0
UKF_KAPPA       = 0.0

# ══════════════════════════════════════════════════════════════════════
#  NOISE PARAMS — SF-MCCUKF (Cập nhật cho 5 trạng thái)
# ══════════════════════════════════════════════════════════════════════
SFMCC_Q_XY      = 5e-2
SFMCC_Q_V       = 5e-2
SFMCC_Q_OMG     = 1e-1
SFMCC_Q_THETA   = 1e-3

SFMCC_R_IMU_V   = 0.1
SFMCC_R_IMU_OMG = 1.0
SFMCC_R_UWB     = 5.0

SFMCC_KERN_BW   = 40

SFMCC_LAM_MIN   = 1e-2
SFMCC_LAM_MAX   = 20.0

SFMCC_ALPHA     = 1e-3
SFMCC_BETA      = 2.0
SFMCC_KAPPA     = 0.0

# ══════════════════════════════════════════════════════════════════════
#  NOISE PARAMS — MCCUKF (Thuần UWB, KHÔNG IMU)
#  State: [x, y, vx, vy] — vx,vy chỉ là ước lượng gián tiếp qua vị trí
# ══════════════════════════════════════════════════════════════════════
MCC_Q_XY        = 5e-2      # Process noise vị trí (mm²)
MCC_Q_VXY       = 5e-1    # Process noise vận tốc (mm²/s²) — lớn hơn vì
                             # vx,vy không có measurement trực tiếp, cần
                             # "room" để filter tự thích nghi theo vị trí

MCC_R_UWB       = 35.0       # Base variance đo khoảng cách UWB (mm²) 35

MCC_KERN_BW     = 1000       # MCC kernel bandwidth (mm) 1000

MCC_LAM_MIN     = 1e-2
MCC_LAM_MAX     = 25.0

MCC_ALPHA       = 1e-3
MCC_BETA        = 2.0
MCC_KAPPA       = 0.0


# ══════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════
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


# ══════════════════════════════════════════════════════════════════════
#  LSE  (Direct Weighted Least Squares — không có filter)
# ══════════════════════════════════════════════════════════════════════
class LSETracker:
    def __init__(self):
        self._last = np.array([np.nan, np.nan])

    def step(self, dt: float, distances: np.ndarray,
             v_mm_s: float, gz_dps: float) -> np.ndarray:
        pos = lse_weighted(distances, np.ones(4))
        if not np.any(np.isnan(pos)):
            self._last = pos.copy()
        return self._last.copy()

    def get_log_str(self) -> str:
        return (f"[LSE]      x={self._last[0]:.0f}  y={self._last[1]:.0f}")


# ══════════════════════════════════════════════════════════════════════
#  SF-KF  (Sensor Fusion Extended Kalman Filter - 5 States)
#  State   : [x, y, v, omega, theta]
# ══════════════════════════════════════════════════════════════════════
class SFKFTracker:
    N = 5   # [x, y, v, omega, theta]

    def __init__(self):
        self.x = np.zeros(self.N)
        self.P = np.diag([500.**2, 500.**2, 200.**2, math.radians(30)**2, math.radians(45)**2])
        self.Q = np.diag([SFKF_Q_XY, SFKF_Q_XY, SFKF_Q_V, SFKF_Q_OMG, SFKF_Q_THETA])
        self.R_uwb = np.eye(2) * SFKF_R_UWB
        self.R_v   = np.array([[SFKF_R_IMU_V]])
        self.R_omg = np.array([[SFKF_R_IMU_OMG]])

        self._last_gz = 0.0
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
             v_mm_s: float, gz_dps: float) -> np.ndarray:
        self._last_gz = gz_dps

        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), 0., 0., 0.])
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
        omega_rad = math.radians(gz_dps)
        H_omg     = np.array([[0., 0., 0., 1., 0.]])
        innov_omg = np.array([omega_rad]) - H_omg @ self.x
        S_omg     = H_omg @ self.P @ H_omg.T + self.R_omg
        K_omg     = self.P @ H_omg.T @ np.linalg.inv(S_omg)
        self.x    = self.x + K_omg @ innov_omg.ravel()
        self.P    = (np.eye(self.N) - K_omg @ H_omg) @ self.P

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
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        th_deg = math.degrees(self.x[4])
        return (f"[SF-KF]    x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={self.x[2]:.1f}mm/s  gz={self._last_gz:.1f}dps  th={th_deg:.1f}deg")


# ══════════════════════════════════════════════════════════════════════
#  SF-UKF  (Sensor Fusion UKF — 5 States)
# ══════════════════════════════════════════════════════════════════════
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
        self.R_imu  = np.diag([UKF_R_IMU_V, UKF_R_IMU_OMG])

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

    def _update_imu(self, v: float, omega_rad: float):
        H     = np.array([[0., 0., 1., 0., 0.],
                          [0., 0., 0., 1., 0.]])
        z     = np.array([v, omega_rad])
        innov = z - H @ self.x
        S     = H @ self.P @ H.T + self.R_imu
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(self.N) - K @ H) @ self.P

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
             v_mm_s: float, gz_dps: float) -> np.ndarray:
        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), v_mm_s, math.radians(gz_dps), 0.])
                    self.P = np.diag([300.**2, 300.**2, 150.**2, math.radians(20)**2, math.radians(20)**2])
                    self.initialized = True
                    self._lse_buf.clear()
                    log.info(f"[SF-UKF] init: pos=({self.x[0]:.0f},{self.x[1]:.0f})")
            return np.array([np.nan, np.nan])

        dt = max(1e-4, min(dt, 0.5))
        omega_rad = math.radians(gz_dps)
        self._predict(dt)
        self._update_imu(v_mm_s, omega_rad)
        for i in range(4):
            self._update_uwb_single(distances[i], ANCHORS[i], UKF_R_UWB_BASE)
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        omega = math.degrees(self.x[3])
        v     = self.x[2]
        th    = math.degrees(self.x[4])
        return (f"[SF-UKF]   x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={v:.1f}mm/s  omega={omega:.1f}dps  th={th:.1f}deg")


# ══════════════════════════════════════════════════════════════════════
#  SF-MCCUKF  (Sensor Fusion UKF — 5 States với MCC kernel)
# ══════════════════════════════════════════════════════════════════════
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
        self.R_imu  = np.diag([SFMCC_R_IMU_V, SFMCC_R_IMU_OMG])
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

    def _update_imu(self, v: float, omega_rad: float):
        H     = np.array([[0., 0., 1., 0., 0.],
                          [0., 0., 0., 1., 0.]])
        z     = np.array([v, omega_rad])
        innov = z - H @ self.x
        S     = H @ self.P @ H.T + self.R_imu
        K     = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(self.N) - K @ H) @ self.P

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
             v_mm_s: float, gz_dps: float) -> np.ndarray:
        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), v_mm_s, math.radians(gz_dps), 0.])
                    self.P = np.diag([300.**2, 300.**2, 150.**2, math.radians(20)**2, math.radians(20)**2])
                    self.initialized = True
                    self._lse_buf.clear()
                    log.info(f"[SF-MCCUKF] init: pos=({self.x[0]:.0f},{self.x[1]:.0f})")
            return np.array([np.nan, np.nan])

        dt = max(1e-4, min(dt, 0.5))
        omega_rad = math.radians(gz_dps)
        self._predict(dt)
        self._update_imu(v_mm_s, omega_rad)
        self._update_uwb_mcc(distances)
        return self.x[:2].copy()

    def get_log_str(self) -> str:
        omega = math.degrees(self.x[3])
        v     = class_v = self.x[2]
        th    = math.degrees(self.x[4])
        return (f"[SF-MCCUKF] x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={v:.1f}mm/s  omega={omega:.1f}dps  "
                f"lam={self._adapt_lam:.3f}  th={th:.1f}deg")


# ══════════════════════════════════════════════════════════════════════
#  MCCUKF  (UKF thuần UWB, KHÔNG dùng SF, KHÔNG dùng IMU)
#  State   : [x, y, vx, vy]
#  vx, vy KHÔNG có measurement trực tiếp — được UKF "suy luận" gián tiếp
#  chỉ thông qua chuỗi update vị trí UWB liên tiếp (constant-velocity
#  process model: x' = x + vx*dt, y' = y + vy*dt).
# ══════════════════════════════════════════════════════════════════════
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
             v_mm_s: float, gz_dps: float) -> np.ndarray:
        # v_mm_s, gz_dps bị bỏ qua hoàn toàn — tracker này KHÔNG dùng IMU.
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


# ══════════════════════════════════════════════════════════════════════
#  DATA READER (Giữ nguyên logic cũ của bạn)
# ══════════════════════════════════════════════════════════════════════
def data_reader(filepath: str, data_queue: queue.Queue,
                speed: float, stop_event: threading.Event):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    except Exception as e:
        log.error(f"Không đọc được file: {e}")
        stop_event.set()
        return

    if lines and lines[0].startswith('timestamp'):
        lines = lines[1:]

    if not lines:
        log.error("File rỗng hoặc không có dữ liệu.")
        stop_event.set()
        return

    log.info(f"[READER] {len(lines)} dòng dữ liệu")

    prev_ts = None
    for line in lines:
        if stop_event.is_set():
            break
        parts = line.split(',')
        if len(parts) < 7:
            continue
        try:
            ts = float(parts[0])
            d0 = slant_to_ground(float(parts[1]))
            d1 = slant_to_ground(float(parts[2]))
            d2 = slant_to_ground(float(parts[3]))
            d3 = slant_to_ground(float(parts[4]))
            v  = float(parts[5])
            gz = float(parts[6])
        except ValueError:
            continue

        if speed > 0 and prev_ts is not None:
            delay = (ts - prev_ts) / speed
            if 0 < delay < 1.0:
                time.sleep(delay)
        prev_ts = ts

        try:
            data_queue.put_nowait((ts, d0, d1, d2, d3, v, gz))
        except queue.Full:
            try:
                data_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                data_queue.put_nowait((ts, d0, d1, d2, d3, v, gz))
            except queue.Full:
                pass

    data_queue.put(None)
    log.info("[READER] Done.")


# ══════════════════════════════════════════════════════════════════════
#  LIVE UI  (Giữ nguyên UI gốc và parse thêm th/deg nếu cần log)
# ══════════════════════════════════════════════════════════════════════
TRAIL_LEN = 5000

WAYPOINTS = np.array([
    [800,  400],
    [3000, 400],
    [3000, 8000],
    [800,  8000],
    [800,  400],
], dtype=float)


class LiveWindow(QtWidgets.QMainWindow):
    def __init__(self, algo: str, ui_queue: queue.Queue):
        super().__init__()
        self.algo     = algo
        self.ui_queue = ui_queue
        self.trail    = []
        self.done     = False
        self._points_to_clear = 0

        self.setWindowTitle(f"MCC Offline — {algo}")
        self.setGeometry(50, 50, 950, 720)
        self._build_ui()

        self._timer = QtCore.QTimer()
        self._timer.timeout.connect(self._poll)
        self._timer.start(20)

        self._auto_clear_timer = QtCore.QTimer()
        self._auto_clear_timer.timeout.connect(self._start_gradual_clear)
        self._auto_clear_timer.start(AUTO_CLEAR_INTERVAL_S * 1000)

    def _build_ui(self):
        pg.setConfigOptions(antialias=True)
        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")

        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        vb = QtWidgets.QVBoxLayout(cw)
        vb.setContentsMargins(10, 10, 10, 10)

        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel('left',   'Y (mm)', color='black')
        self.plot.setLabel('bottom', 'X (mm)', color='black')

        margin = 600
        self.plot.setXRange(ANCHORS[:,0].min()-margin, ANCHORS[:,0].max()+margin, padding=0)
        self.plot.setYRange(ANCHORS[:,1].min()-margin, ANCHORS[:,1].max()+margin, padding=0)
        self.plot.setAspectLocked(True)
        vb.addWidget(self.plot)

        # Draw Waypoints Ground Truth
        for i in range(4):
            self.plot.addItem(pg.PlotCurveItem(
                x=[WAYPOINTS[i,0], WAYPOINTS[i+1,0]], y=[WAYPOINTS[i,1], WAYPOINTS[i+1,1]],
                pen=pg.mkPen((0,200,0), width=2, style=QtCore.Qt.DashLine)
            ))

        # Anchors Drawing
        for i, (ax, ay) in enumerate(ANCHORS):
            self.plot.addItem(pg.ScatterPlotItem(x=[ax], y=[ay], size=15, symbol='s', brush='#1f6feb'))

        self._trail_item = pg.PlotCurveItem(pen=pg.mkPen((255, 160, 40, 160), width=6))
        self._dot_item   = pg.ScatterPlotItem(size=18, symbol='o', brush=(255, 160, 40))
        self.plot.addItem(self._trail_item)
        self.plot.addItem(self._dot_item)

        info_row = QtWidgets.QHBoxLayout()
        self._pos_lbl  = QtWidgets.QLabel("X: --   Y: --")
        self._stat_lbl = QtWidgets.QLabel("")
        info_row.addWidget(self._pos_lbl)
        info_row.addWidget(self._stat_lbl)
        vb.addLayout(info_row)

    def _start_gradual_clear(self):
        self._points_to_clear = len(self.trail)

    def _update_stat_lbl(self, log_str: str):
        try:
            if 'th=' in log_str:
                v_part = log_str.split('v=')[-1].split('mm')[0]
                th_part = log_str.split('th=')[-1].split('deg')[0]
                self._stat_lbl.setText(f"v = {v_part} mm/s  |  θ = {th_part}°")
            else:
                self._stat_lbl.setText(log_str)
        except Exception:
            self._stat_lbl.setText(log_str)

    def _poll(self):
        updated = False
        if self._points_to_clear > 0:
            chunk = min(CLEAR_CHUNK_SIZE, self._points_to_clear, len(self.trail))
            if chunk > 0:
                self.trail = self.trail[chunk:]
                self._points_to_clear -= chunk
                updated = True

        while True:
            try:
                item = self.ui_queue.get_nowait()
            except queue.Empty:
                break

            if item is None:
                self._timer.stop()
                break

            pos, log_str = item
            self.trail.append(pos)
            updated = True
            self._pos_lbl.setText(f"X: {pos[0]:.0f} mm   Y: {pos[1]:.0f} mm")
            self._update_stat_lbl(log_str)

        if updated and self.trail:
            arr = np.array(self.trail)
            self._trail_item.setData(x=arr[:,0], y=arr[:,1])
            self._dot_item.setData(x=[arr[-1,0]], y=[arr[-1,1]])


# ══════════════════════════════════════════════════════════════════════
#  FUSION THREAD & MAIN (Giữ nguyên cấu trúc gọi)
# ══════════════════════════════════════════════════════════════════════
def fusion_thread(data_queue: queue.Queue, ui_queue: queue.Queue, log_file: str, algo: str, stop_event: threading.Event):
    tracker_map = {
        'LSE'      : LSETracker(),
        'SF-KF'    : SFKFTracker(),
        'SF-UKF'   : SFUKFTracker(),
        'SF-MCCUKF': SFMCCUKFTracker(),
        'MCCUKF'   : MCCUKFTracker(),
    }
    tracker = tracker_map[algo]
    prev_ts = None

    with open(log_file, 'w', encoding='utf-8') as f:
        while not stop_event.is_set():
            try:
                item = data_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                ui_queue.put(None)
                break

            ts, d0, d1, d2, d3, v_mm_s, gz_dps = item
            dt = (ts - prev_ts) if prev_ts is not None else 0.05
            prev_ts = ts

            pos = tracker.step(dt, np.array([d0, d1, d2, d3]), v_mm_s, gz_dps)
            if np.any(np.isnan(pos)):
                continue

            log_str = tracker.get_log_str()
            f.write(log_str + '\n')
            try:
                ui_queue.put_nowait((pos.copy(), log_str))
            except queue.Full:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('--algo', default='SF-MCCUKF', choices=['LSE', 'SF-KF', 'SF-UKF', 'SF-MCCUKF', 'MCCUKF'])
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    os.makedirs("result", exist_ok=True)
    log_file = args.out or f"result/result_{args.algo}.txt"

    stop_event = threading.Event()
    data_queue = queue.Queue(maxsize=200)
    ui_queue   = queue.Queue(maxsize=500)

    t_reader = threading.Thread(target=data_reader, args=(args.input, data_queue, args.speed, stop_event), daemon=True)
    t_fusion = threading.Thread(target=fusion_thread, args=(data_queue, ui_queue, log_file, args.algo, stop_event), daemon=True)

    t_reader.start()
    t_fusion.start()

    app = QtWidgets.QApplication(sys.argv)
    win = LiveWindow(args.algo, ui_queue)
    win.show()
    app.aboutToQuit.connect(stop_event.set)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()