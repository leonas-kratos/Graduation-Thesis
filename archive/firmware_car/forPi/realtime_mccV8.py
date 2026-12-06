#!/usr/bin/env python3
"""
realtime_mccV8.py
====================
Realtime adapter for the range-update algorithms in mcc_offlineV2.py.

SF state: [x, y, v, theta]; MCCUKF state: [x, y, vx, vy].
Each filter step consumes one complete cycle of four fresh anchor ranges.
robot_v is mm/s (scaled by --v-scale); robot_deg is heading in degrees.
SF consumes heading directly, retaining V7 theta sign/offset conversion and
wrapped angular innovations. No angular-velocity state or differentiation.
The UKF/MCC range updates, kernel, adaptive lambda and MCCUKF CV model follow V2.
Serial input, teleoperation, --alt, CSV and TCP routing follow V7.
"""

import argparse
import csv
from datetime import datetime
import json
import math
import socket
from pathlib import Path
from queue import Queue, Empty
import re
import sys
import threading
import time

import numpy as np



# ========================================================================
#  ANCHORS (duoc gan luc chay tu setup.txt, xem set_anchors)
# ========================================================================
ANCHORS = np.zeros((4, 2), dtype=float)


def set_anchors(arr):
    global ANCHORS
    ANCHORS = np.array(arr, dtype=float)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


import logging

log = logging.getLogger("realtime_mccV8")

# SF-UKF parameters (four states, direct heading).
UKF_R_UWB_BASE = 10.2535
UKF_R_IMU_V = 20.1448
UKF_R_IMU_THETA = 15.703
UKF_Q_XY = 0.94665
UKF_Q_V = 0.0327357
UKF_Q_THETA = 0.00420705

UKF_ALPHA       = 1e-3
UKF_BETA        = 2.0
UKF_KAPPA       = 0.0

# ══════════════════════════════════════════════════════════════════════
#  NOISE PARAMS — SF-MCCUKF (4 states, direct heading)
# ══════════════════════════════════════════════════════════════════════
SFMCC_KERN_BW = 143.008
SFMCC_R_UWB = 85.7321
SFMCC_R_IMU_V = 0.209223
SFMCC_R_IMU_THETA = 1.80137
SFMCC_LAM_MIN = 0.542481
SFMCC_Q_XY = 0.687705
SFMCC_Q_V = 0.0816655
SFMCC_Q_THETA = 0.00418636
SFMCC_LAM_MAX = 2.226

SFMCC_ALPHA     = 1e-3
SFMCC_BETA      = 2.0
SFMCC_KAPPA     = 0.0

# ══════════════════════════════════════════════════════════════════════
#  NOISE PARAMS — MCCUKF (Thuần UWB, KHÔNG IMU)
#  State: [x, y, vx, vy] — vx,vy chỉ là ước lượng gián tiếp qua vị trí
# ══════════════════════════════════════════════════════════════════════
MCC_KERN_BW = 170.722
MCC_R_UWB = 20.18372
MCC_LAM_MIN = 0.35912
MCC_Q_XY = 0.0427194
MCC_Q_VXY = 0.25229
MCC_LAM_MAX = 6.44547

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
#  SF-UKF (Sensor Fusion Unscented Kalman Filter - 4 States)
#  State   : [x, y, v, theta]
# ══════════════════════════════════════════════════════════════════════
class SFUKFTracker:
    N = 4  # [x, y, v, theta]

    def __init__(self):
        n   = self.N
        lam = UKF_ALPHA**2 * (n + UKF_KAPPA) - n
        self._lam = lam

        self.Wm    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wc    = np.full(2*n + 1, 0.5 / (n + lam))
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = lam / (n + lam) + (1.0 - UKF_ALPHA**2 + UKF_BETA)

        self.x      = np.zeros(n)
        self.P      = np.diag([500.**2, 500.**2, 200.**2, math.radians(45)**2])
        self.Q      = np.diag([UKF_Q_XY, UKF_Q_XY, UKF_Q_V, UKF_Q_THETA])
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
        xs, ys, vs, th = sigma
        return np.array([xs + vs * math.cos(th) * dt,
                         ys + vs * math.sin(th) * dt,
                         vs, th])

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
        H     = np.array([[0., 0., 1., 0.],
                          [0., 0., 0., 1.]])
        z     = np.array([v, theta_rad])
        innov = z - H @ self.x
        innov[1] = wrap_rad(innov[1])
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
             v_mm_s: float, theta_deg: float) -> np.ndarray:
        if not self.initialized:
            p0 = lse_weighted(distances, np.ones(4))
            if not np.any(np.isnan(p0)):
                self._lse_buf.append(p0)
                if len(self._lse_buf) >= 5:
                    ip = np.mean(self._lse_buf, axis=0)
                    self.x = np.array([float(ip[0]), float(ip[1]), v_mm_s, math.radians(theta_deg)])
                    self.P = np.diag([300.**2, 300.**2, 150.**2, math.radians(20)**2])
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
        v     = self.x[2]
        th    = math.degrees(self.x[3])
        return (f"[SF-UKF]   x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={v:.1f}mm/s  th={th:.1f}deg")


# ══════════════════════════════════════════════════════════════════════
#  SF-MCCUKF  (Sensor Fusion UKF — 4 States với MCC kernel)
# ══════════════════════════════════════════════════════════════════════
class SFMCCUKFTracker:
    N = 4  # [x, y, v, theta]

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
        self.P      = np.diag([500.**2, 500.**2, 200.**2, math.radians(45)**2])
        self.Q      = np.diag([SFMCC_Q_XY, SFMCC_Q_XY, SFMCC_Q_V, SFMCC_Q_THETA])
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
        xs, ys, vs, th = sigma
        return np.array([xs + vs * math.cos(th) * dt,
                         ys + vs * math.sin(th) * dt,
                         vs, th])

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
        H     = np.array([[0., 0., 1., 0.],
                          [0., 0., 0., 1.]])
        z     = np.array([v, theta_rad])
        innov = z - H @ self.x
        innov[1] = wrap_rad(innov[1])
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
        H = np.zeros((4, 4))  # Four ranges and state [x, y, v, theta].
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
                    self.x = np.array([float(ip[0]), float(ip[1]), v_mm_s, math.radians(theta_deg)])
                    self.P = np.diag([300.**2, 300.**2, 150.**2, math.radians(20)**2])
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
        v     = class_v = self.x[2]
        th    = math.degrees(self.x[3])
        return (f"[SF-MCCUKF] x={self.x[0]:.0f}  y={self.x[1]:.0f}  "
                f"v={v:.1f}mm/s  "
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
ALL_ALGOS = ['LSE', 'SF-UKF', 'MCCUKF', 'SF-MCCUKF']
TRACKERS = {'LSE': LSETracker, 'SF-UKF': SFUKFTracker,
            'SF-MCCUKF': SFMCCUKFTracker, 'MCCUKF': MCCUKFTracker}
USES_IMU = ('SF-UKF', 'SF-MCCUKF')


class RealtimeTracker:
    """Collect fresh ranges, then call the offline V2 range-update API.

    Repeated reports from one anchor replace its pending range. No old range
    is reused for a new filter step. Output holds its last value between cycles.
    The first five complete cycles initialize the offline filters.
    """
    def __init__(self, algo, anchors, anchor_height=1200.0,
                 theta_sign=-1.0, theta_offset=0.0, v_scale=1.0):
        if algo not in TRACKERS:
            raise ValueError(f"Unknown algorithm: {algo}")
        self.algo = algo
        self.anchors = anchors
        self.anchor_keys = sorted(anchors)
        if len(self.anchor_keys) != 4:
            raise ValueError("Can dung dung 4 anchor trong setup")
        self.anchor_array = np.asarray([anchors[k] for k in self.anchor_keys], dtype=float)
        if self.anchor_array.shape != (4, 2) or not np.isfinite(self.anchor_array).all():
            raise ValueError("Anchor coordinates must be finite 2D points")
        self.h = float(anchor_height)
        self.theta_sign = float(theta_sign)
        self.theta_offset = float(theta_offset)
        self.v_scale = float(v_scale)
        if not all(math.isfinite(x) for x in
                   (self.h, self.theta_sign, self.theta_offset, self.v_scale)):
            raise ValueError("Height and IMU conversion parameters must be finite")
        if self.h < 0 or self.v_scale <= 0:
            raise ValueError("Height must be nonnegative; v_scale must be positive")
        set_anchors(self.anchor_array)
        self.core = TRACKERS[algo]()
        self.state = np.full(2, np.nan)
        self.last_ts = None
        self.last_event_ts = None
        self.ranges = {}
        self.pending = set()

    @property
    def initialized(self):
        return (np.isfinite(self.state).all() if self.algo == 'LSE'
                else self.core.initialized)

    @property
    def lam(self):
        return getattr(self.core, '_adapt_lam', None)

    def project_3d_to_2d(self, r3d):
        return math.sqrt(max(0.0, r3d * r3d - self.h * self.h))

    def convert_imu(self, v, deg):
        """Return speed (mm/s) and heading (degrees) for route display."""
        speed = float(v if v is not None else 0.0) * self.v_scale
        heading = wrap_deg(self.theta_sign * float(deg if deg is not None else 0.0)
                           + self.theta_offset)
        return speed, heading

    def process_measurement(self, timestamp, aid, distance, v, deg):
        if aid not in self.anchors:
            raise ValueError(f"Unknown anchor: {aid}")
        timestamp, distance = float(timestamp), float(distance)
        speed, heading = self.convert_imu(v, deg)
        if not all(math.isfinite(x) for x in (timestamp, distance, speed, heading)) or distance < 0:
            raise ValueError("Measurement must contain finite values and nonnegative range")
        # Ignore duplicate/out-of-order timestamps without changing cycle state.
        if self.last_event_ts is not None and timestamp <= self.last_event_ts:
            return self.state.copy(), None, dict(self.ranges)
        self.last_event_ts = timestamp
        self.ranges[aid] = self.project_3d_to_2d(distance)
        self.pending.add(aid)
        if len(self.pending) < 4:
            return self.state.copy(), None, dict(self.ranges)
        dt = timestamp - self.last_ts if self.last_ts is not None else 0.05
        self.last_ts = timestamp
        distances = np.array([self.ranges[k] for k in self.anchor_keys])
        # Each instance restores its own geometry before invoking the offline core.
        set_anchors(self.anchor_array)
        pos = self.core.step(dt, distances, speed, heading)
        self.pending.clear()
        if np.isfinite(pos).all():
            self.state = pos.copy()
        return self.state.copy(), pos.copy() if self.algo == 'LSE' else None, dict(self.ranges)


# ========================================================================
#  ROUTE: TCP SERVER -> UI.py  (chi bat khi dung --route)
# ========================================================================
DEFAULT_WAYPOINTS = np.array([[800.0, 400.0], [3200.0, 400.0], [3200.0, 8000.0],
                              [800.0, 8000.0], [800.0, 400.0]], dtype=float)


def parse_waypoints(text: str) -> np.ndarray:
    """'800,400;3000,400;3000,8000' -> array Nx2"""
    pts = []
    for tok in text.replace(' ', '').split(';'):
        if not tok:
            continue
        x, y = tok.split(',')
        pts.append([float(x), float(y)])
    if len(pts) < 2:
        raise ValueError("--waypoints can it nhat 2 diem")
    return np.array(pts, dtype=float)


def short_id(aid: str) -> str:
    return aid.lower().replace("0x", "")


def build_config(algo, anchors, anchor_keys, waypoints, tag) -> dict:
    return {"event": "config", "tag": tag, "algo": algo, "file": "live",
            "anchors": [list(map(float, anchors[k])) for k in anchor_keys],
            "anchor_ids": [short_id(k) for k in anchor_keys],
            "waypoints": waypoints.tolist()}


class RouteServer:
    def __init__(self, host: str, port: int, config: dict):
        self.config = config
        self._clients = []
        self._lock = threading.Lock()
        self.has_client = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, port))
        self._srv.listen(4)
        self._running = True
        self.host, self.port = host, port

    def start(self):
        threading.Thread(target=self._accept_loop, daemon=True).start()
        print(f"[ROUTE] Đang lắng nghe {self.host}:{self.port}  (UI.py --host <IP_PI> --port {self.port})")

    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._srv.accept()
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(2.0)
                conn.sendall((json.dumps(self.config) + "\n").encode())
            except OSError:
                conn.close()
                continue
            with self._lock:
                self._clients.append(conn)
            self.has_client.set()
            print(f"\n[ROUTE] UI kết nối: {addr[0]}:{addr[1]}")

    def broadcast(self, obj: dict):
        data = (json.dumps(obj) + "\n").encode()
        with self._lock:
            alive = []
            for c in self._clients:
                try:
                    c.sendall(data)
                    alive.append(c)
                except OSError:
                    try:
                        c.close()
                    except OSError:
                        pass
            self._clients = alive

    def close(self):
        self._running = False
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients = []
        try:
            self._srv.close()
        except OSError:
            pass


def main():
    # Hardware/terminal dependencies are needed only by the realtime CLI.
    from uwb_common import (
        load_anchor_setup, auto_detect_ports, resolve_file,
        RobotReader, CirReader, SimReaderThread, KeyboardTeleop, KeyboardListener,
        DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
        DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
        DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    )
    parser = argparse.ArgumentParser(
        description="Dinh vi realtime UWB + Odometry/IMU (chon thuat toan bang --algo)."
    )
    parser.add_argument("--algo", default="SF-MCCUKF", choices=ALL_ALGOS,
                        help="Thuat toan: LSE, SF-UKF, MCCUKF, SF-MCCUKF")
    parser.add_argument("--alt", action="append", default=[], choices=ALL_ALGOS,
                        help="Thuat toan phu ghi them toa do vao CSV; co the lap --alt nhieu lan")
    parser.add_argument("--raw", type=str, default=None, metavar="FILE",
                        help="Chi ghi du lieu tung anchor (khong chay algo/route); v theo mm/s")
    parser.add_argument("--cir-port", type=str, default=None, help=f"Cong Serial UWB CIR (mac dinh: {DEFAULT_CIR_PORT})")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD, help=f"Baudrate CIR ({DEFAULT_CIR_BAUD})")
    parser.add_argument("--robot-port", type=str, default=None, help=f"Cong Robot STM32 (mac dinh: {DEFAULT_ROBOT_PORT})")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD, help=f"Baudrate Robot ({DEFAULT_ROBOT_BAUD})")
    parser.add_argument("--no-robot", action="store_true", help="Chay UWB doc lap (khong can xe robot, v=0)")
    parser.add_argument("--setup", type=str, default="setup.txt", help="File toa do Anchor (setup.txt)")
    parser.add_argument("--height", "-H", type=float, default=1200.0, help="Do cao anchor so voi Tag (mm, mac dinh 1200)")
    parser.add_argument("-o", "--output", type=str, default=None, help="File CSV ket qua (mac dinh result_<algo>.csv)")
    parser.add_argument("--sim", type=str, default=None, help="File CSV de replay gia lap")
    parser.add_argument("--sim-fps", type=float, default=20.0, help="Toc do replay gia lap (Hz)")
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED, help=f"Van toc lai xe tien/lui (m/s, mac dinh: {DEFAULT_TELEOP_SPEED})")
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN, help=f"Van toc lai xe xoay (rad/s, mac dinh: {DEFAULT_TELEOP_TURN})")
    parser.add_argument("--no-teleop", action="store_true", help="Tat dieu khien xe bang ban phim")
    parser.add_argument("--theta-sign", type=float, default=-1.0,
                        help="Dau cua robot_deg -> theta (mac dinh -1, giong EKF cu: theta=-deg)")
    parser.add_argument("--theta-offset", type=float, default=0.0,
                        help="(deg) cong them vao theta de 0 deg = truc +X he anchor")
    parser.add_argument("--v-scale", type=float, default=1.0, help="He so doi robot_v sang mm/s")
    # forward realtime sang UI.py (khong bat buoc)
    parser.add_argument("--route", action="store_true", help="Phat realtime sang UI.py qua TCP")
    parser.add_argument("--route-host", default="0.0.0.0", help="Dia chi lang nghe (mac dinh 0.0.0.0)")
    parser.add_argument("--route-port", type=int, default=9001, help="Cong TCP cho UI.py (mac dinh 9001)")
    parser.add_argument("--route-wait", type=float, default=120.0,
                        help="Giay cho UI ket noi truoc khi chay (0 = khong cho)")
    parser.add_argument("--tag", default="TAG1", help="Ten tag hien tren UI")
    parser.add_argument("--waypoints", default=None,
                        help="Lo trinh ve tren UI, vd: '800,400;3200,400;3200,8000;800,8000;800,400'")
    args = parser.parse_args()
    if not math.isfinite(args.v_scale) or args.v_scale <= 0:
        parser.error("--v-scale phai huu han va > 0")

    algo = args.algo
    alt_algos = list(dict.fromkeys(name for name in args.alt if name != algo))
    out_filename = args.output or f"result_{algo}.csv"
    tag = algo.replace("-", "")
    raw_only = bool(args.raw)   # --raw: chi ghi du lieu tho, KHONG chay thuat toan / CSV / route

    print("=" * 72)
    if raw_only:
        print("      🚀 CHẾ ĐỘ GHI DỮ LIỆU THÔ (--raw): không chạy thuật toán")
    else:
        print(f"      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: {algo}")
        if alt_algos:
            print(f"      Thuật toán phụ: {', '.join(alt_algos)}")
    print(f"      📐 Độ cao Anchor Tag H : {args.height:.1f} mm | UWB + Odometry/IMU")
    print("=" * 72)

    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(list(anchors.keys()))
    print("[*] Tọa độ Anchor hệ quy chiếu:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: X = {p[0]:8.1f} mm ({p[0]/1000:5.2f} m), Y = {p[1]:8.1f} mm ({p[1]/1000:5.2f} m)")

    if raw_only and args.route:
        print("⚠️ --raw: bỏ qua --route (không chạy thuật toán).")
    for name in [algo] + alt_algos:
        if not raw_only and name in USES_IMU and args.no_robot and not args.sim:
            print(f"⚠️ {name} cần IMU (v, theta) nhưng đang --no-robot → v=0, kết quả sẽ sai.")

    server = None
    if args.route and not raw_only:
        try:
            waypoints = parse_waypoints(args.waypoints) if args.waypoints else DEFAULT_WAYPOINTS
            server = RouteServer(args.route_host, args.route_port,
                                 build_config(algo, anchors, anchor_keys, waypoints, args.tag))
        except (ValueError, OSError) as e:
            print(f"❌ Không bật được --route: {e}")
            sys.exit(1)
        server.start()
        if args.route_wait > 0:
            print(f"[ROUTE] Chờ UI kết nối (tối đa {args.route_wait:.0f}s)...")
            if server.has_client.wait(args.route_wait):
                time.sleep(0.3)
            else:
                print("[ROUTE] Hết thời gian chờ, vẫn chạy (chưa có UI).")

    stop_event = threading.Event()
    cir_queue = Queue()

    sim_reader = None
    robot_reader = None
    cir_reader = None
    kb_teleop = None

    if args.sim:
        print(f"[*] Chế độ GIẢ LẬP: Replay từ {args.sim} ({args.sim_fps} Hz)...")
        sim_reader = SimReaderThread(args.sim, args.sim_fps, cir_queue, stop_event)
        sim_reader.start()
        time.sleep(0.3)
    else:
        if not args.no_robot:
            cir_port, robot_port = auto_detect_ports(args.cir_port, args.robot_port)
        else:
            cir_port = args.cir_port or DEFAULT_CIR_PORT
            robot_port = None

        cir_reader = CirReader(cir_port, args.cir_baud, cir_queue, stop_event)
        cir_reader.start()
        time.sleep(0.3)
        if not cir_reader.connected:
            print(f"❌ Lỗi mở cổng UWB CIR {cir_port}: {cir_reader.last_error}")
            sys.exit(1)
        print(f"✅ Đã kết nối UWB CIR   : {cir_port} @ {args.cir_baud} baud")

        if not args.no_robot and robot_port:
            robot_reader = RobotReader(robot_port, args.robot_baud, stop_event)
            robot_reader.start()
            time.sleep(0.3)
            if robot_reader.connected:
                print(f"✅ Đã kết nối Robot STM32: {robot_port} @ {args.robot_baud} baud")
                if not args.no_teleop:
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event, speed=args.speed, turn=args.turn)
                    robot_reader.kb_listener = kb_teleop
                    kb_teleop.start()
            else:
                print(f"⚠️ Không nhận được phản hồi từ Robot {robot_port}; chạy chế độ UWB độc lập.")
                robot_reader = None

    log_file = None
    raw_file = None
    csv_writer = None
    try:
        if raw_only:
            raise StopIteration
        log_file = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        # Ten cot X_<TAG>_mm / Y_<TAG>_mm phai khop plot_trajectories_comparison.py
        # (regex X_(\w+?)_mm) nen TAG bo dau '-' (SF-MCCUKF -> SFMCCUKF).
        header = ["timestamp", "elapsed_sec", f"X_{tag}_mm", f"Y_{tag}_mm"]
        for name in alt_algos:
            alt_tag = name.replace("-", "")
            header += [f"X_{alt_tag}_mm", f"Y_{alt_tag}_mm"]
        header += ["robot_v", "robot_deg", "anchor_id", "range_raw_3d"]
        csv_writer.writerow(header)
        log_file.flush()
        print(f"📁 Tệp CSV kết quả      : {Path(out_filename).resolve()}")
    except StopIteration:
        pass
    except Exception as e:
        print(f"❌ Không thể tạo file CSV: {e}")
        sys.exit(1)

    if args.raw:
        try:
            raw_file = open(args.raw, "w", encoding="utf-8")
            raw_file.write("timestamp,anchor_id,range_raw_3d,robot_v,robot_deg\n")
            raw_file.flush()
            print(f"📁 Tệp dữ liệu thô      : {Path(args.raw).resolve()}")
        except Exception as e:
            print(f"❌ Không thể tạo file raw: {e}")
            sys.exit(1)

    try:
        tracker = RealtimeTracker(
            algo, anchors, anchor_height=args.height,
            theta_sign=args.theta_sign, theta_offset=args.theta_offset,
            v_scale=args.v_scale)
        alt_trackers = {
            name: RealtimeTracker(
                name, anchors, anchor_height=args.height,
                theta_sign=args.theta_sign, theta_offset=args.theta_offset,
                v_scale=args.v_scale)
            for name in alt_algos if not raw_only
        }
    except ValueError as e:
        print(f"❌ {e}")
        sys.exit(1)

    cur_pos = None
    print("-" * 72)
    print("▶️ BẮT ĐẦU GHI DỮ LIỆU THÔ" if raw_only else f"▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME: {algo}")
    if kb_teleop and kb_teleop.enabled:
        print("🕹️ ĐIỀU KHIỂN XE BẰNG BÀN PHÍM:")
        print(f"   [↑] / [W]: Tiến ({args.speed:.2f} m/s)   | [↓] / [S]: Lùi (-{args.speed:.2f} m/s)")
        print(f"   [←] / [A]: Xoay trái ({args.turn:.2f} rad/s) | [→] / [D]: Xoay phải (-{args.turn:.2f} rad/s)")
        print("   [+] / [-]: Tăng/Giảm tốc độ (±0.04) | [Space]: Phanh dừng khẩn cấp")
        print("   [Q] / [Ctrl+C]: Dừng xe và lưu file")
        print("   * Giữ phím để lái xe; thả phím xe tự hãm dừng sau 0.45s.")
    else:
        print("   Nhấn [Ctrl + C] bất kỳ lúc nào để dừng và lưu dữ liệu.")
    print("-" * 72)

    total_records = 0
    cycle_count = 0
    n_raw = 0
    raw_t0 = None
    start_time = time.time()
    last_print = start_time
    last_uwb_notice = start_time
    received_frames = 0
    rejected_frames = 0
    last_rejection = ''


    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Tín hiệu từ Robot: Đã hoàn thành lộ trình ($DONE)!")
                break

            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
            except Empty:
                now = time.time()
                if now - last_uwb_notice >= 5.0:
                    last_uwb_notice = now
                    byte_count = getattr(cir_reader, 'bytes_received', 0)
                    error = getattr(cir_reader, 'last_error', None)
                    print(f"\n[UWB] Chua co frame moi: bytes={byte_count}, "
                          f"frames={received_frames}, bo_qua={rejected_frames}, "
                          f"ket_qua={total_records}; loi={error or last_rejection or 'khong'}", flush=True)
                continue

            received_frames += 1
            clean_line = raw_line.rstrip("|").strip()
            # Only ID and range are required; ignore all remaining fields.
            parts = [p.strip() for p in clean_line.split(",", 2)[:2]]
            if len(parts) < 2:
                rejected_frames += 1
                last_rejection = 'frame thieu ID hoac khoang cach'
                if rejected_frames <= 3:
                    print(f"\n[UWB] Bo qua: {last_rejection}; dau frame={clean_line[:100]!r}", flush=True)
                continue

            raw_aid = parts[0].strip().lower()
            m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
            if not m:
                rejected_frames += 1
                last_rejection = f'anchor ID khong hop le: {raw_aid!r}'
                continue
            aid = m.group(1)
            if aid not in anchors:
                rejected_frames += 1
                last_rejection = f'anchor {aid} khong co trong setup'
                continue

            try:
                rng_raw = float(parts[1])
                if not (100.0 <= rng_raw <= 30000.0):
                    rejected_frames += 1
                    last_rejection = f'range ngoai gioi han: {rng_raw}'
                    continue
            except (ValueError, TypeError):
                rejected_frames += 1
                last_rejection = f'range khong phai so: {parts[1]!r}'
                continue

            cur_v, cur_deg = 0.0, 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            if raw_file:
                raw_file.write(f"{recv_time:.6f},{aid},{rng_raw:.6f},{cur_v:.6f},{cur_deg:.6f}\n")
                n_raw += 1
                if n_raw % 10 == 0:
                    raw_file.flush()
            if raw_only:
                total_records += 1
                continue

            cur_pos, _, cur_r2d = tracker.process_measurement(
                recv_time, aid, rng_raw, cur_v, cur_deg)
            alt_positions = [
                alt_tracker.process_measurement(
                    recv_time, aid, rng_raw, cur_v, cur_deg)[0]
                for alt_tracker in alt_trackers.values()
            ]
            # The first four measurements are startup samples; keep them off the UI.
            if (server and total_records >= 4 and tracker.initialized
                    and np.isfinite(cur_pos).all()):
                v_f, th_f = tracker.convert_imu(cur_v, cur_deg)
                server.broadcast({
                    "tag": args.tag, "algo": algo, "t": recv_time-start_time,
                    "x": float(cur_pos[0]), "y": float(cur_pos[1]),
                    "v": v_f, "theta": th_f, "log": tracker.core.get_log_str(),
                    "anchors": [{"id": short_id(k), "dist": float(cur_r2d.get(k, 0.0)),
                                 "los": 1, "prob_nlos": 0.0, "active": k in cur_r2d}
                                for k in anchor_keys],
                })

            total_records += 1
            now = time.time()
            elapsed_sec = round(now - start_time, 4)

            row = [
                f"{recv_time:.4f}",
                f"{elapsed_sec:.2f}",
                f"{cur_pos[0]:.2f}",
                f"{cur_pos[1]:.2f}",
            ]
            for pos in alt_positions:
                row += [f"{pos[0]:.2f}", f"{pos[1]:.2f}"]
            row += [f"{cur_v:.2f}", f"{cur_deg:.2f}", aid, f"{rng_raw:.2f}"]
            csv_writer.writerow(row)

            if total_records % 10 == 0:
                log_file.flush()

            if now - last_print >= 0.2:
                last_print = now
                cycle_count += 1
                fps = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]

                x_mm = cur_pos[0]
                y_mm = cur_pos[1]

                teleop_tag = f"[{kb_teleop.get_status_str():^9}] " if kb_teleop and kb_teleop.enabled else ""
                init_tag = "" if tracker.initialized else "[INIT] "

                print(
                    f"\r[{t_str}] [{algo} #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}{init_tag}"
                    f"X: {x_mm:7.1f} mm ({x_mm/1000.0:5.2f} m)  |  "
                    f"Y: {y_mm:7.1f} mm ({y_mm/1000.0:5.2f} m)  |  "
                    f"V: {cur_v:4.1f} mm/s  Yaw: {cur_deg:5.1f}°  | Ghi: {total_records} mẫu ",
                    end="",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⚠️ Đã nhận tín hiệu dừng từ người dùng (Ctrl + C)...")
    except Exception as e:
        print(f"\n\n❌ Lỗi trong quá trình hoạt động: {e}", file=sys.stderr)
    finally:
        stop_event.set()
        if kb_teleop:
            try:
                kb_teleop.stop()
            except Exception:
                pass
        if robot_reader:
            try:
                robot_reader.send_stop()
                robot_reader.join(timeout=0.5)
            except Exception:
                pass
        if cir_reader:
            try:
                cir_reader.join(timeout=0.5)
            except Exception:
                pass
        if sim_reader:
            try:
                sim_reader.join(timeout=0.5)
            except Exception:
                pass

        if log_file:
            log_file.flush()
            log_file.close()
        if raw_file:
            raw_file.flush()
            raw_file.close()
        if server:
            server.close()

        duration = time.time() - start_time
        print("=" * 72)
        print(f"              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU {'THÔ' if raw_only else 'ĐỊNH VỊ ' + algo}")
        print("=" * 72)
        if not raw_only:
            print(f"• File CSV kết quả         : {Path(out_filename).resolve()}")
        if args.raw:
            print(f"• File dữ liệu thô         : {Path(args.raw).resolve()} ({n_raw} chu kỳ)")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {duration:.2f} giây ({total_records/max(0.1, duration):.1f} Hz)")
        if cur_pos is not None:
            print(f"• Tọa độ {algo} kết thúc   : X = {cur_pos[0]:+.1f} mm ({cur_pos[0]/1000.0:+.3f} m)")
            print(f"                             Y = {cur_pos[1]:+.1f} mm ({cur_pos[1]/1000.0:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
