# -*- coding: utf-8 -*-
"""
mcc_offline.py  --  Chay tren LAPTOP (khong can Raspberry Pi / serial)
=======================================================================
"""

import argparse
import csv
import sys
import time
import math
import threading
import queue
import logging
import os

import numpy as np
from mcc_config import LEGACY_IMU_SPEED_SCALE
try:
    from PyQt5 import QtWidgets, QtCore, QtGui
    import pyqtgraph as pg
except ImportError:
    QtWidgets = QtCore = QtGui = pg = None

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("mcc_offline")

# ----------------------------------------------------------------------
#  Auto-clear trail config
# ----------------------------------------------------------------------
AUTO_CLEAR_INTERVAL_S = 1
CLEAR_CHUNK_SIZE      = 200

# ========================================================================
#  ANCHOR CONFIG
# ========================================================================
ANCHORS = np.array([[0.0, 0.0], [0.0, 8800.0], [4000.0, 8800.0], [4000.0, 0.0]], dtype=float)

ANCHOR_IDS    = ['1001', '1002', '1003', '1004']
THETA_SIGN = -1.0
THETA_OFFSET = 0.0
V_SCALE = 1.0
ANCHOR_HEIGHT = 1200.0   # mm (co dinh, bang --height mac dinh cua realtime_mcc.py)


def slant_to_ground(d_slant: float) -> float:
    """3D (slant) -> 2D. GIONG project_3d_to_2d() cua realtime_mcc.py:
    sqrt(max(10, r^2 - h^2))  (khong tra ve 0 -> tranh anchor co d=0)."""
    r2 = d_slant * d_slant - ANCHOR_HEIGHT * ANCHOR_HEIGHT
    return math.sqrt(max(10.0, r2))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


from mcc_config import (
    SFKF_R_UWB, SFKF_R_IMU_V, SFKF_R_IMU_THETA, SFKF_Q_XY,
    SFKF_Q_V, SFKF_Q_THETA, UKF_R_UWB_BASE, UKF_R_IMU_V,
    UKF_R_IMU_THETA, UKF_Q_XY, UKF_Q_V, UKF_Q_THETA,
    UKF_ALPHA, UKF_BETA, UKF_KAPPA, SFMCC_R_UWB,
    SFMCC_R_IMU_V, SFMCC_R_IMU_THETA, SFMCC_LAM_MIN, SFMCC_Q_XY,
    SFMCC_Q_V, SFMCC_Q_THETA, SFMCC_LAM_MAX, SFMCC_ALPHA,
    SFMCC_BETA, SFMCC_KAPPA, MCC_KERN_BW, MCC_R_UWB,
    MCC_LAM_MIN, MCC_Q_XY, MCC_LAM_MAX, MCC_ALPHA,
    MCC_BETA, MCC_KAPPA, GUKF_ALPHA, GUKF_BETA,
    GUKF_KAPPA, GUKF_Q_XY, GUKF_Q_V, GUKF_R_UWB,
    GUKF_GAUSS_SIGMA_SAMPLES, GUKF_GAUSS_WIN_LEN
)


def lse_weighted(distances: np.ndarray, weights: np.ndarray) -> np.ndarray:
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


from mcc_events import EventTracker

class LSETracker(EventTracker):
    label = 'LSE'

    def __init__(self):
        super().__init__(ANCHORS, -1, [1., 1.], 1.)


class SFKFTracker(EventTracker):
    label = 'SF-KF'

    def __init__(self):
        super().__init__(ANCHORS, 0, [SFKF_Q_XY, SFKF_Q_XY, SFKF_Q_V, SFKF_Q_THETA], SFKF_R_UWB, SFKF_R_IMU_V, SFKF_R_IMU_THETA)


class SFUKFTracker(EventTracker):
    label = 'SF-UKF'

    def __init__(self):
        super().__init__(ANCHORS, 1, [UKF_Q_XY, UKF_Q_XY, UKF_Q_V, UKF_Q_THETA], UKF_R_UWB_BASE, UKF_R_IMU_V, UKF_R_IMU_THETA, UKF_ALPHA, UKF_BETA, UKF_KAPPA)


class SFMCCUKFTracker(EventTracker):
    label = 'SF-MCCUKF'

    def __init__(self):
        super().__init__(ANCHORS, 2, [SFMCC_Q_XY, SFMCC_Q_XY, SFMCC_Q_V, SFMCC_Q_THETA], SFMCC_R_UWB, SFMCC_R_IMU_V, SFMCC_R_IMU_THETA, SFMCC_ALPHA, SFMCC_BETA, SFMCC_KAPPA, limits=(SFMCC_LAM_MIN, SFMCC_LAM_MAX))


class MCCUKFTracker(EventTracker):
    label = 'MCCUKF'

    def __init__(self):
        super().__init__(ANCHORS, 3, [MCC_Q_XY, MCC_Q_XY], MCC_R_UWB, alpha=MCC_ALPHA, beta=MCC_BETA, kappa=MCC_KAPPA, bw=MCC_KERN_BW, limits=(MCC_LAM_MIN, MCC_LAM_MAX))


class GUKFTracker(EventTracker):
    label = 'GUKF'

    def __init__(self):
        super().__init__(ANCHORS, 4, [GUKF_Q_XY, GUKF_Q_XY, GUKF_Q_V, GUKF_Q_V], GUKF_R_UWB, alpha=GUKF_ALPHA, beta=GUKF_BETA, kappa=GUKF_KAPPA, sigma=GUKF_GAUSS_SIGMA_SAMPLES, window=GUKF_GAUSS_WIN_LEN)


def load_measurements(filepath):
    """Read named CSV columns, or headerless timestamp,anchor_id,range_raw_3d,robot_v,robot_deg.

    Ignore result/CIR columns. robot_v is mm/s; robot_deg is raw yaw,
    converted using the same default theta=-robot_deg as realtime.
    Invalid records are skipped; an obsolete batch schema is rejected.
    """
    fields = ['timestamp', 'anchor_id', 'range_raw_3d', 'robot_v', 'robot_deg']
    rows = []
    ids = {key.lower().removeprefix('0x'): i for i, key in enumerate(ANCHOR_IDS)}
    with open(filepath, encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(line for line in f if line.strip() and not line.lstrip().startswith('#'))
        first = next(reader, None)
        if first is None:
            return rows
        first = [v.strip() for v in first]
        if first[0] == 'timestamp':
            missing = set(fields)-set(first)
            if missing:
                raise ValueError(f"Missing measurement columns: {sorted(missing)}; expected per-anchor data")
            indices = [first.index(key) for key in fields]
        else:
            if len(first) != 5:
                raise ValueError('Expected timestamp,anchor_id,range_raw_3d,robot_v,robot_deg')
            indices = list(range(5))
            import itertools
            reader = itertools.chain([first], reader)
        for parts in reader:
            try:
                ts, aid, distance, v, deg = [parts[i].strip() for i in indices]
                ai = ids[aid.lower().removeprefix('0x')]
                ts, distance, v, deg = map(float, (ts, distance, v, deg))
                if not all(math.isfinite(x) for x in (ts, distance, v, deg)) or distance <= 0:
                    continue
            except (ValueError, KeyError, IndexError):
                continue
            rows.append((ts, ai, slant_to_ground(distance), v*V_SCALE, wrap_deg(THETA_SIGN*deg + THETA_OFFSET)))
    return rows


def run_headless(input_path: str, algo: str, log_file: str):
    tracker_map = {'LSE': LSETracker(), 'SF-KF': SFKFTracker(), 'SF-UKF': SFUKFTracker(), 'SF-MCCUKF': SFMCCUKFTracker(), 'MCCUKF': MCCUKFTracker(), 'GUKF': GUKFTracker()}
    tracker = tracker_map[algo]
    rows = load_measurements(input_path)
    if not rows: return False
    prev_ts = None; n_written = 0
    with open(log_file, 'w', encoding='utf-8') as f:
        for ts, aid, distance, v, theta_deg in rows:
            dt = (ts - prev_ts) if prev_ts is not None else 0.05
            prev_ts = ts
            pos = tracker.step(dt, aid, distance, v, theta_deg)
            if np.any(np.isnan(pos)): continue
            f.write(tracker.get_log_str() + '\n')
            n_written += 1
    log.info(f"[HEADLESS] {input_path} -> {log_file}  ({n_written} diem)")
    return True

ALL_ALGOS = ['LSE', 'SF-KF', 'SF-UKF', 'SF-MCCUKF', 'MCCUKF', 'GUKF']

def run_all_single_file(input_path: str):
    any_ok = False
    for algo in ALL_ALGOS:
        ok = run_headless(input_path, algo, f"result_{algo}.txt")
        any_ok = any_ok or ok
    if not any_ok: sys.exit(1)

def run_data_folder(data_folder: str, algo: str = None, all_algos: bool = False):
    os.makedirs("result", exist_ok=True)
    algos = ALL_ALGOS if all_algos else [algo]
    any_ok = False
    for a in algos:
        for i in range(1, 6):
            input_path = os.path.join(data_folder, f"data{i}.txt")
            if not os.path.exists(input_path): continue
            ok = run_headless(input_path, a, f"result/result_{a}{i}.txt")
            any_ok = any_ok or ok
    if not any_ok: sys.exit(1)

def data_reader(filepath: str, data_queue: queue.Queue, speed: float, stop_event: threading.Event):
    try:
        rows = load_measurements(filepath)
    except Exception:
        stop_event.set()
        raise
    prev_ts = None
    for ts, aid, distance, v, theta_deg in rows:
        if stop_event.is_set(): break
        if speed > 0 and prev_ts is not None:
            delay = (ts - prev_ts) / speed
            if 0 < delay < 1.0: time.sleep(delay)
        prev_ts = ts
        while not stop_event.is_set():
            try:
                data_queue.put((ts, aid, distance, v, theta_deg), timeout=0.1)
                break
            except queue.Full:
                continue
    while not stop_event.is_set():
        try:
            data_queue.put(None, timeout=0.1)
            break
        except queue.Full:
            continue

TRAIL_LEN = 5000
WAYPOINTS = np.array([[800.0, 400.0], [3200.0, 400.0], [3200.0, 8000.0], [800.0, 8000.0], [800.0, 400.0]], dtype=float)

class LiveWindow(QtWidgets.QMainWindow if QtWidgets is not None else object):
    def __init__(self, algo: str, ui_queue: queue.Queue):
        super().__init__()
        self.algo = algo; self.ui_queue = ui_queue; self.trail = []; self._points_to_clear = 0
        self.setWindowTitle(f"MCC Offline - {algo}"); self.setGeometry(50, 50, 950, 720)
        self._build_ui()
        self._timer = QtCore.QTimer(); self._timer.timeout.connect(self._poll); self._timer.start(20)
        self._auto_clear_timer = QtCore.QTimer(); self._auto_clear_timer.timeout.connect(self._start_gradual_clear); self._auto_clear_timer.start(AUTO_CLEAR_INTERVAL_S * 1000)

    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background="w", foreground="k")
        cw = QtWidgets.QWidget(); self.setCentralWidget(cw); vb = QtWidgets.QVBoxLayout(cw); vb.setContentsMargins(10, 10, 10, 10)
        self.plot = pg.PlotWidget(); self.plot.showGrid(x=True, y=True, alpha=0.3)
        margin = 600; self.plot.setXRange(ANCHORS[:,0].min()-margin, ANCHORS[:,0].max()+margin, padding=0)
        self.plot.setYRange(ANCHORS[:,1].min()-margin, ANCHORS[:,1].max()+margin, padding=0); self.plot.setAspectLocked(True)
        vb.addWidget(self.plot)
        for i in range(4):
            self.plot.addItem(pg.PlotCurveItem(x=[WAYPOINTS[i,0], WAYPOINTS[i+1,0]], y=[WAYPOINTS[i,1], WAYPOINTS[i+1,1]], pen=pg.mkPen((0,200,0), width=2, style=QtCore.Qt.DashLine)))
        for i, (ax, ay) in enumerate(ANCHORS):
            self.plot.addItem(pg.ScatterPlotItem(x=[ax], y=[ay], size=15, symbol='s', brush='#1f6feb'))
        self._trail_item = pg.PlotCurveItem(pen=pg.mkPen((255, 160, 40, 160), width=6))
        self._dot_item = pg.ScatterPlotItem(size=18, symbol='o', brush=(255, 160, 40))
        self.plot.addItem(self._trail_item); self.plot.addItem(self._dot_item)
        info_row = QtWidgets.QHBoxLayout(); self._pos_lbl = QtWidgets.QLabel("X: --   Y: --"); self._stat_lbl = QtWidgets.QLabel("")
        info_row.addWidget(self._pos_lbl); info_row.addWidget(self._stat_lbl); vb.addLayout(info_row)

    def _start_gradual_clear(self): self._points_to_clear = len(self.trail)

    def _update_stat_lbl(self, log_str: str):
        try:
            if 'th=' in log_str: self._stat_lbl.setText(f"v = {log_str.split('v=')[-1].split('mm')[0]} mm/s  |  th = {log_str.split('th=')[-1].split('deg')[0]} deg")
            else: self._stat_lbl.setText(log_str)
        except Exception: self._stat_lbl.setText(log_str)

    def _poll(self):
        updated = False
        if self._points_to_clear > 0:
            chunk = min(CLEAR_CHUNK_SIZE, self._points_to_clear, len(self.trail))
            if chunk > 0: self.trail = self.trail[chunk:]; self._points_to_clear -= chunk; updated = True
        while True:
            try: item = self.ui_queue.get_nowait()
            except queue.Empty: break
            if item is None: self._timer.stop(); break
            pos, log_str = item; self.trail.append(pos); updated = True
            self._pos_lbl.setText(f"X: {pos[0]:.0f} mm   Y: {pos[1]:.0f} mm"); self._update_stat_lbl(log_str)
        if updated and self.trail:
            arr = np.array(self.trail); self._trail_item.setData(x=arr[:,0], y=arr[:,1]); self._dot_item.setData(x=[arr[-1,0]], y=[arr[-1,1]])

def fusion_thread(data_queue: queue.Queue, ui_queue: queue.Queue, log_file: str, algo: str, stop_event: threading.Event):
    tracker_map = {'LSE': LSETracker(), 'SF-KF': SFKFTracker(), 'SF-UKF': SFUKFTracker(), 'SF-MCCUKF': SFMCCUKFTracker(), 'MCCUKF': MCCUKFTracker(), 'GUKF': GUKFTracker()}
    tracker = tracker_map[algo]; prev_ts = None
    with open(log_file, 'w', encoding='utf-8') as f:
        while not stop_event.is_set():
            try: item = data_queue.get(timeout=0.5)
            except queue.Empty: continue
            if item is None: ui_queue.put(None); break
            ts, aid, distance, v_mm_s, theta_deg = item
            dt = (ts - prev_ts) if prev_ts is not None else 0.05
            prev_ts = ts
            pos = tracker.step(dt, aid, distance, v_mm_s, theta_deg)
            if np.any(np.isnan(pos)): continue
            log_str = tracker.get_log_str(); f.write(log_str + '\n')
            try: ui_queue.put_nowait((pos.copy(), log_str))
            except queue.Full: pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs='?', default=None)
    parser.add_argument('--algo', default='SF-MCCUKF', choices=['LSE', 'SF-KF', 'SF-UKF', 'SF-MCCUKF', 'MCCUKF', 'GUKF'])
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--out', default=None)
    parser.add_argument('--data_folder', default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--headless', action='store_true')
    speed_options = parser.add_mutually_exclusive_group()
    speed_options.add_argument('--v-scale', type=float, default=1.0)
    speed_options.add_argument('--legacy-imu-speed', dest='v_scale', action='store_const',
                               const=LEGACY_IMU_SPEED_SCALE,
                               help='Replay pre-calibration $IMU logs: 332.31 -> 146 mm/s')
    args = parser.parse_args()
    if not math.isfinite(args.v_scale) or args.v_scale <= 0:
        parser.error('--v-scale must be finite and > 0')
    global V_SCALE
    V_SCALE = args.v_scale

    if args.data_folder: run_data_folder(args.data_folder, args.algo, all_algos=args.all); return
    if not args.input: parser.error("input la bat buoc khi khong dung --data_folder")
    if args.all: run_all_single_file(args.input); return

    if args.headless:
        run_headless(args.input, args.algo, args.out or f"result_{args.algo}.txt")
        return
    if pg is None:
        parser.error("GUI requires PyQt5 and pyqtgraph; use --headless or --all")

    os.makedirs("result", exist_ok=True); log_file = args.out or f"result/result_{args.algo}.txt"
    stop_event = threading.Event(); data_queue = queue.Queue(maxsize=200); ui_queue = queue.Queue(maxsize=500)
    t_reader = threading.Thread(target=data_reader, args=(args.input, data_queue, args.speed, stop_event), daemon=True)
    t_fusion = threading.Thread(target=fusion_thread, args=(data_queue, ui_queue, log_file, args.algo, stop_event), daemon=True)
    t_reader.start(); t_fusion.start()
    app = QtWidgets.QApplication(sys.argv); win = LiveWindow(args.algo, ui_queue); win.show()
    app.aboutToQuit.connect(stop_event.set); sys.exit(app.exec_())

if __name__ == "__main__":
    main()
