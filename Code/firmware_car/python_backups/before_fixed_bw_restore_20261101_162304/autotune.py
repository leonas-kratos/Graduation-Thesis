# -*- coding: utf-8 -*-
"""
USAGE
-----
Input: named CSV columns timestamp,anchor_id,range_raw_3d,robot_v,robot_deg.
Each row is one range event; the loader is shared with mcc_offline.py.
CHE DO 1 FILE (mac dinh, giong het ban single-file cu):
    python autotune.py data.txt SF-MCCUKF --coarse-trials 300 --fine-trials 500
    python autotune.py data.txt MCCUKF --coarse-trials 300 --fine-trials 500
    python autotune.py data.txt SF-KF --coarse-trials 300 --fine-trials 500
    python autotune.py data.txt SF-UKF --coarse-trials 300 --fine-trials 500
    python autotune.py data.txt GUKF --coarse-trials 300 --fine-trials 500

CHE DO NHIEU FILE / FOLDER (--data_folder, giong het ban multi-file cu):
    python autotune.py run_A SF-MCCUKF --data_folder ./data_folder --coarse-trials 300 --fine-trials 500

    (positional data_path o day, "run_A", chi dung de dat ten file .db
    cho de phan biet cac lan chay khac nhau)
    
Moi pha duoc luu vao 1 file sqlite rieng, resume/extend duoc:
    che do 1 file:    <ALGO>_coarse_study.db              <ALGO>_fine_study.db
    che do folder:    <ALGO>_<tag>_n<N>_coarse_study.db   <ALGO>_<tag>_n<N>_fine_study.db
    (tag = ten thu muc --data_folder, N = so file .txt trong do)

Ket thuc pha fine, luu bo tham so vao mcc_config.py (realtime/offline dung
chung). SF-MCCUKF tu tinh bandwidth theo van toc va innovation, khong tune BW.
Study moi co suffix phien ban adaptive BW va he so van toc, tach khoi study cu.
"""

import sys
import os
import time
import logging
import argparse
import importlib.util
import types
import numpy as np
from mcc_config import LEGACY_IMU_SPEED_SCALE
from scipy.spatial import cKDTree

logging.disable(logging.CRITICAL)  # mcc_offline.py logs on every tracker
# init; silence it, it's just noise across hundreds of trials

try:
    import optuna
    from optuna.samplers import TPESampler
except ImportError:
    # JIT verification imports the loader/runners without running a study.
    optuna = None
    TPESampler = None

if optuna is not None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)

MCC_MODULE_PATH = os.environ.get("MCC_MODULE_PATH", "mcc_offline.py")
NUM_JOBS = int(os.environ.get("NUM_JOBS", "1"))  # bump this on multi-core machines

WAYPOINTS = np.array([[800.0, 400.0], [3200.0, 400.0], [3200.0, 8000.0], [800.0, 8000.0], [800.0, 400.0]], dtype=float)
SPEED = 330.0
GT_SPACING = 5.0

DEFAULT_COARSE_TRIALS = 150
DEFAULT_FINE_TRIALS = 250
# how many orders of magnitude wide the fine-phase range is, centered
# on the coarse-phase best value (log-scale params only)
FINE_ZOOM_DECADES = 1.0


# ─────────────────────────────────────────────────────────────────
#  1. Load mcc_offline.py as a live, mutable module
# ─────────────────────────────────────────────────────────────────
def load_mcc_module(path=MCC_MODULE_PATH):
    spec = importlib.util.spec_from_file_location("mcc_offline_live", path)
    mod = importlib.util.module_from_spec(spec)
    # mcc_offline.py imports PyQt5 / pyqtgraph at top level for the GUI
    # classes we don't need here. If those aren't installed in this env,
    # stub them out so the import still succeeds -- we never touch the
    # GUI classes.

    class _StubInstance:
        def __getattr__(self, item):
            return _StubInstance()

        def __call__(self, *a, **kw):
            return _StubInstance()

        def __getitem__(self, item):
            return _StubInstance()

    class _StubMeta(type):
        def __getattr__(cls, item):
            return _StubMeta(
                item,
                (),
                {
                    "__init__": lambda self, *a, **kw: None,
                    "__getattr__": lambda self, item: _StubInstance(),
                    "__call__": lambda self, *a, **kw: _StubInstance(),
                },
            )

    _StubBase = _StubMeta(
        "Stub",
        (),
        {
            "__init__": lambda self, *a, **kw: None,
            "__getattr__": lambda self, item: _StubInstance(),
            "__call__": lambda self, *a, **kw: _StubInstance(),
        },
    )

    # order matters: create the submodules FIRST (with __getattr__
    # already attached), then create PyQt5 itself and point .QtWidgets
    # etc. at the already-configured submodules.
    for fake in (
        "PyQt5.QtWidgets",
        "PyQt5.QtCore",
        "PyQt5.QtGui",
        "pyqtgraph",
        "PyQt5",
    ):
        if fake in sys.modules:
            continue
        m = types.ModuleType(fake)
        m.__getattr__ = lambda item: _StubBase
        if fake == "pyqtgraph":
            m.setConfigOptions = lambda **kw: None
            m.setConfigOption = lambda *a, **kw: None
            m.mkPen = lambda *a, **kw: _StubInstance()
        if fake == "PyQt5":
            m.QtWidgets = sys.modules["PyQt5.QtWidgets"]
            m.QtCore = sys.modules["PyQt5.QtCore"]
            m.QtGui = sys.modules["PyQt5.QtGui"]
        sys.modules[fake] = m
    spec.loader.exec_module(mod)
    return mod


# ─────────────────────────────────────────────────────────────────
#  2. Ground truth + RMSE metric
# ─────────────────────────────────────────────────────────────────
def build_ground_truth(waypoints, speed, spacing=GT_SPACING):
    segs = np.diff(waypoints, axis=0)
    seg_len = np.linalg.norm(segs, axis=1)
    total_dist = seg_len.sum()
    n_points = max(int(total_dist / spacing), 2)
    cum_dist = np.concatenate([[0], np.cumsum(seg_len)])
    query_dist = np.linspace(0, total_dist, n_points)
    gt = np.zeros((n_points, 2))
    for i, d in enumerate(query_dist):
        idx = np.clip(np.searchsorted(cum_dist, d, "right") - 1, 0, len(segs) - 1)
        frac = (d - cum_dist[idx]) / (seg_len[idx] + 1e-9)
        gt[i] = waypoints[idx] + frac * segs[idx]
    return gt


GT_XY = build_ground_truth(WAYPOINTS, SPEED, GT_SPACING)
GT_TREE = cKDTree(GT_XY)


def rmse_against_gt(pos_xy):
    if len(pos_xy) < 10:  # too few valid fixes -> treat as failure
        return float("inf")
    errors, _ = GT_TREE.query(pos_xy)
    return float(np.sqrt(np.mean(errors**2)))


def load_data(filepath, mod):
    return mod.load_measurements(filepath)


def resolve_data_paths(data_folder):
    """data_folder la 1 thu muc chua nhieu .txt. Lay tat ca *.txt trong
    do, sort theo ten (data1.txt, data2.txt, ...) de thu tu on dinh
    giua cac lan chay."""
    if not os.path.isdir(data_folder):
        print(f"[ERROR] --data_folder {data_folder} khong phai 1 thu muc hop le.")
        sys.exit(1)
    paths = sorted(
        os.path.join(data_folder, fn)
        for fn in os.listdir(data_folder)
        if fn.lower().endswith(".txt")
    )
    if not paths:
        print(f"[ERROR] Khong tim thay file .txt nao trong {data_folder}")
        sys.exit(1)
    return paths


def load_all_datasets(data_paths, mod):
    """Tra ve list cac 'rows' -- moi phan tu la du lieu da parse cua 1 file."""
    datasets = []
    for p in data_paths:
        rows = load_data(p, mod)
        print(f"[LOAD] {p}: {len(rows)} rows")
        datasets.append(rows)
    return datasets


# ─────────────────────────────────────────────────────────────────
#  3. Run one tracker instance over one dataset / over multiple
#
#  If jit_trackers.py + numba are importable, SF-KF / SF-UKF /
#  SF-MCCUKF / MCCUKF run through the jitted full-loop implementation
#  instead of the Python class -- same formulas, faster per trial (see
#  jit_trackers.py header for why + the numerical-chaos caveat on the
#  3 UKF-based trackers). LSE always uses the plain Python path.
#  Falls back to the original per-step Python loop automatically if
#  jit_trackers.py or numba isn't available.
# ─────────────────────────────────────────────────────────────────
try:
    import jit_trackers as _jt
    _JIT_AVAILABLE = True
except ImportError:
    _JIT_AVAILABLE = False

def _anchors(mod):
    """ANCHORS lay thang tu mcc_offline (khong dung ban hard-code trong jit_trackers)."""
    return np.ascontiguousarray(mod.ANCHORS, dtype=np.float64)


_JIT_RUNNERS = {
    "SF-KF": lambda mod, rows_arr: _jt.run_sfkf_jit(
        rows_arr, _anchors(mod),
        mod.SFKF_R_UWB, mod.SFKF_R_IMU_V, mod.SFKF_R_IMU_THETA,
        mod.SFKF_Q_XY, mod.SFKF_Q_V, mod.SFKF_Q_THETA),
    "SF-UKF": lambda mod, rows_arr: _jt.run_sfukf_jit(
        rows_arr, _anchors(mod),
        mod.UKF_R_UWB_BASE, mod.UKF_R_IMU_V, mod.UKF_R_IMU_THETA,
        mod.UKF_Q_XY, mod.UKF_Q_V, mod.UKF_Q_THETA,
        mod.UKF_ALPHA, mod.UKF_BETA, mod.UKF_KAPPA),
    "SF-MCCUKF": lambda mod, rows_arr: _jt.run_sfmccukf_jit(
        rows_arr, _anchors(mod),
        mod.SFMCC_R_UWB, mod.SFMCC_R_IMU_V,
        mod.SFMCC_R_IMU_THETA, mod.SFMCC_LAM_MIN, mod.SFMCC_LAM_MAX,
        mod.SFMCC_Q_XY, mod.SFMCC_Q_V, mod.SFMCC_Q_THETA,
        mod.SFMCC_ALPHA, mod.SFMCC_BETA, mod.SFMCC_KAPPA),
    "MCCUKF": lambda mod, rows_arr: _jt.run_mccukf_jit(
        rows_arr, _anchors(mod),
        mod.MCC_KERN_BW, mod.MCC_R_UWB, mod.MCC_LAM_MIN, mod.MCC_LAM_MAX,
        mod.MCC_Q_XY, mod.MCC_ALPHA, mod.MCC_BETA, mod.MCC_KAPPA),
    "GUKF": lambda mod, rows_arr: _jt.run_gukf_jit(
        rows_arr, _anchors(mod),
        mod.GUKF_Q_XY, mod.GUKF_Q_V, mod.GUKF_R_UWB,
        mod.GUKF_GAUSS_SIGMA_SAMPLES, mod.GUKF_GAUSS_WIN_LEN,
        mod.GUKF_ALPHA, mod.GUKF_BETA, mod.GUKF_KAPPA),
}

# populated by main() once algo_name is known, so run_tracker() calls
# (from either single-file or multi-file objective) can dispatch to
# the jit path without threading an extra argument through everything.
_ACTIVE_ALGO_NAME = None

# rows (a Python list, identified by id()) -> pre-converted np.ndarray,
# memoized so repeated trials on the same dataset don't reconvert.
_ROWS_ARRAY_CACHE = {}


def _rows_to_array(rows):
    key = id(rows)
    cached = _ROWS_ARRAY_CACHE.get(key)
    if cached is not None:
        return cached
    arr = np.array(rows, dtype=np.float64)
    _ROWS_ARRAY_CACHE[key] = arr
    return arr


def run_tracker(mod, tracker_cls, rows):
    """Chay 1 tracker tren 1 dataset (list rows cua 1 file), tra ve RMSE."""
    if _JIT_AVAILABLE and _ACTIVE_ALGO_NAME in _JIT_RUNNERS:
        rows_arr = _rows_to_array(rows)
        positions = _JIT_RUNNERS[_ACTIVE_ALGO_NAME](mod, rows_arr)
        if len(positions) == 0:
            return float("inf")
        return rmse_against_gt(positions)

    # fallback: original per-step Python loop (LSE always goes here)
    tracker = tracker_cls()
    prev_ts = None
    positions = []
    for ts, aid, distance, v, theta in rows:
        dt = (ts - prev_ts) if prev_ts is not None else 0.05
        prev_ts = ts
        pos = tracker.step(dt, aid, distance, v, theta)
        if not np.any(np.isnan(pos)):
            positions.append(pos.copy())
    if not positions:
        return float("inf")
    return rmse_against_gt(np.array(positions))


def run_tracker_multi(mod, tracker_cls, datasets):
    """Chay tracker rieng biet (instance moi / state rieng) tren tung
    dataset roi lay RMSE trung binh. Dung cho che do --data_folder."""
    rmses = []
    for rows in datasets:
        r = run_tracker(mod, tracker_cls, rows)
        rmses.append(r)
    if any(not np.isfinite(r) for r in rmses):
        return float("inf"), rmses
    return float(np.mean(rmses)), rmses


# ─────────────────────────────────────────────────────────────────
#  4. Parameter spaces (COARSE = range rong) -- ONE PLACE TO EDIT neu
#     ban doi ten / them / bo hang so trong mcc_offline.py.
#     Format: "CONST_NAME": ("float"|"int", low, high, kwargs)
#
#     Cac key ket thuc "_GAP" la pseudo-param (khong phai hang so thuc
#     trong module) dung de suy ra LAM_MAX = LAM_MIN + GAP mot cach an
#     toan -- xem LAM_GAP_DERIVED ben duoi.
# ─────────────────────────────────────────────────────────────────
# --- TRAN CHO R / Q (dung chung de offline == realtime, khong bi "thoi phong") ---
# R lon  -> bo loc tin do kha it vao do UWB/IMU -> tre pha, khong hoi tu kip -> khong realtime duoc.
# Neu autotune cham tran R_*_MAX thi KHONG nen noi tran de ep RMSE thap hon; nen xem lai mo hinh/du lieu.
R_UWB_MAX = 1000.0     # mm^2  (realtime hien tai: 5 .. 500)
R_IMU_MAX = 100.0      # (mm/s)^2 va rad^2-scale cua theta
Q_MAX = 100.0
Q_THETA_MAX = 10.0

COARSE_SPACES = {
    "SF-KF": {
        "SFKF_R_UWB": ("float", 5, R_UWB_MAX, {"log": True}),
        "SFKF_R_IMU_V": ("float", 1, R_IMU_MAX, {"log": True}),
        "SFKF_R_IMU_THETA": ("float", 1, R_IMU_MAX, {"log": True}),
        "SFKF_Q_XY": ("float", 1e-4, Q_MAX, {"log": True}),
        "SFKF_Q_V": ("float", 1e-4, Q_MAX, {"log": True}),
        "SFKF_Q_THETA": ("float", 1e-4, Q_THETA_MAX, {"log": True}),
    },
    "SF-UKF": {
        "UKF_R_UWB_BASE": ("float", 1, R_UWB_MAX, {"log": True}),
        "UKF_R_IMU_V": ("float", 1, R_IMU_MAX, {"log": True}),
        "UKF_R_IMU_THETA": ("float", 1, R_IMU_MAX, {"log": True}),
        "UKF_Q_XY": ("float", 1e-4, Q_MAX, {"log": True}),
        "UKF_Q_V": ("float", 1e-4, Q_MAX, {"log": True}),
        "UKF_Q_THETA": ("float", 1e-4, Q_THETA_MAX, {"log": True}),
    },
    "SF-MCCUKF": {
        "SFMCC_R_UWB": ("float", 1, R_UWB_MAX, {"log": True}),
        "SFMCC_R_IMU_V": ("float", 0.1, R_IMU_MAX, {"log": True}),
        "SFMCC_R_IMU_THETA": ("float", 0.1, R_IMU_MAX, {"log": True}),
        # LAM_MIN va LAM_MAX KHONG doc lap: LAM_MAX = LAM_MIN + GAP
        "SFMCC_LAM_MIN": ("float", 1e-3, 1.0, {"log": True}),
        "SFMCC_LAM_GAP": ("float", 1e-2, 50.0, {"log": True}),
        "SFMCC_Q_XY": ("float", 1e-4, Q_MAX, {"log": True}),
        "SFMCC_Q_V": ("float", 1e-4, Q_MAX, {"log": True}),
        "SFMCC_Q_THETA": ("float", 1e-4, Q_THETA_MAX, {"log": True}),
    },
    "MCCUKF": {
        "MCC_KERN_BW": ("float", 50, 5000, {"log": True}),
        "MCC_R_UWB": ("float", 5, R_UWB_MAX, {"log": True}),
        "MCC_LAM_MIN": ("float", 1e-2, 1.0, {"log": True}),
        "MCC_LAM_GAP": ("float", 1, 50.0, {"log": True}),
        "MCC_Q_XY": ("float", 1e-2, Q_MAX, {"log": True}),
    },
    "GUKF": {
        "GUKF_Q_XY": ("float", 1e-2, 5000, {"log": True}),
        "GUKF_Q_V": ("float", 1e-3, 500, {"log": True}),
        "GUKF_R_UWB": ("float", 0.1, R_UWB_MAX, {"log": True}),
        # Cua so lam muot GAN NHAN QUA phai NGAN de realtime: win_len <= 100 mau,
        # sigma <= 50 mau (ban cu 300/900 mau = vai chuc giay tre pha, khong realtime).
        "GUKF_GAUSS_SIGMA_SAMPLES": ("float", 1, 50, {"log": True}),
        "GUKF_GAUSS_WIN_LEN": ("int", 3, 100, {"log": True}),
    },
}

# gap_pseudo_param -> (min_const_name, max_const_name)
LAM_GAP_DERIVED = {
    "SFMCC_LAM_GAP": ("SFMCC_LAM_MIN", "SFMCC_LAM_MAX"),
    "MCC_LAM_GAP": ("MCC_LAM_MIN", "MCC_LAM_MAX"),
}

TRACKER_CLASS_NAMES = {
    "LSE": "LSETracker",
    "SF-KF": "SFKFTracker",
    "SF-UKF": "SFUKFTracker",
    "SF-MCCUKF": "SFMCCUKFTracker",
    "MCCUKF": "MCCUKFTracker",
    "GUKF": "GUKFTracker",
}


# ─────────────────────────────────────────────────────────────────
#  5. Build a NARROW fine-phase space from coarse-phase best params
# ─────────────────────────────────────────────────────────────────
def build_fine_space(coarse_space, coarse_best_params, zoom_decades=FINE_ZOOM_DECADES):
    """
    Voi moi tham so trong coarse_space, thu hep range quanh gia tri tot
    nhat cua pha coarse (coarse_best_params[name]). Tham so log-scale
    duoc +/- zoom_decades trong khong gian log10 (clamp lai trong bien
    goc cua coarse de khong bao gio tim NGOAI vung coarse da xet). Tham
    so linear-scale duoc +/- 5% do rong range goc.
    """
    fine_space = {}
    for name, (kind, low, high, kw) in coarse_space.items():
        best_val = coarse_best_params.get(name)
        if best_val is None:
            # coarse study didn't sample this param (e.g. it was
            # skipped because the module attr didn't exist) -- keep
            # the coarse range as-is so fine phase doesn't crash.
            fine_space[name] = (kind, low, high, kw)
            continue

        is_log = kw.get("log", False)
        if is_log and best_val > 0:
            log_best = np.log10(best_val)
            new_low = 10 ** (log_best - zoom_decades)
            new_high = 10 ** (log_best + zoom_decades)
        else:
            width = high - low
            new_low = best_val - 0.05 * width
            new_high = best_val + 0.05 * width

        new_low = max(new_low, low)
        new_high = min(new_high, high)
        if new_low >= new_high:
            span = max(abs(best_val) * 0.1, 1e-9)
            new_low = max(best_val - span, low)
            new_high = min(best_val + span, high)

        fine_space[name] = (kind, new_low, new_high, kw)
    return fine_space


# ─────────────────────────────────────────────────────────────────
#  6. Objective builder (dung chung cho ca coarse/fine, ca 2 che do
#     single-file va multi-file --data_folder)
# ─────────────────────────────────────────────────────────────────
def make_objective(mod, tracker_cls_name, datasets, space, multi_file):
    """datasets: neu multi_file=False, day la 1 list 'rows' (1 file).
    Neu multi_file=True, day la list cac 'rows' (nhieu file)."""
    active_space = {}
    for const_name, spec in space.items():
        if const_name in LAM_GAP_DERIVED:
            min_name, max_name = LAM_GAP_DERIVED[const_name]
            if hasattr(mod, min_name) and hasattr(mod, max_name):
                active_space[const_name] = spec
            else:
                print(
                    f"[WARN] {min_name}/{max_name} not found in {MCC_MODULE_PATH} "
                    f"-- skipping derived pair {const_name}"
                )
            continue
        if hasattr(mod, const_name):
            active_space[const_name] = spec
        else:
            print(f"[WARN] {const_name} not found in {MCC_MODULE_PATH} -- skipping")

    def objective(trial):
        sampled = {}
        for const_name, (kind, low, high, kw) in active_space.items():
            if low > high:
                low, high = high, low
            if kind == "float":
                val = trial.suggest_float(const_name, low, high, **kw)
            elif kind == "int":
                val = trial.suggest_int(const_name, int(low), int(high), **kw)
            else:
                raise ValueError(kind)
            sampled[const_name] = val

        for const_name, val in sampled.items():
            if const_name in LAM_GAP_DERIVED:
                continue
            setattr(mod, const_name, val)

        for gap_name, (min_name, max_name) in LAM_GAP_DERIVED.items():
            if gap_name not in sampled:
                continue
            lam_min = sampled[min_name]
            lam_max = lam_min + sampled[gap_name]
            setattr(mod, min_name, lam_min)
            setattr(mod, max_name, lam_max)

        cls = getattr(mod, tracker_cls_name)
        try:
            if multi_file:
                avg_rmse, per_file_rmse = run_tracker_multi(mod, cls, datasets)
                trial.set_user_attr("per_file_rmse", per_file_rmse)
                return avg_rmse
            else:
                return run_tracker(mod, cls, datasets)
        except Exception:
            return float("inf")

    return objective, active_space


def resolve_lam_gap_params(best_params):
    """
    Expand LAM_GAP pseudo-params in a best_params dict into the real
    module constant (LAM_MAX), for printing/reporting purposes.
    Returns a new dict with "_GAP" keys replaced by the real MAX name.
    """
    resolved = dict(best_params)
    for gap_name, (min_name, max_name) in LAM_GAP_DERIVED.items():
        if gap_name in resolved:
            lam_min = resolved.get(min_name)
            gap = resolved.pop(gap_name)
            if lam_min is not None:
                resolved[max_name] = lam_min + gap
    return resolved


# ─────────────────────────────────────────────────────────────────
#  7. Run one phase (coarse or fine) and return the study
# ─────────────────────────────────────────────────────────────────
def run_phase(mod, tracker_cls_name, datasets, space, study_name, n_trials, multi_file):
    objective, active_space = make_objective(mod, tracker_cls_name, datasets, space, multi_file)
    print(f"\n[TUNE] optimizing: {list(active_space.keys())}")

    storage = f"sqlite:///{study_name}.db"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=TPESampler(seed=42),
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=0),
    )

    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, n_jobs=NUM_JOBS, show_progress_bar=False)
    elapsed = time.time() - t0

    label = "avg RMSE" if multi_file else "best RMSE"
    print(
        f"[DONE] {n_trials} trials in {elapsed:.1f}s "
        f"({elapsed/max(n_trials,1):.2f}s/trial) -> {label} = {study.best_value:.1f} mm"
    )
    return study, active_space


def print_result_block(title, study, data_paths, baseline_avg, multi_file):
    print(f"\n=== {title} ===")
    label = "avg RMSE" if multi_file else "RMSE"
    print(f"{label} = {study.best_value:.1f} mm  (baseline was {baseline_avg:.1f} mm)")
    if multi_file:
        best_per_file = study.best_trial.user_attrs.get("per_file_rmse")
        if best_per_file:
            for p, r in zip(data_paths, best_per_file):
                print(f"    {os.path.basename(p)}: {r:.1f} mm")
    resolved = resolve_lam_gap_params(study.best_params)
    print("Params to save in mcc_config.py (shared by realtime/offline; SF bandwidth is automatic):")
    for k, v in resolved.items():
        print(f"{k} = {v:.6g}")


# ─────────────────────────────────────────────────────────────────
#  8. Main
# ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Coarse-then-fine Optuna tuning for mcc_offline.py trackers. "
        "Default: tune on a single data file. Pass --data_folder to tune on the "
        "average RMSE over every .txt file in a folder instead."
    )
    parser.add_argument(
        "data_path",
        help="Duong dan file .txt de tune (che do mac dinh). "
        "Neu dung --data_folder, gia tri nay CHI dung de dat ten study/db "
        "(khong doc du lieu tu day) -- co the truyen ten bat ky, vi du 'run_A'.",
    )
    parser.add_argument("algo", choices=list(COARSE_SPACES.keys()))
    parser.add_argument(
        "--data_folder",
        default=None,
        help="Neu duoc truyen: chuyen sang che do multi-file -- tune tren RMSE "
        "TRUNG BINH cua tat ca file *.txt trong thu muc nay (thay vi data_path). "
        "Khong truyen co nay -> che do 1 file mac dinh (dung data_path).",
    )
    parser.add_argument("--coarse-trials", type=int, default=DEFAULT_COARSE_TRIALS)
    parser.add_argument("--fine-trials", type=int, default=DEFAULT_FINE_TRIALS)
    speed_options = parser.add_mutually_exclusive_group()
    speed_options.add_argument('--v-scale', type=float, default=1.0)
    speed_options.add_argument('--legacy-imu-speed', dest='v_scale', action='store_const',
                               const=LEGACY_IMU_SPEED_SCALE,
                               help='Only for old $IMU logs: 332.31 -> 146 mm/s')
    parser.add_argument(
        "--phase",
        choices=["both", "coarse", "fine"],
        default="both",
        help="Run both phases (default), or just one (e.g. re-run fine "
        "with more trials without repeating coarse).",
    )
    parser.add_argument(
        "--zoom-decades",
        type=float,
        default=FINE_ZOOM_DECADES,
        help="How many log10 decades wide (each side) the fine phase "
        "range is, centered on the coarse best value. Default: 1.0 "
        "(so the fine range spans 2 decades total).",
    )
    args = parser.parse_args()
    if optuna is None:
        parser.error('Autotune requires optuna: python3 -m pip install --user optuna')
    if not np.isfinite(args.v_scale) or args.v_scale <= 0:
        parser.error('--v-scale must be finite and > 0')

    algo_name = args.algo
    multi_file = args.data_folder is not None

    global _ACTIVE_ALGO_NAME
    _ACTIVE_ALGO_NAME = algo_name
    if _JIT_AVAILABLE and algo_name in _JIT_RUNNERS:
        print(f"[JIT] numba available -- {algo_name} trials will use jit_trackers.py "
              f"(same formulas, faster; first trial pays a one-time compile cost)")
    elif algo_name != "LSE":
        print(f"[JIT] numba/jit_trackers.py not available -- falling back to plain "
              f"Python per-step loop (slower). pip install numba to speed this up.")

    print(f"[LOAD] module: {MCC_MODULE_PATH}")
    mod = load_mcc_module()
    mod.V_SCALE = args.v_scale

    tracker_cls_name = TRACKER_CLASS_NAMES[algo_name]
    if not hasattr(mod, tracker_cls_name):
        print(
            f"[ERROR] {tracker_cls_name} not found in {MCC_MODULE_PATH}. "
            f"If you renamed the class, update TRACKER_CLASS_NAMES."
        )
        sys.exit(1)

    default_cls = getattr(mod, tracker_cls_name)

    if multi_file:
        data_paths = resolve_data_paths(args.data_folder)
        print(f"[LOAD] {len(data_paths)} data file(s): {[os.path.basename(p) for p in data_paths]}")
        datasets = load_all_datasets(data_paths, mod)

        t0 = time.time()
        baseline_avg, baseline_per_file = run_tracker_multi(mod, default_cls, datasets)
        print(
            f"[BASELINE] current constants in {MCC_MODULE_PATH} -> "
            f"avg RMSE={baseline_avg:.1f} mm  ({time.time()-t0:.2f}s/run)"
        )
        for p, r in zip(data_paths, baseline_per_file):
            print(f"    {os.path.basename(p)}: {r:.1f} mm")

        data_tag = os.path.basename(os.path.normpath(args.data_folder))
        study_name_fn = lambda phase: f"{algo_name}_{data_tag}_n{len(data_paths)}_{phase}_study"
    else:
        print(f"[LOAD] data:   {args.data_path}")
        rows = load_data(args.data_path, mod)
        print(f"[LOAD] {len(rows)} rows")
        data_paths = [args.data_path]
        datasets = rows  # a single 'rows' list, not a list-of-datasets

        t0 = time.time()
        baseline_avg = run_tracker(mod, default_cls, rows)
        print(
            f"[BASELINE] current constants in {MCC_MODULE_PATH} -> "
            f"RMSE={baseline_avg:.1f} mm  ({time.time()-t0:.2f}s/run)"
        )

        study_name_fn = lambda phase: f"{algo_name}_{phase}_study"

    # Never resume fixed-bandwidth or differently scaled velocity objectives.
    original_study_name = study_name_fn
    profile = f"auto_bw_v1_vscale{args.v_scale:.10g}" if algo_name == 'SF-MCCUKF' else f"vscale{args.v_scale:.10g}"
    study_name_fn = lambda phase: original_study_name(phase) + '_' + profile
    print(f"[PROFILE] {profile}; input velocity scale = {args.v_scale:.10g}")
    coarse_space = COARSE_SPACES[algo_name]
    coarse_study = None

    # ── pha coarse ──
    if args.phase in ("both", "coarse"):
        coarse_study, _ = run_phase(
            mod, tracker_cls_name, datasets, coarse_space,
            study_name_fn("coarse"), args.coarse_trials, multi_file,
        )
        print_result_block(
            f"COARSE best for {algo_name}"
            + (f" (avg over {len(data_paths)} files)" if multi_file else ""),
            coarse_study, data_paths, baseline_avg, multi_file,
        )

    if args.phase == "coarse":
        print("\n[DONE] --phase coarse only; chay lai voi --phase fine de tinh chinh.")
        return

    # ── pha fine ──
    if args.phase == "fine":
        coarse_study_name = study_name_fn("coarse")
        coarse_storage = f"sqlite:///{coarse_study_name}.db"
        try:
            coarse_study = optuna.load_study(study_name=coarse_study_name, storage=coarse_storage)
        except Exception:
            print(
                f"[ERROR] Khong tim thay coarse study o {coarse_study_name}.db. "
                f"Chay --phase coarse (hoac --phase both) truoc."
            )
            sys.exit(1)
        print(f"\n[LOADED] coarse study tu dia, best value = {coarse_study.best_value:.1f} mm")

    fine_space = build_fine_space(coarse_space, coarse_study.best_params, args.zoom_decades)
    print(f"\n[FINE] range thu hep (+/-{args.zoom_decades} bac quanh coarse best):")
    for k, (kind, low, high, kw) in fine_space.items():
        print(f"  {k}: [{low:.6g}, {high:.6g}]")

    fine_study, _ = run_phase(
        mod, tracker_cls_name, datasets, fine_space,
        study_name_fn("fine"), args.fine_trials, multi_file,
    )

    print(f"\n{'='*60}")
    print(f"FINAL RESULT for {algo_name}"
          + (f" (avg over {len(data_paths)} files)" if multi_file else ""))
    print(f"{'='*60}")
    print(f"  baseline (current file constants): {baseline_avg:.1f} mm")
    if coarse_study is not None:
        print(f"  coarse best:                       {coarse_study.best_value:.1f} mm")
    print(f"  fine best:                         {fine_study.best_value:.1f} mm")
    improvement = baseline_avg - fine_study.best_value
    pct = (improvement / baseline_avg * 100) if baseline_avg not in (0, float("inf")) else 0
    print(f"  improvement over baseline:         {improvement:+.1f} mm ({pct:+.1f}%)")

    print_result_block(f"FINE best for {algo_name}", fine_study, data_paths, baseline_avg, multi_file)

    print(f"\n[TIP] resume/extend fine search voi nhieu trial hon:")
    speed_flag = f" --v-scale {args.v_scale:.15g}" if args.v_scale != 1.0 else ""
    if multi_file:
        print(f"  python {os.path.basename(__file__)} {args.data_path} {algo_name} "
              f"--data_folder {args.data_folder} --phase fine --fine-trials <more_trials>{speed_flag}")
    else:
        print(f"  python {os.path.basename(__file__)} {args.data_path} {algo_name} "
              f"--phase fine --fine-trials <more_trials>{speed_flag}")


if __name__ == "__main__":
    main()
