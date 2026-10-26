#!/usr/bin/env python3
"""
verify_online_vs_offline.py
===========================
Kiểm chứng: phát lại CSV Moving TỪNG DÒNG (như cổng Serial) qua
CycleAssembler + OnlineFGOEKF (luồng realtime) và so với run_fgoekf_tracking
offline. Kỳ vọng sai lệch ~0 mm.
"""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
sys.path.insert(0, str(ROOT / "Code/CAR"))

from eval_pipeline import parse_setup_file, load_cycles_with_features, FEATURE_COLS
from fgo_ekf import run_fgoekf_tracking, CycleAssembler, OnlineFGOEKF, solve_lse_full
import types
for _m in ("serial", "serial.tools", "serial.tools.list_ports"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
from realtime_positioning import TinyCNNNumpyEngine

anchors = parse_setup_file(ROOT / "Data/Moving/setup.txt", return_board=True)[0]
anchor_keys = sorted(anchors)
engine = TinyCNNNumpyEngine(str(ROOT / "models/fgo_ekf_weights_numpy.npz"))


class NumpyModel:
    """Bọc NumPy engine để offline dùng cùng 1 mô hình với realtime."""
    def predict(self, X, batch_size=None, verbose=0):
        return np.array([[engine.predict(x)[0]] for x in X], dtype=np.float32)


class IdScaler:
    def transform(self, X):
        return np.asarray(X, dtype=np.float32)


for csv in ["Moving_Rectangle_Board_3and4.csv", "Square_315G2_2400x3618mm.csv",
            "Rectangle_315G2_8294x3609.csv"]:
    path = ROOT / "Data/Moving" / csv
    cycles, _ = load_cycles_with_features(path, anchors)
    init_pos = solve_lse_full(anchor_keys, anchors, cycles[0]["ranges_2d"])
    off = run_fgoekf_tracking(cycles, anchor_keys, anchors, init_pos,
                              model=NumpyModel(), scaler=IdScaler(),
                              window_size=4, n_gn_iter=4, use_gdop=True)

    # ── Realtime: từng dòng một ──
    df = pd.read_csv(path)
    asm = CycleAssembler(anchor_keys, anchor_height=1200.0)
    trk = OnlineFGOEKF(anchor_keys, anchors, window_size=4, n_gn_iter=4)
    on = []
    for _, row in df.iterrows():
        aid = str(row["anchor_id"]).lower()
        feat = row[FEATURE_COLS].to_numpy(dtype=np.float32)
        b, probs = engine.predict(feat)
        cyc = asm.add(aid, row["range"], pd.to_datetime(row["timestamp"]),
                      row.get("robot_V"), row.get("robot_deg"),
                      bias_hat=b, p_los=float(probs[0]) if probs is not None else 0.5)
        if cyc is not None:
            on.append(trk.step(cyc))
    on = np.array(on)
    n = min(len(on), len(off))
    err = np.linalg.norm(on[:n] - off[:n], axis=1)
    print(f"{csv:<40} cycles off={len(off)} on={len(on)} | max diff = {err.max():.6f} mm, mean = {err.mean():.6f} mm")
