#!/usr/bin/env python3
"""
compare_realtime_offline.py
===========================
Chạy phiên bản Realtime Replay trên toàn bộ 3 quỹ đạo kiểm thử:
  - Board_Rectangle (Moving_Rectangle_Board_3and4.csv)
  - Rectangle (Rectangle_315G2_8294x3609.csv)
  - Square (Square_315G2_2400x3618mm.csv)

Quy trình:
  1. Chạy Online Streaming Tracker (FGO-EKF) từng chu kỳ theo đúng luồng realtime.
  2. Xuất kết quả chi tiết từng chu kỳ ra các file CSV trong realtime_replay/results/.
  3. Tính toán các chỉ số lỗi P2P (MAE, RMSE, CEP50, CEP95) và Contour (MAE, RMSE).
  4. Đối chiếu trực tiếp với kết quả Offline ban đầu (Our FGO-EKF) để đánh giá độ sai lệch.
"""

import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Code"))
sys.path.insert(0, str(ROOT / "realtime_replay"))

from eval_pipeline import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_loop_ground_truth
)
from plot_paper_style_metrics import contour_frame, gt_polyline
from engine import TinyCNNNumpyEngine, RealtimeFGOEKFTracker
from fgo_ekf import run_fgoekf_tracking

OUT_DIR = ROOT / "realtime_replay/results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SETUP_PATH = ROOT / "Data/Moving/setup.txt"
MODEL_NPZ = ROOT / "realtime_replay/models/fgo_ekf_weights_numpy.npz"

TRAJ_CONFIGS = [
    {
        "name": "Board_Rectangle",
        "csv": "Data/Moving/Moving_Rectangle_Board_3and4.csv",
        "offline_csv": "result/Moving/Point_to_Point/Board_Rectangle/trajectory_estimates.csv",
        "info_key": "board"
    },
    {
        "name": "Rectangle",
        "csv": "Data/Moving/Rectangle_315G2_8294x3609.csv",
        "offline_csv": "result/Moving/Point_to_Point/Rectangle/trajectory_estimates.csv",
        "info_key": "rect"
    },
    {
        "name": "Square",
        "csv": "Data/Moving/Square_315G2_2400x3618mm.csv",
        "offline_csv": "result/Moving/Point_to_Point/Square/trajectory_estimates.csv",
        "info_key": "square"
    }
]


def run_all_evaluations():
    print("=" * 80)
    print("   ĐÁNH GIÁ VÀ ĐỐI CHIẾU RMSE: REAL-TIME REPLAY VS. OFFLINE BENCHMARK")
    print("=" * 80)

    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(SETUP_PATH, return_board=True)
    infos = {"board": board_info, "rect": rect_info, "square": square_info}
    anchor_keys = sorted(list(anchors.keys()))

    ai_engine = TinyCNNNumpyEngine(str(MODEL_NPZ))

    summary_rows = []

    for cfg in TRAJ_CONFIGS:
        tname = cfg["name"]
        print(f"\n[*] Đang xử lý quỹ đạo: {tname} ...")
        loop_info = infos[cfg["info_key"]]

        # 1. Tải cycles và Ground Truth
        cycles, _ = load_cycles_with_features(get_path(cfg["csv"]), anchors)
        gt_all, loop_idx = build_loop_ground_truth(cycles, loop_info)
        gt = gt_all[loop_idx]  # Ground truth [mm]
        poly = gt_polyline(gt)

        # 2. Đọc file kết quả Offline ban đầu
        df_offline = pd.read_csv(ROOT / cfg["offline_csv"])
        offline_pos = df_offline[["FGO-EKF_Đề_xuất_X", "FGO-EKF_Đề_xuất_Y"]].values  # [mm]

        # 3. Chạy Realtime Replay Tracker (Streaming cycle-by-cycle)
        tracker = RealtimeFGOEKFTracker(anchors, init_pos=offline_pos[0], window_size=10)
        realtime_positions = []
        latencies = []

        for k in loop_idx:
            c = cycles[k]
            v = float(c["robot_V"]) if pd.notnull(c.get("robot_V")) else 0.0
            deg = float(c["robot_deg"]) if pd.notnull(c.get("robot_deg")) else 0.0
            ranges = c["ranges_2d"]
            features = c["features"]

            # AI inference online
            cnn_biases = {aid: ai_engine.predict_bias(features[aid]) for aid in anchor_keys if aid in features}

            # Tracker step
            ts = c["dt"].timestamp() if "dt" in c and hasattr(c["dt"], "timestamp") else None
            pos_est, lat, _ = tracker.step(ranges, v, deg, cnn_biases, timestamp=ts)
            realtime_positions.append(pos_est)
            latencies.append(lat)

        realtime_pos = np.array(realtime_positions)  # [mm]

        # 4. Xuất file CSV chi tiết quỹ đạo realtime
        df_res = pd.DataFrame({
            "cycle": loop_idx,
            "time_sec": df_offline["time_sec"].values[:len(loop_idx)],
            "GT_X": gt[:, 0],
            "GT_Y": gt[:, 1],
            "Realtime_X": realtime_pos[:, 0],
            "Realtime_Y": realtime_pos[:, 1],
            "Offline_X": offline_pos[:, 0],
            "Offline_Y": offline_pos[:, 1],
            "Diff_XY_mm": np.linalg.norm(realtime_pos - offline_pos, axis=1),
            "Latency_ms": latencies
        })
        out_csv = OUT_DIR / f"realtime_trajectory_{tname}.csv"
        df_res.to_csv(out_csv, index=False)
        print(f"    -> Đã xuất file CSV: {out_csv.name} ({len(df_res):,} chu kỳ)")

        # 5. Tính toán các Metric (Đơn vị: cm)
        MM2CM = 0.1
        # P2P Error
        p2p_realtime_cm = np.linalg.norm(realtime_pos - gt, axis=1) * MM2CM
        p2p_offline_cm = np.linalg.norm(offline_pos - gt, axis=1) * MM2CM

        # Contour Error (cross-track)
        _, d_realtime = contour_frame(poly, realtime_pos)
        _, d_offline = contour_frame(poly, offline_pos)
        ct_realtime_cm = np.abs(d_realtime) * MM2CM
        ct_offline_cm = np.abs(d_offline) * MM2CM

        # Chênh lệch giữa Realtime và Offline
        diff_cm = np.linalg.norm(realtime_pos - offline_pos, axis=1) * MM2CM

        summary_rows.append({
            "Trajectory": tname,
            "Cycles": len(loop_idx),
            "Mean_Latency_ms": np.mean(latencies),
            "P2P_RMSE_Offline": np.sqrt(np.mean(p2p_offline_cm**2)),
            "P2P_RMSE_Realtime": np.sqrt(np.mean(p2p_realtime_cm**2)),
            "P2P_MAE_Offline": np.mean(p2p_offline_cm),
            "P2P_MAE_Realtime": np.mean(p2p_realtime_cm),
            "Contour_RMSE_Offline": np.sqrt(np.mean(ct_offline_cm**2)),
            "Contour_RMSE_Realtime": np.sqrt(np.mean(ct_realtime_cm**2)),
            "Contour_MAE_Offline": np.mean(ct_offline_cm),
            "Contour_MAE_Realtime": np.mean(ct_realtime_cm),
            "Max_Diff_Realtime_vs_Offline_cm": np.max(diff_cm),
            "Mean_Diff_Realtime_vs_Offline_cm": np.mean(diff_cm),
        })

    df_summary = pd.DataFrame(summary_rows).round(2)
    summary_csv = OUT_DIR / "rmse_comparison_realtime_vs_offline.csv"
    df_summary.to_csv(summary_csv, index=False)

    print("\n" + "=" * 80)
    print("      BẢNG ĐỐI CHIẾU RMSE: PHIÊN BẢN REALTIME REPLAY VS. OFFLINE BAN ĐẦU")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print("-" * 80)
    print(f"[+] Bảng tổng kết đã được lưu vào: {summary_csv}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_evaluations()
