#!/usr/bin/env python3
"""
compare_online_vs_offline_cnnekf.py
===================================
Chạy đối chuẩn trực tiếp giữa:
  1. Offline CNN-EKF (chuẩn Luận văn trong Code/eval_pipeline.py)
  2. Realtime CNN-EKF (bản Online chuẩn trong forPi/realtime_cnnekf.py)
  3. Realtime CNN-EKF (Tắt gamma_los classification scaling)
  4. Baseline EKF (Thô, không AI)
  5. Baseline LSE (Thuần UWB 4-Anchor)
trên 3 tập dữ liệu quỹ đạo thực nghiệm:
  - Square 2400x3618 mm
  - Rectangle 8294x3609 mm (Table obstacle)
  - Board Rectangle (Board 3&4 obstacle)
"""

import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "Code"))
sys.path.insert(0, str(ROOT_DIR / "forPi"))

from eval_pipeline import (
    parse_setup_file, load_cycles_with_features, build_loop_ground_truth,
    run_lse_tracking, run_cnn_ekf_tracking, FEATURE_COLS
)
from uwb_common import TinyCNNNumpyEngine, solve_lse_full
from realtime_cnnekf import RealtimeCNNEKFTracker


def dist_point_to_segment(p, a, b):
    ab = b - a
    ab_sq = np.dot(ab, ab)
    if ab_sq < 1e-9:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / ab_sq, 0.0, 1.0)
    proj = a + t * ab
    return np.linalg.norm(p - proj)


def calc_contour_errors(pos_traj, vertices):
    errs = []
    n_v = len(vertices)
    for p in pos_traj:
        min_d = min(
            dist_point_to_segment(p, vertices[i], vertices[(i + 1) % n_v])
            for i in range(n_v)
        )
        errs.append(min_d)
    return np.array(errs)


def run_exact_online_tracker(cycles, anchors, ai_engine, use_classification=True):
    """
    Chạy bộ lọc RealtimeCNNEKFTracker (100% logic online của forPi/realtime_cnnekf.py)
    trên chuỗi chu kỳ đo của dataset offline.
    """
    anchor_keys = sorted(list(anchors.keys()))
    tracker = RealtimeCNNEKFTracker(anchors, anchor_height=1200.0, use_classification=use_classification)
    
    # Khởi tạo ban đầu
    first_cycle = cycles[0]
    first_r2d = {aid: first_cycle["ranges_2d"][aid] for aid in anchor_keys}
    init_lse = solve_lse_full(anchor_keys, anchors, first_r2d)
    if init_lse is None:
        init_lse = np.array([first_cycle["ranges_2d"][anchor_keys[0]], 0.0])
    tracker.initialize(init_lse, timestamp=first_cycle["dt"].timestamp())

    positions = []
    for k, c in enumerate(cycles):
        t_sec = c["dt"].timestamp()
        v = float(c["robot_V"]) if pd.notnull(c["robot_V"]) else 0.0
        deg = float(c["robot_deg"]) if pd.notnull(c["robot_deg"]) else 0.0

        # Dự đoán Odometry Realtime
        tracker.predict(v, deg, now=t_sec)

        # AI Inference: Dự đoán Bias & p_los
        corr_ranges = {}
        plos_dict = {}
        for aid in anchor_keys:
            raw_r2d = c["ranges_2d"][aid]
            raw_r3d = c["ranges_3d"][aid]
            feat_57d = c["features"][aid]
            
            b_hat, probs = ai_engine.predict(feat_57d)
            p_los = float(probs[0]) if probs is not None else 0.5
            
            corr_ranges[aid] = max(10.0, raw_r2d - b_hat)
            plos_dict[aid] = p_los

        # Cập nhật đo đạc tuần tự với Adaptive Covariance Realtime
        gdop = 1.0  # GDOP mặc định
        pos = tracker.update_sequential(corr_ranges, plos_dict, gdop)
        positions.append(pos.copy())

    return np.array(positions)


def evaluate_dataset(name, csv_path, track_info, anchors, ai_engine, model, scaler):
    print(f"\n{'='*80}\n  ĐANG ĐÁNH GIÁ: {name}\n{'='*80}")
    cycles, _ = load_cycles_with_features(csv_path, anchors)
    gt_all, loop_idx = build_loop_ground_truth(cycles, track_info)
    gt = gt_all[loop_idx]
    
    P1, P2, P3, P4 = track_info["p1"], track_info["p2"], track_info["p3"], track_info["p4"]
    vertices = [P1, P2, P3, P4]
    if "p5" in track_info and track_info["p5"] is not None:
        vertices.append(track_info["p5"])
        
    anchor_keys = sorted(list(anchors.keys()))
    lse_all = run_lse_tracking(cycles, anchor_keys, anchors)
    init_pos = lse_all[0]

    # 1. Baseline LSE
    pos_lse = lse_all[loop_idx]

    # 2. Baseline EKF (UWB Thô + SF)
    pos_sf_ekf = run_cnn_ekf_tracking(
        cycles, anchor_keys, anchors, init_pos,
        model=None, scaler=None, use_sf=True, use_consensus=False
    )[loop_idx]

    # 3. Offline CNN-EKF (Chuẩn Luận văn, có NIS consensus)
    pos_offline_cnn = run_cnn_ekf_tracking(
        cycles, anchor_keys, anchors, init_pos,
        model=model, scaler=scaler, use_sf=True, use_consensus=True, prioritize_los=True
    )[loop_idx]

    # 4. Exact Realtime CNN-EKF (Bản Online chuẩn có gamma_los)
    pos_online_full = run_exact_online_tracker(
        cycles, anchors, ai_engine, use_classification=True
    )[loop_idx]

    # 5. Exact Realtime CNN-EKF (Tắt gamma_los classification scaling)
    pos_online_nocls = run_exact_online_tracker(
        cycles, anchors, ai_engine, use_classification=False
    )[loop_idx]

    methods = {
        "1. LSE Thô (Thuần UWB 4-Anchor)": pos_lse,
        "2. Baseline EKF (UWB Thô + Odom SF)": pos_sf_ekf,
        "3. Offline CNN-EKF (Chuẩn Luận Văn)": pos_offline_cnn,
        "4. Realtime CNN-EKF (Exact Online có gamma_los)": pos_online_full,
        "5. Realtime CNN-EKF (Exact Online tắt gamma_los)": pos_online_nocls,
    }

    records = []
    for m_name, pos in methods.items():
        # P2P errors
        p2p_err = np.linalg.norm(pos - gt, axis=1)
        p2p_rmse = np.sqrt(np.mean(p2p_err**2))
        p2p_mae = np.mean(p2p_err)
        p2p_median = np.median(p2p_err)
        p2p_p90 = np.percentile(p2p_err, 90)

        # Contour errors
        c_err = calc_contour_errors(pos, vertices)
        c_rmse = np.sqrt(np.mean(c_err**2))
        c_mae = np.mean(c_err)
        c_median = np.median(c_err)
        c_p90 = np.percentile(c_err, 90)

        records.append({
            "Quỹ đạo": name,
            "Thuật toán": m_name,
            "P2P_RMSE_mm": round(p2p_rmse, 2),
            "P2P_MAE_mm": round(p2p_mae, 2),
            "P2P_Median_mm": round(p2p_median, 2),
            "P2P_P90_mm": round(p2p_p90, 2),
            "Contour_RMSE_mm": round(c_rmse, 2),
            "Contour_MAE_mm": round(c_mae, 2),
            "Contour_Median_mm": round(c_median, 2),
            "Contour_P90_mm": round(c_p90, 2),
        })

    df = pd.DataFrame(records)
    print(df[["Thuật toán", "P2P_RMSE_mm", "P2P_MAE_mm", "Contour_RMSE_mm", "Contour_MAE_mm"]].to_string(index=False))
    return df


def main():
    import tensorflow as tf
    import joblib

    setup_file = ROOT_DIR / "Data/Moving/setup.txt"
    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(setup_file, return_board=True)

    weights_npz = ROOT_DIR / "models/fgo_ekf_weights_numpy.npz"
    ai_engine = TinyCNNNumpyEngine(weights_npz)

    keras_model_file = ROOT_DIR / "models/fgo_ekf_tiny_cnn.keras"
    model = tf.keras.models.load_model(keras_model_file)
    scaler = joblib.load(ROOT_DIR / "models/scaler_57d.pkl")

    tasks = [
        ("Square 2400x3618 mm", ROOT_DIR / "Data/Moving/Square_315G2_2400x3618mm.csv", square_info),
        ("Rectangle 8294x3609 mm (Table)", ROOT_DIR / "Data/Moving/Rectangle_315G2_8294x3609.csv", rect_info),
        ("Board Rectangle (Board 3&4)", ROOT_DIR / "Data/Moving/Moving_Rectangle_Board_3and4.csv", board_info),
    ]

    all_dfs = []
    for name, path, info in tasks:
        df_res = evaluate_dataset(name, path, info, anchors, ai_engine, model, scaler)
        all_dfs.append(df_res)

    summary_df = pd.concat(all_dfs, ignore_index=True)
    out_csv = ROOT_DIR / "result/Moving/online_vs_offline_cnnekf_comparison.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\n[+] Đã lưu bảng tổng hợp đối chuẩn ra: {out_csv}")


if __name__ == "__main__":
    main()
