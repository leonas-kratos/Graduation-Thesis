#!/usr/bin/env python3
"""
Test CC-EKF trained with static error of 3 classes (LOS, Board, Table).
Evaluates on Straight, Square, and Rectangle.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

sys.path.append("Code")
from exp_kalmannet import GRUKalmanNet, train_kalmannet, run_kalmannet_trajectory
from run_ccekf_evaluation import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_straight_training_data, build_loop_ground_truth,
    build_ccekf_multitask_model, run_ccekf_tracking, run_lse_tracking,
    compute_los_prioritized_consensus
)

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

def compute_p2p_metrics(gt, est):
    err = np.linalg.norm(est - gt, axis=1)
    return {
        "MAE": float(np.mean(err)),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "Max": float(np.max(err)),
        "P90": float(np.percentile(err, 90)),
        "Median": float(np.median(err))
    }

def main():
    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # 1. Load static errors
    df_los = pd.read_csv("Data/Static_With_GT/LOS_3300.csv")
    df_board = pd.read_csv("Data/Static_With_GT/BOARD_3300.csv")
    df_table = pd.read_csv("Data/Static_With_GT/TABLE_3300.csv")

    bias_los_mean = float(df_los["error_mm"].mean())
    bias_board_mean = float(df_board["error_mm"].mean())
    bias_table_mean = float(df_table["error_mm"].mean())

    print(f"Static errors: LOS={bias_los_mean:.2f}mm, Board={bias_board_mean:.2f}mm, Table={bias_table_mean:.2f}mm")

    # 2. Prepare 3-class dataset with static bias labels
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    split_data = np.load(split_path)
    X_raw = split_data["X_tr"]
    y_raw = split_data["y_tr"]

    mask = np.isin(y_raw, [0, 1, 4])
    X_sub = X_raw[mask]
    y_sub = y_raw[mask]

    remap = {0: 0, 1: 1, 4: 2}
    y_cls = np.array([remap[val] for val in y_sub], dtype=np.int32)
    y_cls_cat = tf.keras.utils.to_categorical(y_cls, num_classes=3)

    # Bias targets
    bias_targets = np.zeros((len(y_cls), 1), dtype=np.float32)
    bias_targets[y_cls == 0] = bias_los_mean
    bias_targets[y_cls == 1] = bias_board_mean
    bias_targets[y_cls == 2] = bias_table_mean

    scaler = StandardScaler()
    scaler.fit(split_data["X_tr"])
    X_cls_scaled = scaler.transform(X_sub).astype(np.float32)

    # Build and train CC-EKF model on static error
    print("[*] Training CC-EKF Tiny CNN on static dataset with static bias & 3 classes...")
    model = build_ccekf_multitask_model(num_classes=3)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={"bias_regression": tf.keras.losses.Huber(delta=100.0), "class_prediction": "categorical_crossentropy"},
        loss_weights={"bias_regression": 1.0, "class_prediction": 1.0},
        metrics={"class_prediction": "accuracy"}
    )

    model.fit(
        X_cls_scaled,
        {"bias_regression": bias_targets, "class_prediction": y_cls_cat},
        epochs=15,
        batch_size=256,
        validation_split=0.15,
        verbose=1
    )

    # Evaluate on Straight
    cycles_straight, anchor_keys = load_cycles_with_features(get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles_straight])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles_straight])
    straight_mask = (v_arr > 5.0) & (np.abs(deg_arr) < 10.0)
    straight_idx = np.where(straight_mask)[0]
    dt_arr = np.full(len(cycles_straight), 0.05)
    for k in range(1, len(cycles_straight)):
        d = (cycles_straight[k]["dt"] - cycles_straight[k - 1]["dt"]).total_seconds()
        if 0.01 < d < 0.2: dt_arr[k] = d
    s_encoder = np.cumsum(v_arr * dt_arr)
    s_straight = s_encoder[straight_idx]
    s_norm = (s_straight - s_straight[0]) / (s_straight[-1] - s_straight[0] + 1e-9)
    p_start = straight_info["start"]
    p_end = straight_info["end"]
    gt_straight = np.column_stack([p_start[0] + s_norm * (p_end[0] - p_start[0]), np.full_like(s_norm, straight_info["y_const"])])

    init_pos_straight = run_lse_tracking(cycles_straight, anchor_keys, anchors)[0]

    # Evaluate on Square
    cycles_sq, _ = load_cycles_with_features(get_path("Data/Moving/Square_315G2_2400x3618mm.csv"), anchors)
    gt_sq_all, loop_sq_idx = build_loop_ground_truth(cycles_sq, square_info)
    gt_sq = gt_sq_all[loop_sq_idx]
    init_pos_sq = run_lse_tracking(cycles_sq, anchor_keys, anchors)[0]

    # Evaluate on Rectangle
    cycles_rect, _ = load_cycles_with_features(get_path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    gt_rect_all, loop_rect_idx = build_loop_ground_truth(cycles_rect, rect_info)
    gt_rect = gt_rect_all[loop_rect_idx]
    init_pos_rect = run_lse_tracking(cycles_rect, anchor_keys, anchors)[0]

    # Train KalmanNet on Straight
    print("[*] Training KalmanNet...")
    knet_model = GRUKalmanNet(n_anchors=len(anchor_keys), state_dim=2, hidden_dim=64)
    train_kalmannet(knet_model, cycles_straight, anchor_keys, anchors, straight_info, epochs=80, lr=1e-3)

    trajs = [
        ("Straight", cycles_straight, straight_idx, gt_straight, init_pos_straight),
        ("Square", cycles_sq, loop_sq_idx, gt_sq, init_pos_sq),
        ("Rectangle", cycles_rect, loop_rect_idx, gt_rect, init_pos_rect)
    ]

    all_results = []
    for traj_name, cycles, valid_idx, gt, init_p in trajs:
        print(f"\n--- Evaluating on {traj_name} ---")
        p_base = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=None, scaler=None, use_sf=False, use_consensus=False)[valid_idx]
        p_sf   = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=None, scaler=None, use_sf=True, use_consensus=False)[valid_idx]
        p_knet = run_kalmannet_trajectory(knet_model, cycles, anchor_keys, anchors, init_p)[valid_idx]
        p_ccekf = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=model, scaler=scaler, use_sf=True, use_consensus=True, prioritize_los=True)[valid_idx]

        for m_name, pos in [("Baseline EKF", p_base), ("EKF + SF", p_sf), ("KalmanNet", p_knet), ("CC-EKF (Static Learned)", p_ccekf)]:
            m = compute_p2p_metrics(gt, pos)
            m["Trajectory"] = traj_name
            m["Method"] = m_name
            all_results.append(m)
            print(f"  {m_name:25s} | MAE: {m['MAE']:6.2f} mm | RMSE: {m['RMSE']:6.2f} mm | P90: {m['P90']:6.2f} mm")

    df_res = pd.DataFrame(all_results)[["Trajectory", "Method", "MAE", "RMSE", "P90", "Max", "Median"]]
    print("\n" + "="*80)
    print("FINAL SUMMARY TABLE:")
    print(df_res.to_string(index=False))
    print("="*80)

if __name__ == "__main__":
    main()
