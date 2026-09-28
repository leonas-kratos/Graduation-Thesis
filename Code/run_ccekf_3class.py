#!/usr/bin/env python3
"""
run_ccekf_3class.py
===================
Đánh giá CC-EKF khi BỎ Wall và Glass (chỉ giữ 3 nhãn: LOS, Board, Table):
  - Nhãn 0: LOS
  - Nhãn 1: Board
  - Nhãn 2: Table (từ nhãn 4 cũ)
Đánh giá độ chính xác phân loại và sai số bám quỹ đạo RMSE trên Square & Rectangle.
"""

from pathlib import Path
import re
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from scipy.optimize import least_squares

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

PHY_COLS = ["CIR_PWR", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE", "MAX_NOISE", "range"]
CIR_COLS = [f"CIR{i}" for i in range(50)]
FEATURE_COLS = CIR_COLS + PHY_COLS
N_CIR = len(CIR_COLS)
N_PHY = len(PHY_COLS)
N_IN = len(FEATURE_COLS)  # 57

from run_ccekf_evaluation import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_straight_training_data, build_loop_ground_truth,
    run_lse_tracking, run_ccekf_tracking
)

def compute_metrics(gt, est):
    err = np.linalg.norm(est - gt, axis=1)
    return float(np.mean(err)), float(np.sqrt(np.mean(err**2))), float(np.max(err)), float(np.percentile(err, 90))


def build_ccekf_cnn_3class():
    inp = tf.keras.Input(shape=(N_IN,), name="cir_phy_input")
    x = tf.keras.layers.Reshape((N_IN, 1))(inp)

    x = tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding="same", name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)

    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)

    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool3")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)

    x = tf.keras.layers.Dense(32, name="shared_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)
    x = tf.keras.layers.Dropout(0.2, name="drop")(x)
    shared_feat = tf.keras.layers.Dense(16, activation="relu", name="latent_feat")(x)

    out_bias = tf.keras.layers.Dense(1, activation="linear", name="bias_head")(shared_feat)
    out_los  = tf.keras.layers.Dense(3, activation="softmax", name="los_head")(shared_feat)

    model = tf.keras.Model(inputs=inp, outputs=[out_bias, out_los], name="CC_EKF_CNN_3Class")
    return model


def train_ccekf_model_3class(X_tr_reg, y_tr_reg, scaler):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_ccekf_cnn_3class()

    # Pha 1: Huấn luyện phân loại 3 nhãn (0=LOS, 1=Board, 2=Table)
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        data = np.load(split_path)
        X_raw = data["X_tr"]
        y_raw = data["y_tr"]

        # Lọc chỉ lấy các mẫu thuộc nhãn 0, 1, 4 và map lại: 0->0, 1->1, 4->2
        mask = np.isin(y_raw, [0, 1, 4])
        X_sub = X_raw[mask]
        y_sub = y_raw[mask]
        remap = {0: 0, 1: 1, 4: 2}
        y_sub_mapped = np.array([remap[val] for val in y_sub], dtype=np.int32)

        rng = np.random.default_rng(SEED)
        sub_indices = []
        for c in range(3):
            idx_c = np.where(y_sub_mapped == c)[0]
            sub_indices.append(rng.choice(idx_c, size=min(4000, len(idx_c)), replace=False))
        sub_idx = np.concatenate(sub_indices)
        rng.shuffle(sub_idx)

        X_cls_sub = scaler.transform(X_sub[sub_idx]).astype(np.float32)
        y_cls_sub = y_sub_mapped[sub_idx]

        model.compile(
            optimizer=tf.keras.optimizers.Adam(2e-3),
            loss={"bias_head": "huber", "los_head": "sparse_categorical_crossentropy"},
            loss_weights={"bias_head": 0.0, "los_head": 1.0}
        )
        dummy_bias = np.zeros(len(y_cls_sub), dtype=np.float32)
        print("  [*] Pha 1: Huấn luyện phân loại 3 nhãn (LOS, Board, Table)...")
        model.fit(X_cls_sub, {"bias_head": dummy_bias, "los_head": y_cls_sub},
                  epochs=20, batch_size=128, validation_split=0.15, verbose=0)

    # Pha 2: Tinh chỉnh liên hợp ước lượng Range Bias trên chuyển động
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"bias_head": "huber", "los_head": "sparse_categorical_crossentropy"},
        loss_weights={"bias_head": 1.0, "los_head": 0.0}
    )
    dummy_cls = np.zeros(len(y_tr_reg), dtype=np.int32)
    print("  [*] Pha 2: Tinh chỉnh liên hợp ước lượng Range Bias trên chuyển động...")
    model.fit(
        X_tr_reg, {"bias_head": y_tr_reg, "los_head": dummy_cls},
        epochs=100, batch_size=64, validation_split=0.2, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)]
    )
    return model


def main():
    print("=" * 80)
    print("  ĐÁNH GIÁ CC-EKF 3 NHÃN (LOS, BOARD, TABLE): CÓ CONSENSUS VS KHÔNG CONSENSUS")
    print("=" * 80)

    out_dir = Path("../result/Moving/CC_EKF_3Class")
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # Nạp dữ liệu chuyển động thẳng
    cycles_straight, anchor_keys = load_cycles_with_features(get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_raw, y_tr_raw = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        split_data = np.load(split_path)
        scaler.fit(split_data["X_tr"])
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
    else:
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    # Huấn luyện mô hình 3 lớp
    model_3cls = train_ccekf_model_3class(X_tr, y_tr_raw, scaler)

    # Đánh giá Tracking CC-EKF trên Square & Rectangle
    print("\n  [*] Đang chạy bám quỹ đạo CC-EKF (Có Consensus & Không Consensus)...")

    # Square
    cycles_sq, _ = load_cycles_with_features(get_path("Data/Moving/Square_315G2_2400x3618mm.csv"), anchors)
    gt_sq_all, loop_sq_idx = build_loop_ground_truth(cycles_sq, square_info)
    gt_sq = gt_sq_all[loop_sq_idx]
    init_pos_sq = run_lse_tracking(cycles_sq, anchor_keys, anchors)[0]

    # Square - Không consensus (chỉ dùng Range Bias + Odometry SF)
    pos_nocons_sq = run_ccekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq,
                                       model=model_3cls, scaler=scaler,
                                       use_sf=True, use_consensus=False, prioritize_los=False)[loop_sq_idx]
    mae_nocons_sq, rmse_nocons_sq, _, _ = compute_metrics(gt_sq, pos_nocons_sq)

    # Square - Có consensus (Đề xuất)
    pos_cons_sq = run_ccekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq,
                                     model=model_3cls, scaler=scaler,
                                     use_sf=True, use_consensus=True, prioritize_los=True)[loop_sq_idx]
    mae_cons_sq, rmse_cons_sq, _, _ = compute_metrics(gt_sq, pos_cons_sq)

    # Rectangle
    cycles_rect, _ = load_cycles_with_features(get_path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    gt_rect_all, loop_rect_idx = build_loop_ground_truth(cycles_rect, rect_info)
    gt_rect = gt_rect_all[loop_rect_idx]
    init_pos_rect = run_lse_tracking(cycles_rect, anchor_keys, anchors)[0]

    # Rect - Không consensus
    pos_nocons_rect = run_ccekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect,
                                         model=model_3cls, scaler=scaler,
                                         use_sf=True, use_consensus=False, prioritize_los=False)[loop_rect_idx]
    mae_nocons_rect, rmse_nocons_rect, _, _ = compute_metrics(gt_rect, pos_nocons_rect)

    # Rect - Có consensus (Đề xuất)
    pos_cons_rect = run_ccekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect,
                                       model=model_3cls, scaler=scaler,
                                       use_sf=True, use_consensus=True, prioritize_los=True)[loop_rect_idx]
    mae_cons_rect, rmse_cons_rect, _, _ = compute_metrics(gt_rect, pos_cons_rect)

    avg_rmse_nocons = (rmse_nocons_sq + rmse_nocons_rect) / 2.0
    avg_mae_nocons  = (mae_nocons_sq + mae_nocons_rect) / 2.0

    avg_rmse_cons = (rmse_cons_sq + rmse_cons_rect) / 2.0
    avg_mae_cons  = (mae_cons_sq + mae_cons_rect) / 2.0

    print("\n" + "=" * 80)
    print("  KẾT QUẢ SO SÁNH 3 NHÃN: KHÔNG CONSENSUS VS CÓ CONSENSUS")
    print("=" * 80)
    print(f"  [1] 3 Nhãn - Không Consensus: Square RMSE = {rmse_nocons_sq:.2f} mm | Rect RMSE = {rmse_nocons_rect:.2f} mm | Avg RMSE = {avg_rmse_nocons:.2f} mm (MAE = {avg_mae_nocons:.2f} mm)")
    print(f"  [2] 3 Nhãn - Có Consensus   : Square RMSE = {rmse_cons_sq:.2f} mm | Rect RMSE = {rmse_cons_rect:.2f} mm | Avg RMSE = {avg_rmse_cons:.2f} mm (MAE = {avg_mae_cons:.2f} mm)")
    print(f"  --> Cơ chế Consensus giúp giảm thêm: {avg_rmse_nocons - avg_rmse_cons:.2f} mm RMSE")
    print("=" * 80)

    res_df = pd.DataFrame([
        {
            "Cấu hình": "CNN-SF-EKF (3 nhãn, Không Consensus)",
            "Square RMSE (mm)": round(rmse_nocons_sq, 2),
            "Square MAE (mm)": round(mae_nocons_sq, 2),
            "Rect RMSE (mm)": round(rmse_nocons_rect, 2),
            "Rect MAE (mm)": round(mae_nocons_rect, 2),
            "Avg RMSE (mm)": round(avg_rmse_nocons, 2),
            "Avg MAE (mm)": round(avg_mae_nocons, 2)
        },
        {
            "Cấu hình": "CC-EKF (3 nhãn, Có Consensus Đề xuất)",
            "Square RMSE (mm)": round(rmse_cons_sq, 2),
            "Square MAE (mm)": round(mae_cons_sq, 2),
            "Rect RMSE (mm)": round(rmse_cons_rect, 2),
            "Rect MAE (mm)": round(mae_cons_rect, 2),
            "Avg RMSE (mm)": round(avg_rmse_cons, 2),
            "Avg MAE (mm)": round(avg_mae_cons, 2)
        }
    ])
    res_df.to_csv(out_dir / "ccekf_3class_consensus_ablation.csv", index=False)
    print(f"[+] Kết quả lưu tại: {out_dir / 'ccekf_3class_consensus_ablation.csv'}")


if __name__ == "__main__":
    main()
