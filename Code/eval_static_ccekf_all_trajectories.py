#!/usr/bin/env python3
"""
eval_static_ccekf_all_trajectories.py
======================================
Đánh giá CC-EKF khi huấn luyện trực tiếp từ sai số tĩnh thực nghiệm của 3 nhãn:
  - Nhãn 0: LOS   (Data/Static_With_GT/LOS_3300.csv   -> Bias ~ -7.83 mm)
  - Nhãn 1: BOARD (Data/Static_With_GT/BOARD_3300.csv -> Bias ~ +561.72 mm)
  - Nhãn 2: TABLE (Data/Static_With_GT/TABLE_3300.csv -> Bias ~ +186.80 mm)

Đánh giá và so sánh trên CẢ 3 ĐOẠN ĐƯỜNG:
  1. Straight  (Data/Moving/315G2_forward_6163mm.csv)
  2. Square    (Data/Moving/Square_315G2_2400x3618mm.csv)
  3. Rectangle (Data/Moving/Rectangle_315G2_8294x3609.csv)

So sánh giữa các phương pháp:
  - Baseline EKF
  - EKF + SF
  - KalmanNet (IEEE TSP 2022)
  - CNN-SF-EKF (Không Consensus)
  - CC-EKF (Đề xuất: Có Consensus)
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

sys.path.append("Code")
from exp_kalmannet import GRUKalmanNet, train_kalmannet, run_kalmannet_trajectory
from run_ccekf_evaluation import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_loop_ground_truth, build_ccekf_multitask_model,
    run_ccekf_tracking, run_lse_tracking
)

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)


def compute_metrics(gt: np.ndarray, est: np.ndarray) -> dict:
    err = np.linalg.norm(est - gt, axis=1)
    return {
        "MAE_mm": float(np.mean(err)),
        "RMSE_mm": float(np.sqrt(np.mean(err**2))),
        "P90_mm": float(np.percentile(err, 90)),
        "Max_mm": float(np.max(err)),
        "Median_mm": float(np.median(err))
    }


def main():
    print("=" * 86)
    print("   ĐÁNH GIÁ CC-EKF VỚI SAI SỐ TĨNH 3 NHÃN (LOS, BOARD, TABLE)")
    print("   SO SÁNH TRÊN 3 QUỸ ĐẠO: STRAIGHT, SQUARE VÀ RECTANGLE")
    print("=" * 86)

    # 1. Đọc và phân tích sai số tĩnh
    print("\n[1/5] Nạp sai số tĩnh thực nghiệm từ Data/Static_With_GT/...")
    df_los = pd.read_csv("Data/Static_With_GT/LOS_3300.csv")
    df_board = pd.read_csv("Data/Static_With_GT/BOARD_3300.csv")
    df_table = pd.read_csv("Data/Static_With_GT/TABLE_3300.csv")

    b_los = float(df_los["error_mm"].mean())
    b_board = float(df_board["error_mm"].mean())
    b_table = float(df_table["error_mm"].mean())

    std_los = float(df_los["error_mm"].std())
    std_board = float(df_board["error_mm"].std())
    std_table = float(df_table["error_mm"].std())

    print(f"  + LOS   (N={len(df_los)}): Mean Bias = {b_los:+7.2f} mm | Std = {std_los:6.2f} mm | RMSE = {np.sqrt(np.mean(df_los['error_mm']**2)):6.2f} mm")
    print(f"  + BOARD (N={len(df_board)}): Mean Bias = {b_board:+7.2f} mm | Std = {std_board:6.2f} mm | RMSE = {np.sqrt(np.mean(df_board['error_mm']**2)):6.2f} mm")
    print(f"  + TABLE (N={len(df_table)}): Mean Bias = {b_table:+7.2f} mm | Std = {std_table:6.2f} mm | RMSE = {np.sqrt(np.mean(df_table['error_mm']**2)):6.2f} mm")

    # 2. Chuẩn bị tập dữ liệu tĩnh 3 lớp có ground truth sai số
    print("\n[2/5] Chuẩn bị dữ liệu đặc trưng CIR + PHY và gán nhãn sai số tĩnh...")
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    split_data = np.load(split_path)
    
    mask_tr = np.isin(split_data["y_tr"], [0, 1, 4])
    X_raw_tr = split_data["X_tr"][mask_tr]
    y_raw_tr = split_data["y_tr"][mask_tr]

    remap = {0: 0, 1: 1, 4: 2}  # 0: LOS, 1: Board, 4: Table -> 2
    y_cls_tr = np.array([remap[v] for v in y_raw_tr], dtype=np.int32)
    y_cls_cat_tr = tf.keras.utils.to_categorical(y_cls_tr, num_classes=3)

    # Gán nhãn Range Bias từ sai số tĩnh thực nghiệm
    bias_targets_tr = np.zeros((len(y_cls_tr), 1), dtype=np.float32)
    bias_targets_tr[y_cls_tr == 0] = b_los
    bias_targets_tr[y_cls_tr == 1] = b_board
    bias_targets_tr[y_cls_tr == 2] = b_table

    scaler = StandardScaler()
    scaler.fit(split_data["X_tr"])
    X_scaled_tr = scaler.transform(X_raw_tr).astype(np.float32)

    # 3. Huấn luyện mô hình Tiny 1D-CNN học liên hợp cả 2 tác vụ
    print(f"\n[3/5] Huấn luyện Multi-Task Tiny 1D-CNN trên {len(X_scaled_tr):,} mẫu tĩnh...")
    model = build_ccekf_multitask_model(num_classes=3)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "bias_regression": tf.keras.losses.Huber(delta=100.0),
            "class_prediction": "categorical_crossentropy"
        },
        loss_weights={
            "bias_regression": 0.05,
            "class_prediction": 1.0
        },
        metrics={"class_prediction": "accuracy"}
    )

    model.fit(
        X_scaled_tr,
        {"bias_regression": bias_targets_tr, "class_prediction": y_cls_cat_tr},
        epochs=12,
        batch_size=256,
        validation_split=0.15,
        verbose=0
    )

    # Đánh giá khả năng dự đoán trên Test Set tĩnh
    mask_te = np.isin(split_data["y_te"], [0, 1, 4])
    y_cls_te = np.array([remap[v] for v in split_data["y_te"][mask_te]], dtype=np.int32)
    X_scaled_te = scaler.transform(split_data["X_te"][mask_te]).astype(np.float32)
    preds_b_te, preds_c_te = model.predict(X_scaled_te, batch_size=512, verbose=0)
    test_acc = np.mean(np.argmax(preds_c_te, axis=1) == y_cls_te)
    print(f"  -> Độ chính xác phân loại trên Test Set ({len(y_cls_te):,} mẫu): {test_acc * 100:.2f}%")
    for c_idx, c_name in [(0, "LOS"), (1, "BOARD"), (2, "TABLE")]:
        b_pred_mean = np.mean(preds_b_te[y_cls_te == c_idx])
        print(f"     * Bias dự đoán {c_name:5s}: {b_pred_mean:+7.2f} mm (Thực nghiệm: {[b_los, b_board, b_table][c_idx]:+7.2f} mm)")

    # 4. Tải các kịch bản chuyển động
    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # (a) Straight
    cycles_str, anchor_keys = load_cycles_with_features(get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles_str])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles_str])
    straight_mask = (v_arr > 5.0) & (np.abs(deg_arr) < 10.0)
    straight_idx = np.where(straight_mask)[0]
    dt_arr = np.full(len(cycles_str), 0.05)
    for k in range(1, len(cycles_str)):
        d = (cycles_str[k]["dt"] - cycles_str[k - 1]["dt"]).total_seconds()
        if 0.01 < d < 0.2: dt_arr[k] = d
    s_encoder = np.cumsum(v_arr * dt_arr)
    s_straight = s_encoder[straight_idx]
    s_norm = (s_straight - s_straight[0]) / (s_straight[-1] - s_straight[0] + 1e-9)
    p_start = straight_info["start"]
    p_end = straight_info["end"]
    gt_straight = np.column_stack([p_start[0] + s_norm * (p_end[0] - p_start[0]), np.full_like(s_norm, straight_info["y_const"])])
    init_p_str = run_lse_tracking(cycles_str, anchor_keys, anchors)[0]

    # (b) Square
    cycles_sq, _ = load_cycles_with_features(get_path("Data/Moving/Square_315G2_2400x3618mm.csv"), anchors)
    gt_sq_all, loop_sq_idx = build_loop_ground_truth(cycles_sq, square_info)
    gt_sq = gt_sq_all[loop_sq_idx]
    init_p_sq = run_lse_tracking(cycles_sq, anchor_keys, anchors)[0]

    # (c) Rectangle
    cycles_rect, _ = load_cycles_with_features(get_path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    gt_rect_all, loop_rect_idx = build_loop_ground_truth(cycles_rect, rect_info)
    gt_rect = gt_rect_all[loop_rect_idx]
    init_p_rect = run_lse_tracking(cycles_rect, anchor_keys, anchors)[0]

    # Huấn luyện KalmanNet baseline trên đoạn thẳng (chuẩn paper)
    print("\n[4/5] Huấn luyện GRU-KalmanNet (IEEE TSP 2022) trên đoạn thẳng...")
    knet_model = GRUKalmanNet(n_anchors=len(anchor_keys), state_dim=2, hidden_dim=64)
    train_kalmannet(knet_model, cycles_str, anchor_keys, anchors, straight_info, epochs=80, lr=1e-3)

    # 5. Thực thi đánh giá trên cả 3 quỹ đạo
    print("\n[5/5] Đang thực thi bám quỹ đạo và tính toán sai số...")
    trajectories = [
        ("Straight (6163 mm)", cycles_str, straight_idx, gt_straight, init_p_str),
        ("Square (2400x3618 mm)", cycles_sq, loop_sq_idx, gt_sq, init_p_sq),
        ("Rectangle (8294x3609 mm)", cycles_rect, loop_rect_idx, gt_rect, init_p_rect)
    ]

    all_records = []
    for traj_name, cycles, valid_idx, gt, init_p in trajectories:
        print(f"\n  [*] Đang xử lý: {traj_name} ({len(valid_idx)} chu kỳ)...")
        pos_base = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=None, scaler=None, use_sf=False, use_consensus=False)[valid_idx]
        pos_sf   = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=None, scaler=None, use_sf=True, use_consensus=False)[valid_idx]
        pos_knet = run_kalmannet_trajectory(knet_model, cycles, anchor_keys, anchors, init_p)[valid_idx]
        pos_nocons = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=model, scaler=scaler, use_sf=True, use_consensus=False, prioritize_los=False)[valid_idx]
        pos_ccekf  = run_ccekf_tracking(cycles, anchor_keys, anchors, init_p, model=model, scaler=scaler, use_sf=True, use_consensus=True, prioritize_los=True)[valid_idx]

        methods = [
            ("Baseline EKF", pos_base),
            ("EKF + SF", pos_sf),
            ("KalmanNet (IEEE TSP 2022)", pos_knet),
            ("CNN-SF-EKF (Không Consensus)", pos_nocons),
            ("CC-EKF (Đề xuất: Có Consensus)", pos_ccekf)
        ]

        for m_name, pos in methods:
            m = compute_metrics(gt, pos)
            m["Quỹ đạo"] = traj_name
            m["Phương pháp"] = m_name
            all_records.append(m)
            print(f"      {m_name:32s} | MAE: {m['MAE_mm']:6.2f} mm | RMSE: {m['RMSE_mm']:6.2f} mm | P90: {m['P90_mm']:6.2f} mm")

    df_full = pd.DataFrame(all_records)[["Quỹ đạo", "Phương pháp", "MAE_mm", "RMSE_mm", "P90_mm", "Max_mm", "Median_mm"]]

    # Lưu file CSV kết quả
    out_dir = Path("result/Moving")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "static_ccekf_3trajectories_comparison.csv"
    df_full.to_csv(csv_out, index=False)

    # Tính trung bình toàn bộ 3 quỹ đạo cho từng phương pháp
    avg_records = []
    for m_name in [
        "Baseline EKF", "EKF + SF", "KalmanNet (IEEE TSP 2022)",
        "CNN-SF-EKF (Không Consensus)", "CC-EKF (Đề xuất: Có Consensus)"
    ]:
        sub = df_full[df_full["Phương pháp"] == m_name]
        avg_records.append({
            "Phương pháp": m_name,
            "Trung bình MAE (mm)": round(float(sub["MAE_mm"].mean()), 2),
            "Trung bình RMSE (mm)": round(float(sub["RMSE_mm"].mean()), 2),
            "Trung bình P90 (mm)": round(float(sub["P90_mm"].mean()), 2)
        })
    df_avg = pd.DataFrame(avg_records)

    print("\n" + "=" * 90)
    print("BẢNG TỔNG HỢP CHI TIẾT THEO TỪNG QUỸ ĐẠO:")
    print(df_full.to_string(index=False))
    print("=" * 90)
    print("\nBẢNG SO SÁNH TRUNG BÌNH CẢ 3 QUỸ ĐẠO (STRAIGHT + SQUARE + RECTANGLE):")
    print(df_avg.to_string(index=False))
    print("=" * 90)
    print(f"\n[+] Đã lưu bảng kết quả hoàn chỉnh tại: {csv_out.resolve()}")


if __name__ == "__main__":
    main()
