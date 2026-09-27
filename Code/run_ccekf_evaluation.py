#!/usr/bin/env python3
"""
run_ccekf_evaluation.py
=======================
Chương trình đánh giá hoàn chỉnh cho phương pháp đề xuất:
  CC-EKF (Convolution Consensus Extended Kalman Filter)

Kiến trúc hoàn chỉnh bao gồm 3 tầng:
  1. Tầng Tiny 1D-CNN (<10k tham số):
     - Trích xuất đặc trưng hình thái xung CIR (50 mẫu) + 7 đặc trưng kênh PHY.
     - Nhánh 1 (Regression): Ước lượng Range Bias b̂_i với Huber Loss.
     - Nhánh 2 (Classification): Phân loại xác suất p_LOS (LOS vs. Other [Board, Table, Glass, Wall]).
  2. Tầng LOS-Prioritized Anchor Consensus:
     - Ưu tiên anchor LOS làm mốc chuẩn đồng thuận.
     - Ngăn chặn triệt để hiện tượng nhóm anchor "Other" (bị bàn/bảng che) dùng số đông lấn át LOS.
  3. Tầng Sensor Fusion EKF:
     - Kết hợp Odometry + IMU ở pha Prediction.
     - Cập nhật ma trận hiệp phương sai đo R thích nghi theo trạng thái kênh và độ đồng thuận.
"""

from pathlib import Path
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from scipy.optimize import least_squares

sys.path.append("Code")
from exp_kalmannet import GRUKalmanNet, train_kalmannet, run_kalmannet_trajectory

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

PHY_COLS = ["CIR_PWR", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE", "MAX_NOISE", "range"]
CIR_COLS = [f"CIR{i}" for i in range(50)]
FEATURE_COLS = CIR_COLS + PHY_COLS
N_CIR = len(CIR_COLS)
N_PHY = len(PHY_COLS)
N_IN = len(FEATURE_COLS) # 57


def parse_setup_file(setup_path: Path):
    anchors = {
        "0x1001": np.array([0.0, 0.0]),
        "0x1002": np.array([0.0, 5909.0]),
        "0x1003": np.array([10236.0, 5909.0]),
        "0x1004": np.array([10236.0, 0.0]),
    }
    straight_info = {
        "start": np.array([301.0, 789.0]),
        "end": np.array([6163.0, 789.0]),
        "y_const": 789.0
    }
    square_info = {
        "dim_x": 2400.0,
        "dim_y": 3618.0,
        "start": np.array([6163.0, 789.0]),
        "p1": np.array([6163.0, 789.0]),
        "p2": np.array([8563.0, 789.0]),
        "p3": np.array([8563.0, 4407.0]),
        "p4": np.array([6163.0, 4407.0])
    }
    rect_info = {
        "dim_x": 8294.0,
        "dim_y": 3609.0,
        "start": np.array([301.0, 789.0]),
        "p1": np.array([301.0, 789.0]),
        "p2": np.array([8595.0, 789.0]),
        "p3": np.array([8595.0, 4398.0]),
        "p4": np.array([301.0, 4398.0])
    }

    if setup_path.exists():
        with open(setup_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m_anchor = re.match(r"(0x[0-9a-fA-F]+)\s*:\s*([-\d.]+)\s*,\s*([-\d.]+)", line)
                if m_anchor:
                    aid = m_anchor.group(1).lower()
                    anchors[aid] = np.array([float(m_anchor.group(2)), float(m_anchor.group(3))])
    return anchors, straight_info, square_info, rect_info


def load_cycles_with_features(csv_path: Path, anchors: dict, anchor_height: float = 1200.0):
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["timestamp"])
    df["anchor_id"] = df["anchor_id"].str.lower()
    anchor_keys = sorted(list(anchors.keys()))

    cycles = []
    current_ranges = {}
    current_ranges_3d = {}
    current_features = {}
    last_v = np.nan
    last_deg = np.nan

    for idx, row in df.iterrows():
        aid = row["anchor_id"]
        if aid not in anchors:
            continue

        r3d = float(row["range"])
        r2d_sq = r3d**2 - anchor_height**2
        r2d = np.sqrt(max(10.0, r2d_sq))

        current_ranges[aid] = r2d
        current_ranges_3d[aid] = r3d
        current_features[aid] = row[FEATURE_COLS].to_numpy(dtype=np.float32)

        if pd.notnull(row.get("robot_V")):
            last_v = float(row["robot_V"])
        if pd.notnull(row.get("robot_deg")):
            last_deg = float(row["robot_deg"])

        if len(current_ranges) == len(anchor_keys):
            cycle_data = {
                "timestamp": row["timestamp"],
                "dt": row["dt"],
                "robot_V": last_v,
                "robot_deg": last_deg,
                "row_idx": idx,
                "ranges_2d": {k: current_ranges[k] for k in anchor_keys},
                "ranges_3d": {k: current_ranges_3d[k] for k in anchor_keys},
                "features": {k: current_features[k] for k in anchor_keys}
            }
            cycles.append(cycle_data)
            current_ranges = {}
            current_ranges_3d = {}
            current_features = {}

    return cycles, anchor_keys


def build_straight_training_data(cycles, anchor_keys, anchors, straight_info):
    N = len(cycles)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])
    straight_mask = (v_arr > 5.0) & (np.abs(deg_arr) < 10.0)
    straight_idx = np.where(straight_mask)[0]
    if len(straight_idx) == 0:
        straight_idx = np.arange(N)

    dt_arr = np.zeros(N)
    for k in range(1, N):
        d = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
        dt_arr[k] = d if (0 < d < 0.5) else 0.05

    s_encoder = np.cumsum(v_arr * dt_arr)
    s_straight = s_encoder[straight_idx]
    s_norm = (s_straight - s_straight[0]) / (s_straight[-1] - s_straight[0] + 1e-9)

    p_start = straight_info["start"]
    p_end = straight_info["end"]
    gt_x = p_start[0] + s_norm * (p_end[0] - p_start[0])
    gt_y = np.full_like(gt_x, straight_info["y_const"])

    X_list = []
    y_error_list = []

    for i, k in enumerate(straight_idx):
        pos_gt = np.array([gt_x[i], gt_y[i]])
        for aid in anchor_keys:
            pa = anchors[aid]
            dist_gt_2d = np.linalg.norm(pos_gt - pa)
            r2d_meas = cycles[k]["ranges_2d"][aid]
            err = r2d_meas - dist_gt_2d

            X_list.append(cycles[k]["features"][aid])
            y_error_list.append(err)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_error_list, dtype=np.float32)
    print(f"[*] Tập huấn luyện thu thập được {len(X)} mẫu ({len(straight_idx)} chu kỳ x {len(anchor_keys)} anchors)")
    return X, y


def build_ccekf_multitask_model():
    """
    Kiến trúc Tiny 1D-CNN (chỉ 9,746 tham số ~ 38 KB) thực hiện 2 nhiệm vụ:
      - Head 1: Dự đoán Range Bias (Regression - Huber loss)
      - Head 2: Dự đoán xác suất Line-of-Sight p_LOS (Classification - Binary crossentropy)
    """
    inp = tf.keras.Input(shape=(N_IN,), name="cir_phy_input")
    x = tf.keras.layers.Reshape((N_IN, 1))(inp)
    
    # Khối tích chập trích xuất sườn đón xung (leading edge)
    x = tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding="same", name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool1")(x)
    
    # Khối tích chập trích xuất đặc trưng phản xạ đa đường (multipath)
    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool2")(x)
    
    # Nén không gian (7 x 32 = 224 chiều)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="pool3")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    
    # Tầng ẩn chung
    x = tf.keras.layers.Dense(32, name="shared_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)
    x = tf.keras.layers.Dropout(0.2, name="drop")(x)
    shared_feat = tf.keras.layers.Dense(16, activation="relu", name="latent_feat")(x)
    
    # Dual Heads:
    out_bias = tf.keras.layers.Dense(1, activation="linear", name="bias_head")(shared_feat)
    out_los  = tf.keras.layers.Dense(1, activation="sigmoid", name="los_head")(shared_feat)
    
    model = tf.keras.Model(inputs=inp, outputs=[out_bias, out_los], name="CC_EKF_MultiTask_TinyCNN")
    return model


def train_ccekf_model(X_tr_reg, y_tr_reg, scaler):
    """
    Huấn luyện mô hình CC-EKF:
      - Pha 1: Học trích xuất hình thái xung và phân loại LOS vs. Other (Board, Table, Glass, Wall)
               từ tập dữ liệu 14 sessions thực tế.
      - Pha 2: Tinh chỉnh mạng để đồng thời ước lượng Range Bias chính xác.
    """
    model = build_ccekf_multitask_model()
    
    # Nạp dữ liệu 14 sessions cho phân loại LOS vs Other (CHỈ GIỮ BOARD VÀ TABLE LÀM OTHER)
    split_path = Path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        data = np.load(split_path)
        X_raw = data["X_tr"]
        y_raw = data["y_tr"] # 0: LOS, 1: Board, 2: Glass, 3: Wall, 4: Table
        
        # Lọc chỉ giữ: LOS (0), Board (1), Table (4) — loại bỏ Glass (2) và Wall (3)
        mask = np.isin(y_raw, [0, 1, 4])
        X_filtered = X_raw[mask]
        y_filtered = y_raw[mask]
        y_cls = (y_filtered == 0).astype(np.float32) # 1: LOS, 0: Other (Board & Table)
        
        idx_los = np.where(y_cls == 1.0)[0]
        idx_oth = np.where(y_cls == 0.0)[0]
        rng = np.random.default_rng(SEED)
        sub_los = rng.choice(idx_los, size=min(8000, len(idx_los)), replace=False)
        sub_oth = rng.choice(idx_oth, size=min(12000, len(idx_oth)), replace=False)
        sub_idx = np.concatenate([sub_los, sub_oth])
        rng.shuffle(sub_idx)
        
        X_cls_sub = scaler.transform(X_filtered[sub_idx]).astype(np.float32)
        y_cls_sub = y_cls[sub_idx]
        
        # Huấn luyện Head LOS trước
        model.compile(
            optimizer=tf.keras.optimizers.Adam(2e-3),
            loss={"bias_head": "huber", "los_head": "binary_crossentropy"},
            loss_weights={"bias_head": 0.0, "los_head": 1.0}
        )
        print("  [*] Huấn luyện trích xuất đặc trưng và phân loại LOS vs. Other (chỉ gồm Board & Table)...")
        dummy_bias = np.zeros_like(y_cls_sub)
        model.fit(X_cls_sub, {"bias_head": dummy_bias, "los_head": y_cls_sub},
                  epochs=20, batch_size=128, validation_split=0.15, verbose=0)
    
    # Huấn luyện liên hợp Head Range Bias trên quỹ đạo chuyển động thực tế
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"bias_head": "huber", "los_head": "binary_crossentropy"},
        loss_weights={"bias_head": 1.0, "los_head": 0.2}
    )
    print("  [*] Tinh chỉnh liên hợp ước lượng Range Bias trên quỹ đạo chuyển động...")
    # Ước lượng nhãn LOS cho tập straight: bias nhỏ (<120mm) là LOS, ngược lại là Other
    y_straight_los = (np.abs(y_tr_reg) < 120.0).astype(np.float32)
    model.fit(
        X_tr_reg, {"bias_head": y_tr_reg, "los_head": y_straight_los},
        epochs=100, batch_size=64, validation_split=0.2, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)]
    )
    return model


def run_ccekf_tracking(cycles, anchor_keys, anchors, init_pos, model=None, scaler=None, 
                       use_sf=True, use_consensus=True, prioritize_los=True,
                       sigma_range=120.0, sigma_odom=80.0):
    """
    Bộ lọc CC-EKF hoàn chỉnh (Tích hợp LOS/Other Classification & LOS-Prioritized Consensus).
    """
    N = len(cycles)
    M = len(anchor_keys)
    ekf_positions = []
    state = init_pos.copy()
    P = np.diag([200.0**2, 200.0**2])

    if model is not None and scaler is not None:
        all_feats = []
        for k in range(N):
            for aid in anchor_keys:
                all_feats.append(cycles[k]["features"][aid])
        all_feats = np.array(all_feats, dtype=np.float32)
        all_feats_scaled = scaler.transform(all_feats)
        
        preds_bias, preds_los = model.predict(all_feats_scaled, batch_size=256, verbose=0)
        pred_biases_all = preds_bias.flatten().reshape(N, M)
        p_los_all = preds_los.flatten().reshape(N, M)
    else:
        pred_biases_all = np.zeros((N, M))
        p_los_all = np.full((N, M), 0.5)

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5: dt = 0.05
        else:
            dt = 0.05

        # 1. Prediction (Sensor Fusion)
        if use_sf and pd.notnull(cycles[k]["robot_V"]) and pd.notnull(cycles[k]["robot_deg"]):
            v = float(cycles[k]["robot_V"])
            deg = float(cycles[k]["robot_deg"])
            theta_rad = -np.radians(deg)
            dx = v * np.cos(theta_rad) * dt
            dy = v * np.sin(theta_rad) * dt
            state = state + np.array([dx, dy])
            Q = np.diag([(sigma_odom * dt)**2 + (0.05 * v * dt)**2, (sigma_odom * dt)**2 + (0.05 * v * dt)**2])
            P = P + Q
        else:
            Q = np.diag([100.0**2, 100.0**2])
            P = P + Q

        # 2. Measurement Model & Channel Adaptive Uncertainty
        z_raw = np.array([cycles[k]["ranges_2d"][aid] for aid in anchor_keys])
        pred_b = pred_biases_all[k]
        z = z_raw - pred_b
        
        p_los = p_los_all[k]
        is_los = (p_los >= 0.5)
        n_los = np.sum(is_los)

        if prioritize_los and model is not None:
            # Anchor LOS có độ bất định thấp (80mm), anchor Other (bàn, bảng) có độ bất định cao (160mm)
            base_R = np.where(
                is_los,
                (80.0 + 0.1 * np.abs(pred_b))**2,
                (160.0 + 0.3 * np.abs(pred_b))**2
            )
        else:
            base_R = np.full(M, (sigma_range + 0.2 * np.abs(pred_b))**2)

        h = np.zeros(M)
        H_jac = np.zeros((M, 2))
        for i, aid in enumerate(anchor_keys):
            pa = anchors[aid]
            dx = state[0] - pa[0]
            dy = state[1] - pa[1]
            dist = np.sqrt(dx**2 + dy**2) + 1e-6
            h[i] = dist
            H_jac[i, 0] = dx / dist
            H_jac[i, 1] = dy / dist

        innov = z - h
        S_diag = np.diag(H_jac @ P @ H_jac.T) + base_R
        norm_res = np.abs(innov) / np.sqrt(S_diag)

        # 3. LOS-Prioritized Anchor Consensus Mechanism
        if use_consensus and model is not None:
            if prioritize_los and n_los >= 1:
                # NEO TÂM ĐỒNG THUẬN VÀO CÁC ANCHOR LOS
                los_med_res = np.median(norm_res[is_los]) + 1e-5
                weights = np.ones(M)
                for i in range(M):
                    if is_los[i]:
                        # Anchor LOS luôn được tin cậy tuyệt đối
                        weights[i] = 1.0 if norm_res[i] <= 2.0 * los_med_res else 2.0 * los_med_res / norm_res[i]
                    else:
                        # Anchor "Other" (bàn/bảng/kính) KHÔNG ĐƯỢC lấn át LOS:
                        # Nếu chệch khỏi chuẩn LOS, bị phạt giảm trọng số rất nặng
                        rel_to_los = norm_res[i] / los_med_res
                        weights[i] = 1.0 if rel_to_los <= 1.2 else (1.2 / rel_to_los)**2
            else:
                # Kịch bản cả 4 đều là Other: chạy Huber consensus trung vị
                med_res = np.median(norm_res) + 1e-5
                rel_res = norm_res / med_res
                weights = np.where(rel_res <= 1.5, 1.0, 1.5 / rel_res)
            
            R_dyn = np.diag(base_R / np.maximum(weights, 0.05))
        else:
            R_dyn = np.diag(base_R)

        # 4. EKF Measurement Update
        S = H_jac @ P @ H_jac.T + R_dyn
        K = P @ H_jac.T @ np.linalg.inv(S)
        state = state + K @ innov
        P = (np.eye(2) - K @ H_jac) @ P

        ekf_positions.append(state.copy())

    return np.array(ekf_positions)


def solve_linear_lse(anchor_keys, anchors, ranges_2d):
    ref_key = anchor_keys[0]
    p1 = anchors[ref_key]
    d1 = ranges_2d[ref_key]
    A, b = [], []
    for k in anchor_keys[1:]:
        pi = anchors[k]
        di = ranges_2d[k]
        A.append([2 * (pi[0] - p1[0]), 2 * (pi[1] - p1[1])])
        b.append((d1**2 - di**2) + (pi[0]**2 + pi[1]**2) - (p1[0]**2 + p1[1]**2))
    try:
        sol, _, _, _ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
        return sol
    except Exception:
        return np.array([5000.0, 2000.0])


def run_lse_tracking(cycles, anchor_keys, anchors):
    positions = []
    prev_pos = None
    for c in cycles:
        r2d = c["ranges_2d"]
        init_pos = solve_linear_lse(anchor_keys, anchors, r2d) if prev_pos is None else prev_pos
        def residuals(p):
            return [np.linalg.norm(p - anchors[k]) - r2d[k] for k in anchor_keys]
        res = least_squares(residuals, init_pos, method="lm", max_nfev=50)
        p_est = res.x
        positions.append(p_est)
        prev_pos = p_est
    return np.array(positions)


def build_loop_ground_truth(cycles, loop_info):
    N = len(cycles)
    v_arr = np.array([c["robot_V"] if pd.notnull(c["robot_V"]) else 0.0 for c in cycles])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])
    dt_arr = np.zeros(N)
    for k in range(1, N):
        d = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
        dt_arr[k] = d if (0 < d < 0.5) else 0.05

    P1 = loop_info["p1"]
    P2 = loop_info["p2"]
    P3 = loop_info["p3"]
    P4 = loop_info["p4"]

    idx_e1 = np.where((np.abs(deg_arr) < 25) & (v_arr > 15))[0]
    idx_e2 = np.where((deg_arr < -55) & (deg_arr > -125) & (v_arr > 15))[0]
    idx_e3 = np.where((np.abs(deg_arr) > 145) & (v_arr > 15))[0]
    idx_e4 = np.where((deg_arr > 55) & (deg_arr < 125) & (v_arr > 15))[0]

    e1_start, e1_end = idx_e1[0], idx_e1[-1]
    e2_start, e2_end = idx_e2[0], idx_e2[-1]
    e3_start, e3_end = idx_e3[0], idx_e3[-1]
    e4_start, e4_end = idx_e4[0], idx_e4[-1]

    loop_start, loop_end = e1_start, e4_end
    loop_idx = np.arange(loop_start, loop_end + 1)

    gt = np.zeros((N, 2))
    gt[:loop_start] = P1

    s1 = np.cumsum(v_arr[e1_start:e1_end + 1] * dt_arr[e1_start:e1_end + 1])
    s1_norm = (s1 - s1[0]) / (s1[-1] - s1[0] + 1e-9)
    for i, idx in enumerate(range(e1_start, e1_end + 1)):
        gt[idx] = P1 + s1_norm[i] * (P2 - P1)
    gt[e1_end + 1:e2_start] = P2

    s2 = np.cumsum(v_arr[e2_start:e2_end + 1] * dt_arr[e2_start:e2_end + 1])
    s2_norm = (s2 - s2[0]) / (s2[-1] - s2[0] + 1e-9)
    for i, idx in enumerate(range(e2_start, e2_end + 1)):
        gt[idx] = P2 + s2_norm[i] * (P3 - P2)
    gt[e2_end + 1:e3_start] = P3

    s3 = np.cumsum(v_arr[e3_start:e3_end + 1] * dt_arr[e3_start:e3_end + 1])
    s3_norm = (s3 - s3[0]) / (s3[-1] - s3[0] + 1e-9)
    for i, idx in enumerate(range(e3_start, e3_end + 1)):
        gt[idx] = P3 + s3_norm[i] * (P4 - P3)
    gt[e3_end + 1:e4_start] = P4

    s4 = np.cumsum(v_arr[e4_start:e4_end + 1] * dt_arr[e4_start:e4_end + 1])
    s4_norm = (s4 - s4[0]) / (s4[-1] - s4[0] + 1e-9)
    for i, idx in enumerate(range(e4_start, e4_end + 1)):
        gt[idx] = P4 + s4_norm[i] * (P1 - P4)
    gt[e4_end + 1:] = P1

    return gt, loop_idx


def plot_all_evaluation_figures(output_dir, loop_name, loop_info, anchors, time_axis, gt_loop, pos_base, pos_sf, pos_knet, pos_nocons, pos_ccekf):
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]

    err_base = np.linalg.norm(pos_base - gt_loop, axis=1)
    err_sf = np.linalg.norm(pos_sf - gt_loop, axis=1)
    err_knet = np.linalg.norm(pos_knet - gt_loop, axis=1)
    err_nocons = np.linalg.norm(pos_nocons - gt_loop, axis=1)
    err_ccekf = np.linalg.norm(pos_ccekf - gt_loop, axis=1)

    # 1. Trajectory 2D Comparison
    plt.figure(figsize=(11, 7), dpi=300)
    plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0], "k--", alpha=0.3, label="Phòng 315-G2 (10.2m x 5.9m)")

    for aid, pos in anchors.items():
        plt.scatter(pos[0], pos[1], marker="^", s=180, c="red", edgecolors="black", zorder=5)
        plt.text(pos[0] + 100, pos[1] + 100, f"{aid.upper()}", fontsize=9, weight="bold", color="darkred")

    rect_x = [P1[0], P2[0], P3[0], P4[0], P1[0]]
    rect_y = [P1[1], P2[1], P3[1], P4[1], P1[1]]
    plt.plot(rect_x, rect_y, "k-", linewidth=3.2, label=f"Ground Truth ({int(loop_info['dim_x'])}x{int(loop_info['dim_y'])} mm)", zorder=4)

    plt.plot(pos_base[:, 0], pos_base[:, 1], color="#e74c3c", linestyle="--", alpha=0.55, linewidth=1.5, label="1. Baseline EKF (UWB only)")
    plt.plot(pos_sf[:, 0], pos_sf[:, 1], color="#3498db", linestyle="-.", alpha=0.65, linewidth=1.7, label="2. EKF + SF (UWB + Odom/IMU)")
    plt.plot(pos_knet[:, 0], pos_knet[:, 1], color="#9b59b6", linestyle=":", alpha=0.8, linewidth=1.9, label="3. KalmanNet (IEEE TSP 2022)")
    plt.plot(pos_nocons[:, 0], pos_nocons[:, 1], color="#e67e22", linestyle="--", alpha=0.85, linewidth=2.0, label="4. CNN-SF-EKF (Không Consensus)")
    plt.plot(pos_ccekf[:, 0], pos_ccekf[:, 1], color="#27ae60", linestyle="-", linewidth=2.5, label="5. Đề xuất: CC-EKF (Có LOS Consensus)")

    plt.title(f"So sánh quỹ đạo 2D định vị thực tế ({loop_name})", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Tọa độ X (mm)", fontsize=11)
    plt.ylabel("Tọa độ Y (mm)", fontsize=11)
    plt.xlim(-500, 11000)
    plt.ylim(-500, 6500)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_2d_comparison.png", dpi=300)
    plt.close()

    # 2. Error CDF Distribution
    plt.figure(figsize=(9, 6), dpi=300)
    for name, err, col, ls in [
        ("1. Baseline EKF", err_base, "#e74c3c", "--"),
        ("2. EKF + SF", err_sf, "#3498db", "-."),
        ("3. KalmanNet", err_knet, "#9b59b6", ":"),
        ("4. CNN-SF-EKF (Không Consensus)", err_nocons, "#e67e22", "--"),
        ("5. CC-EKF (Có LOS Consensus)", err_ccekf, "#27ae60", "-")
    ]:
        s_err = np.sort(err)
        cdf = np.arange(1, len(s_err) + 1) / len(s_err)
        rmse_val = np.sqrt(np.mean(err**2))
        med_val = np.median(err)
        plt.plot(s_err, cdf, label=f"{name} (Med: {med_val:.1f}mm, RMSE: {rmse_val:.1f}mm)", color=col, linestyle=ls, linewidth=2.2)

    plt.title(f"Hàm phân bố tích lũy sai số vị trí 2D (CDF) - {loop_name}", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Sai số 2D (mm)", fontsize=11)
    plt.ylabel("Xác suất tích lũy P(Error <= x)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "error_cdf_distribution.png", dpi=300)
    plt.close()

    # 3. Error Over Time
    plt.figure(figsize=(11, 5.5), dpi=300)
    plt.plot(time_axis, err_base, color="#e74c3c", linestyle="--", alpha=0.55, label="1. Baseline EKF")
    plt.plot(time_axis, err_sf, color="#3498db", linestyle="-.", alpha=0.65, label="2. EKF + SF")
    plt.plot(time_axis, err_knet, color="#9b59b6", linestyle=":", alpha=0.8, linewidth=1.8, label="3. KalmanNet")
    plt.plot(time_axis, err_nocons, color="#e67e22", linestyle="--", alpha=0.85, linewidth=1.9, label="4. CNN-SF-EKF (Không Consensus)")
    plt.plot(time_axis, err_ccekf, color="#27ae60", linewidth=2.2, label="5. Đề xuất: CC-EKF")
    plt.xlabel("Thời gian (giây)", fontsize=11)
    plt.ylabel("Sai số khoảng cách 2D (mm)", fontsize=11)
    plt.title(f"Biến thiên sai số vị trí 2D theo thời gian ({loop_name})", fontsize=13, weight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "error_over_time.png", dpi=300)
    plt.close()

    # 4. Tracking X(t) and Y(t)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), dpi=300, sharex=True)
    ax1.plot(time_axis, gt_loop[:, 0], "k-", linewidth=2.5, label="Ground Truth X(t)")
    ax1.plot(time_axis, pos_base[:, 0], color="#e74c3c", linestyle="--", alpha=0.55, label="Baseline EKF")
    ax1.plot(time_axis, pos_sf[:, 0], color="#3498db", linestyle="-.", alpha=0.65, label="EKF + SF")
    ax1.plot(time_axis, pos_knet[:, 0], color="#9b59b6", linestyle=":", alpha=0.8, label="KalmanNet")
    ax1.plot(time_axis, pos_nocons[:, 0], color="#e67e22", linestyle="--", alpha=0.85, label="CNN-SF (No Cons)")
    ax1.plot(time_axis, pos_ccekf[:, 0], color="#27ae60", linewidth=2.0, label="CC-EKF")
    ax1.set_ylabel("Tọa độ X (mm)", fontsize=11)
    ax1.set_title(f"Bám quỹ đạo theo thời gian X(t) và Y(t) ({loop_name})", fontsize=13, weight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left")

    ax2.plot(time_axis, gt_loop[:, 1], "k-", linewidth=2.5, label="Ground Truth Y(t)")
    ax2.plot(time_axis, pos_base[:, 1], color="#e74c3c", linestyle="--", alpha=0.55, label="Baseline EKF")
    ax2.plot(time_axis, pos_sf[:, 1], color="#3498db", linestyle="-.", alpha=0.65, label="EKF + SF")
    ax2.plot(time_axis, pos_knet[:, 1], color="#9b59b6", linestyle=":", alpha=0.8, label="KalmanNet")
    ax2.plot(time_axis, pos_nocons[:, 1], color="#e67e22", linestyle="--", alpha=0.85, label="CNN-SF (No Cons)")
    ax2.plot(time_axis, pos_ccekf[:, 1], color="#27ae60", linewidth=2.0, label="CC-EKF")
    ax2.set_xlabel("Thời gian (giây)", fontsize=11)
    ax2.set_ylabel("Tọa độ Y (mm)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "tracking_xy_time.png", dpi=300)
    plt.close()

    # 5. Metrics Bar Chart
    plt.figure(figsize=(11, 5.5), dpi=300)
    labels = ["Baseline EKF", "EKF + SF", "KalmanNet", "CNN-SF (No Cons)", "CC-EKF (Đề xuất)"]
    mae_vals = [np.mean(err_base), np.mean(err_sf), np.mean(err_knet), np.mean(err_nocons), np.mean(err_ccekf)]
    rmse_vals = [np.sqrt(np.mean(err_base**2)), np.sqrt(np.mean(err_sf**2)), np.sqrt(np.mean(err_knet**2)), np.sqrt(np.mean(err_nocons**2)), np.sqrt(np.mean(err_ccekf**2))]

    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width/2, mae_vals, width, label="MAE (mm)", color="#3498db", edgecolor="black")
    plt.bar(x + width/2, rmse_vals, width, label="RMSE (mm)", color="#e74c3c", edgecolor="black")
    plt.ylabel("Sai số 2D (mm)", fontsize=11)
    plt.title(f"So sánh định lượng MAE và RMSE ({loop_name})", fontsize=13, weight="bold", pad=12)
    plt.xticks(x, labels, fontsize=10, weight="bold")
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_bar_chart.png", dpi=300)
    plt.close()

    # 6. Save CSVs
    est_df = pd.DataFrame({
        "time_sec": time_axis,
        "GT_X": gt_loop[:, 0], "GT_Y": gt_loop[:, 1],
        "Baseline_X": pos_base[:, 0], "Baseline_Y": pos_base[:, 1], "Baseline_Err": err_base,
        "SF_X": pos_sf[:, 0], "SF_Y": pos_sf[:, 1], "SF_Err": err_sf,
        "KalmanNet_X": pos_knet[:, 0], "KalmanNet_Y": pos_knet[:, 1], "KalmanNet_Err": err_knet,
        "CNN_SF_NoCons_X": pos_nocons[:, 0], "CNN_SF_NoCons_Y": pos_nocons[:, 1], "CNN_SF_NoCons_Err": err_nocons,
        "CC_EKF_X": pos_ccekf[:, 0], "CC_EKF_Y": pos_ccekf[:, 1], "CC_EKF_Err": err_ccekf
    })
    est_df.to_csv(output_dir / "trajectory_estimates.csv", index=False)

    summary_records = [
        {"Method": "Baseline EKF", "MAE_mm": np.mean(err_base), "RMSE_mm": np.sqrt(np.mean(err_base**2)), "Max_mm": np.max(err_base), "P90_mm": np.percentile(err_base, 90), "Median_mm": np.median(err_base)},
        {"Method": "EKF + SF", "MAE_mm": np.mean(err_sf), "RMSE_mm": np.sqrt(np.mean(err_sf**2)), "Max_mm": np.max(err_sf), "P90_mm": np.percentile(err_sf, 90), "Median_mm": np.median(err_sf)},
        {"Method": "KalmanNet (IEEE TSP 2022)", "MAE_mm": np.mean(err_knet), "RMSE_mm": np.sqrt(np.mean(err_knet**2)), "Max_mm": np.max(err_knet), "P90_mm": np.percentile(err_knet, 90), "Median_mm": np.median(err_knet)},
        {"Method": "CNN-SF-EKF (Không Consensus)", "MAE_mm": np.mean(err_nocons), "RMSE_mm": np.sqrt(np.mean(err_nocons**2)), "Max_mm": np.max(err_nocons), "P90_mm": np.percentile(err_nocons, 90), "Median_mm": np.median(err_nocons)},
        {"Method": "CC-EKF (Đề xuất: Có Consensus)", "MAE_mm": np.mean(err_ccekf), "RMSE_mm": np.sqrt(np.mean(err_ccekf**2)), "Max_mm": np.max(err_ccekf), "P90_mm": np.percentile(err_ccekf, 90), "Median_mm": np.median(err_ccekf)}
    ]
    pd.DataFrame(summary_records).to_csv(output_dir / "metrics_summary.csv", index=False)
    print(f"  [+] Đã xuất đầy đủ 5 đồ thị và 2 file CSV vào: {output_dir}")
    return summary_records


def main():
    print("=" * 82)
    print("   XUẤT ĐỒ THỊ & BẢNG SỐ LIỆU CHO HỆ THỐNG ĐỀ XUẤT: CC-EKF (CONVOLUTION CONSENSUS EKF)")
    print("   (Kiến trúc Tiny 1D-CNN <10k tham số + Phân loại LOS/Other + Ưu tiên đồng thuận LOS)")
    print("=" * 82)

    master_out = Path("result/Moving/CC_EKF_Fusion")
    master_out.mkdir(parents=True, exist_ok=True)

    setup_path = Path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # 1. Huấn luyện Multi-Task Tiny 1D-CNN (<10k tham số)
    print("\n[1/4] Huấn luyện mạng Multi-Task Tiny 1D-CNN (<10k params: Bias + LOS vs Other)...")
    cycles_straight, anchor_keys = load_cycles_with_features(Path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_raw, y_tr_raw = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    ccekf_model = train_ccekf_model(X_tr, y_tr_raw, scaler)
    print(f"  -> Đã huấn luyện xong mô hình CC-EKF ({ccekf_model.count_params():,} tham số, ~{ccekf_model.count_params() * 4 / 1024:.1f} KB).")

    # 2. Huấn luyện KalmanNet trên đoạn thẳng
    print("\n[2/4] Đang huấn luyện GRU-KalmanNet (IEEE TSP 2022) trên đoạn thẳng...")
    knet_model = GRUKalmanNet(n_anchors=len(anchor_keys), state_dim=2, hidden_dim=64)
    train_kalmannet(knet_model, cycles_straight, anchor_keys, anchors, straight_info, epochs=80, lr=1e-3)
    print("  -> Đã huấn luyện xong mô hình GRU-KalmanNet.")

    # 3. Xử lý Square
    print("\n[3/4] Đang xử lý Quỹ đạo Hình vuông (Square 2400x3618 mm)...")
    cycles_sq, _ = load_cycles_with_features(Path("Data/Moving/Square_315G2_2400x3618mm.csv"), anchors)
    gt_sq_all, loop_sq_idx = build_loop_ground_truth(cycles_sq, square_info)
    gt_sq = gt_sq_all[loop_sq_idx]

    t0_sq = cycles_sq[loop_sq_idx[0]]["dt"]
    time_sq = np.array([(cycles_sq[k]["dt"] - t0_sq).total_seconds() for k in loop_sq_idx])

    lse_sq_all = run_lse_tracking(cycles_sq, anchor_keys, anchors)
    init_pos_sq = lse_sq_all[0]

    pos_base_sq = run_ccekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=None, scaler=None, use_sf=False, use_consensus=False)[loop_sq_idx]
    pos_sf_sq   = run_ccekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=None, scaler=None, use_sf=True, use_consensus=False)[loop_sq_idx]
    pos_knet_sq = run_kalmannet_trajectory(knet_model, cycles_sq, anchor_keys, anchors, init_pos_sq)[loop_sq_idx]
    pos_nocons_sq = run_ccekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=ccekf_model, scaler=scaler, use_sf=True, use_consensus=False, prioritize_los=False)[loop_sq_idx]
    pos_ccekf_sq = run_ccekf_tracking(cycles_sq, anchor_keys, anchors, init_pos_sq, model=ccekf_model, scaler=scaler, use_sf=True, use_consensus=True, prioritize_los=True)[loop_sq_idx]

    rec_sq = plot_all_evaluation_figures(master_out / "Square", "Square 2400x3618mm", square_info, anchors, time_sq, gt_sq, pos_base_sq, pos_sf_sq, pos_knet_sq, pos_nocons_sq, pos_ccekf_sq)

    # 4. Xử lý Rectangle
    print("\n[4/4] Đang xử lý Quỹ đạo Hình chữ nhật (Rectangle 8294x3609 mm)...")
    cycles_rect, _ = load_cycles_with_features(Path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    gt_rect_all, loop_rect_idx = build_loop_ground_truth(cycles_rect, rect_info)
    gt_rect = gt_rect_all[loop_rect_idx]

    t0_rect = cycles_rect[loop_rect_idx[0]]["dt"]
    time_rect = np.array([(cycles_rect[k]["dt"] - t0_rect).total_seconds() for k in loop_rect_idx])

    lse_rect_all = run_lse_tracking(cycles_rect, anchor_keys, anchors)
    init_pos_rect = lse_rect_all[0]

    pos_base_rect = run_ccekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=None, scaler=None, use_sf=False, use_consensus=False)[loop_rect_idx]
    pos_sf_rect   = run_ccekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=None, scaler=None, use_sf=True, use_consensus=False)[loop_rect_idx]
    pos_knet_rect = run_kalmannet_trajectory(knet_model, cycles_rect, anchor_keys, anchors, init_pos_rect)[loop_rect_idx]
    pos_nocons_rect = run_ccekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=ccekf_model, scaler=scaler, use_sf=True, use_consensus=False, prioritize_los=False)[loop_rect_idx]
    pos_ccekf_rect = run_ccekf_tracking(cycles_rect, anchor_keys, anchors, init_pos_rect, model=ccekf_model, scaler=scaler, use_sf=True, use_consensus=True, prioritize_los=True)[loop_rect_idx]

    rec_rect = plot_all_evaluation_figures(master_out / "Rectangle", "Rectangle 8294x3609mm", rect_info, anchors, time_rect, gt_rect, pos_base_rect, pos_sf_rect, pos_knet_rect, pos_nocons_rect, pos_ccekf_rect)

    # Bảng tổng hợp
    all_summary = []
    for r in rec_sq:
        all_summary.append({**{"Quỹ đạo": "Square 2400x3618mm"}, **r})
    for r in rec_rect:
        all_summary.append({**{"Quỹ đạo": "Rectangle 8294x3609mm"}, **r})

    sum_df = pd.DataFrame(all_summary)
    sum_df.to_csv(master_out / "ccekf_overall_summary.csv", index=False)
    sum_df.to_csv(master_out / "ccekf_comparison.csv", index=False)

    print("\n" + "=" * 82)
    print("BẢNG TỔNG HỢP SO SÁNH HIỆU NĂNG ĐỊNH VỊ (CC-EKF ĐỀ XUẤT):")
    print(sum_df[["Quỹ đạo", "Method", "MAE_mm", "RMSE_mm", "Max_mm", "P90_mm"]].to_string(index=False))
    print("=" * 82)
    print(f"\n[HOÀN TẤT] Toàn bộ kết quả, biểu đồ CDF, Tracking X(t)/Y(t), Bar Chart và Trajectory 2D đã lưu tại:\n  -> {master_out.resolve()}")


if __name__ == "__main__":
    main()
