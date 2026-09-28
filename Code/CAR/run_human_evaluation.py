#!/usr/bin/env python3
"""
run_human_evaluation.py
=======================
Chương trình đánh giá định vị trên tập dữ liệu Người di chuyển (Moving_Human_315G2.csv):
  - Tham số độ cao: h = 0 mm (Tag và Anchor cùng độ cao danh định, không hạ hình chiếu 3D sang 2D)
  - Không sử dụng Sensor Fusion (use_sf = False) do người mang Tag, không có Odometry bánh xe (robot_V = 0.0)
  - Quỹ đạo hình chữ nhật: 8590 x 3480 mm, điểm xuất phát (301, 789) mm

Các thuật toán so sánh:
  1. LSE (Least Squares Estimation / Multilateration hình học)
  2. Baseline EKF (Random Walk / Chuẩn không Odometry, UWB only)
  3. EKF-CV (Constant Velocity EKF 4 trạng thái, UWB only)
  4. KalmanNet (IEEE TSP 2022, UWB only)
  5. CNN-EKF (Tiny 1D-CNN ước lượng Bias, không Consensus, UWB only)
  6. CC-EKF (Đề xuất: Tiny 1D-CNN Bias + Phân loại LOS/Other + Ưu tiên đồng thuận LOS, UWB only)

Xuất đồ thị 300 DPI và các file CSV tại:
  result/Moving/Human_NoSF_Evaluation/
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
sys.path.append(".")
sys.path.append("..")

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

PHY_COLS = ["CIR_PWR", "FP_AMP1", "FP_AMP2", "FP_AMP3", "STDEV_NOISE", "MAX_NOISE", "range"]
CIR_COLS = [f"CIR{i}" for i in range(50)]
FEATURE_COLS = CIR_COLS + PHY_COLS
N_CIR = len(CIR_COLS)
N_PHY = len(PHY_COLS)
N_IN = len(FEATURE_COLS) # 57


def get_path(rel_path: str) -> Path:
    candidates = [
        Path(rel_path),
        Path("..") / rel_path,
        Path("../..") / rel_path,
        Path("CAR") / rel_path
    ]
    for c in candidates:
        if c.exists():
            return c
    return Path(rel_path)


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
    human_info = {
        "dim_x": 8590.0,
        "dim_y": 3480.0,
        "start": np.array([301.0, 789.0]),
        "p1": np.array([301.0, 789.0]),
        "p2": np.array([301.0 + 8590.0, 789.0]),
        "p3": np.array([301.0 + 8590.0, 789.0 + 3480.0]),
        "p4": np.array([301.0, 789.0 + 3480.0]),
        "h": 0.0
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
                
                m_human = re.match(r"human\s*:\s*h\s*=\s*([-\d.]+)\s*,\s*([-\d.]+)\s*x\s*([-\d.]+)\s*,\s*start\s*in\s*([-\d.]+)\s*,\s*([-\d.]+)", line, re.IGNORECASE)
                if m_human:
                    h_val = float(m_human.group(1))
                    dx = float(m_human.group(2))
                    dy = float(m_human.group(3))
                    sx = float(m_human.group(4))
                    sy = float(m_human.group(5))
                    human_info = {
                        "dim_x": dx,
                        "dim_y": dy,
                        "start": np.array([sx, sy]),
                        "p1": np.array([sx, sy]),
                        "p2": np.array([sx + dx, sy]),
                        "p3": np.array([sx + dx, sy + dy]),
                        "p4": np.array([sx, sy + dy]),
                        "h": h_val
                    }

    return anchors, straight_info, human_info


def load_cycles_with_features(csv_path: Path, anchors: dict, anchor_height: float = 0.0):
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
        if anchor_height > 0.0:
            r2d_sq = r3d**2 - anchor_height**2
            r2d = np.sqrt(max(10.0, r2d_sq))
        else:
            r2d = r3d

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
    return X, y


def build_ccekf_multitask_model(num_classes: int = 5):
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
    out_los  = tf.keras.layers.Dense(num_classes, activation="softmax", name="los_head")(shared_feat)
    
    model = tf.keras.Model(inputs=inp, outputs=[out_bias, out_los], name="CC_EKF_MultiTask_TinyCNN")
    return model


def train_ccekf_model(X_tr_reg, y_tr_reg, scaler, num_classes: int = 5):
    model = build_ccekf_multitask_model(num_classes=num_classes)
    
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        data = np.load(split_path)
        X_raw = data["X_tr"]
        y_raw = data["y_tr"]
        
        rng = np.random.default_rng(SEED)
        sub_indices = []
        for c in range(num_classes):
            idx_c = np.where(y_raw == c)[0]
            sub_indices.append(rng.choice(idx_c, size=min(4000, len(idx_c)), replace=False))
        sub_idx = np.concatenate(sub_indices)
        rng.shuffle(sub_idx)
        
        X_cls_sub = scaler.transform(X_raw[sub_idx]).astype(np.float32)
        y_cls_sub = y_raw[sub_idx].astype(np.int32)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(2e-3),
            loss={"bias_head": "huber", "los_head": "sparse_categorical_crossentropy"},
            loss_weights={"bias_head": 0.0, "los_head": 1.0}
        )
        print("  [*] Huấn luyện Tiny 1D-CNN trích xuất đặc trưng & phân loại 5 nhãn...")
        dummy_bias = np.zeros(len(y_cls_sub), dtype=np.float32)
        model.fit(X_cls_sub, {"bias_head": dummy_bias, "los_head": y_cls_sub},
                  epochs=20, batch_size=128, validation_split=0.15, verbose=0)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"bias_head": "huber", "los_head": "sparse_categorical_crossentropy"},
        loss_weights={"bias_head": 1.0, "los_head": 0.0}
    )
    print("  [*] Tinh chỉnh liên hợp ước lượng Range Bias...")
    dummy_cls = np.zeros(len(y_tr_reg), dtype=np.int32)
    model.fit(
        X_tr_reg, {"bias_head": y_tr_reg, "los_head": dummy_cls},
        epochs=100, batch_size=64, validation_split=0.2, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)]
    )
    return model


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
        return np.array([4000.0, 2500.0])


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


def run_ccekf_tracking(cycles, anchor_keys, anchors, init_pos, model=None, scaler=None, 
                       use_sf=False, use_consensus=True, prioritize_los=True,
                       sigma_range=120.0, sigma_odom=80.0):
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
        
        preds_bias, preds_cls = model.predict(all_feats_scaled, batch_size=256, verbose=0)
        pred_biases_all = preds_bias.flatten().reshape(N, M)
        if preds_cls.ndim == 2 and preds_cls.shape[1] > 1:
            p_los_all = preds_cls[:, 0].reshape(N, M)
        else:
            p_los_all = preds_cls.flatten().reshape(N, M)
    else:
        pred_biases_all = np.zeros((N, M))
        p_los_all = np.full((N, M), 0.5)

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5: dt = 0.05
        else:
            dt = 0.05

        # 1. Prediction (use_sf = False khi không có Odometry bánh xe)
        if use_sf and pd.notnull(cycles[k]["robot_V"]) and float(cycles[k]["robot_V"]) > 0:
            v = float(cycles[k]["robot_V"])
            deg = float(cycles[k]["robot_deg"])
            theta_rad = -np.radians(deg)
            dx = v * np.cos(theta_rad) * dt
            dy = v * np.sin(theta_rad) * dt
            state = state + np.array([dx, dy])
            Q = np.diag([(sigma_odom * dt)**2 + (0.05 * v * dt)**2, (sigma_odom * dt)**2 + (0.05 * v * dt)**2])
            P = P + Q
        else:
            # Random Walk Process Model cho UWB thuần (không Odometry)
            # Người đi bộ tốc độ ~0.5m/s (500mm/s), độ bất định di chuyển trong dt=0.05s: ~25mm
            Q = np.diag([60.0**2, 60.0**2])
            P = P + Q

        # 2. Measurement Model
        z_raw = np.array([cycles[k]["ranges_2d"][aid] for aid in anchor_keys])
        pred_b = pred_biases_all[k]
        z = z_raw - pred_b
        
        p_los = p_los_all[k]
        is_los = (p_los >= 0.5)
        n_los = np.sum(is_los)

        if prioritize_los and model is not None:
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

        # 3. LOS-Prioritized Consensus
        if use_consensus and model is not None:
            if prioritize_los and n_los >= 1:
                los_med_res = np.median(norm_res[is_los]) + 1e-5
                weights = np.ones(M)
                for i in range(M):
                    if is_los[i]:
                        weights[i] = 1.0 if norm_res[i] <= 2.0 * los_med_res else 2.0 * los_med_res / norm_res[i]
                    else:
                        rel_to_los = norm_res[i] / los_med_res
                        weights[i] = 1.0 if rel_to_los <= 1.2 else (1.2 / rel_to_los)**2
            else:
                med_res = np.median(norm_res) + 1e-5
                rel_res = norm_res / med_res
                weights = np.where(rel_res <= 1.5, 1.0, 1.5 / rel_res)
            
            R_dyn = np.diag(base_R / np.maximum(weights, 0.05))
        else:
            R_dyn = np.diag(base_R)

        # 4. Update
        S = H_jac @ P @ H_jac.T + R_dyn
        K = P @ H_jac.T @ np.linalg.inv(S)
        state = state + K @ innov
        P = (np.eye(2) - K @ H_jac) @ P

        ekf_positions.append(state.copy())

    return np.array(ekf_positions)


def run_ekf_constant_velocity(cycles, anchor_keys, anchors, init_pos, sigma_a=600.0, sigma_range=120.0):
    """
    Bộ lọc EKF trạng thái 4 chiều Constant Velocity [x, vx, y, vy] cho UWB thuần (không Odometry bánh xe).
    """
    N = len(cycles)
    M = len(anchor_keys)
    state = np.array([init_pos[0], 0.0, init_pos[1], 0.0])
    P = np.diag([200.0**2, 500.0**2, 200.0**2, 500.0**2])
    positions = []

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5: dt = 0.05
        else:
            dt = 0.05

        # 1. Prediction (Constant Velocity)
        F = np.array([
            [1.0,  dt, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0,  dt],
            [0.0, 0.0, 0.0, 1.0]
        ])
        q11 = 0.25 * (dt**4) * (sigma_a**2)
        q12 = 0.5  * (dt**3) * (sigma_a**2)
        q22 = (dt**2) * (sigma_a**2)
        Q = np.array([
            [q11, q12, 0.0, 0.0],
            [q12, q22, 0.0, 0.0],
            [0.0, 0.0, q11, q12],
            [0.0, 0.0, q12, q22]
        ])
        state = F @ state
        P = F @ P @ F.T + Q

        # 2. Measurement Model
        z = np.array([cycles[k]["ranges_2d"][aid] for aid in anchor_keys])
        h = np.zeros(M)
        H = np.zeros((M, 4))
        for i, aid in enumerate(anchor_keys):
            pa = anchors[aid]
            dx = state[0] - pa[0]
            dy = state[2] - pa[1]
            dist = np.sqrt(dx**2 + dy**2) + 1e-6
            h[i] = dist
            H[i, 0] = dx / dist
            H[i, 2] = dy / dist

        innov = z - h
        R = np.eye(M) * (sigma_range**2)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        state = state + K @ innov
        P = (np.eye(4) - K @ H) @ P

        positions.append(np.array([state[0], state[2]]))

    return np.array(positions)


def build_human_ground_truth(cycles, human_info):
    """
    Xây dựng Ground Truth cho chuyển động người đi bộ dựa trên diễn biến góc la bàn (robot_deg):
      - Cạnh 1: Đi từ P1(301, 789) -> P2(8891, 789) dọc trục +X (deg ~ 0°)
      - Góc rẽ 1: Xoay tại P2
      - Cạnh 2: Đi từ P2(8891, 789) -> P3(8891, 4269) dọc trục +Y (deg ~ -90°)
      - Góc rẽ 2: Xoay tại P3
      - Cạnh 3: Đi từ P3(8891, 4269) -> P4(301, 4269) dọc trục -X (deg ~ ±180°)
      - Góc rẽ 3: Xoay tại P4
      - Cạnh 4: Đi từ P4(301, 4269) -> P1(301, 789) dọc trục -Y (deg ~ +90°)
    """
    N = len(cycles)
    degs = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles])
    
    # Xác định các phân đoạn dựa trên ngưỡng góc định hướng
    idx_e1 = np.where(np.abs(degs) < 25)[0]
    idx_e2 = np.where((degs < -55) & (degs > -125))[0]
    idx_e3 = np.where(np.abs(degs) > 145)[0]
    idx_e4 = np.where((degs > 55) & (degs < 125))[0]

    e1_start, e1_end = idx_e1[0], idx_e1[-1]
    e2_start, e2_end = idx_e2[0], idx_e2[-1]
    e3_start, e3_end = idx_e3[0], idx_e3[-1]
    e4_start, e4_end = idx_e4[0], idx_e4[-1]

    loop_start = e1_start
    loop_end = e4_end
    loop_idx = np.arange(loop_start, loop_end + 1)

    P1 = human_info["p1"]
    P2 = human_info["p2"]
    P3 = human_info["p3"]
    P4 = human_info["p4"]

    gt = np.zeros((N, 2))
    gt[:loop_start] = P1

    # Cạnh 1: P1 -> P2
    n_e1 = e1_end - e1_start + 1
    s1 = np.linspace(0.0, 1.0, n_e1)
    for i, idx in enumerate(range(e1_start, e1_end + 1)):
        gt[idx] = P1 + s1[i] * (P2 - P1)
    gt[e1_end + 1:e2_start] = P2

    # Cạnh 2: P2 -> P3
    n_e2 = e2_end - e2_start + 1
    s2 = np.linspace(0.0, 1.0, n_e2)
    for i, idx in enumerate(range(e2_start, e2_end + 1)):
        gt[idx] = P2 + s2[i] * (P3 - P2)
    gt[e2_end + 1:e3_start] = P3

    # Cạnh 3: P3 -> P4
    n_e3 = e3_end - e3_start + 1
    s3 = np.linspace(0.0, 1.0, n_e3)
    for i, idx in enumerate(range(e3_start, e3_end + 1)):
        gt[idx] = P3 + s3[i] * (P4 - P3)
    gt[e3_end + 1:e4_start] = P4

    # Cạnh 4: P4 -> P1
    n_e4 = e4_end - e4_start + 1
    s4 = np.linspace(0.0, 1.0, n_e4)
    for i, idx in enumerate(range(e4_start, e4_end + 1)):
        gt[idx] = P4 + s4[i] * (P1 - P4)
    gt[e4_end + 1:] = P1

    edge_slices = {
        "Cạnh 1 (P1->P2, 8590mm, +X)": range(e1_start, e1_end + 1),
        "Cạnh 2 (P2->P3, 3480mm, +Y)": range(e2_start, e2_end + 1),
        "Cạnh 3 (P3->P4, 8590mm, -X)": range(e3_start, e3_end + 1),
        "Cạnh 4 (P4->P1, 3480mm, -Y)": range(e4_start, e4_end + 1)
    }

    return gt, loop_idx, edge_slices


def dist_to_rect(p, P1, P2, P3, P4):
    """Tính khoảng cách vuông góc từ điểm p tới chu vi hình chữ nhật."""
    x, y = p[0], p[1]
    x_min, x_max = min(P1[0], P2[0]), max(P1[0], P2[0])
    y_min, y_max = min(P1[1], P3[1]), max(P1[1], P3[1])

    d_bottom = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_min)**2)
    d_top    = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_max)**2)
    d_left   = np.sqrt((x - x_min)**2 + (y - np.clip(y, y_min, y_max))**2)
    d_right  = np.sqrt((x - x_max)**2 + (y - np.clip(y, y_min, y_max))**2)
    return min(d_bottom, d_top, d_left, d_right)


def calculate_metrics(errors):
    return {
        "MAE_mm": float(np.mean(errors)),
        "RMSE_mm": float(np.sqrt(np.mean(errors**2))),
        "Std_mm": float(np.std(errors)),
        "Median_mm": float(np.median(errors)),
        "Max_mm": float(np.max(errors)),
        "P90_mm": float(np.percentile(errors, 90))
    }


def plot_all_figures(output_dir: Path, human_info: dict, anchors: dict, time_axis: np.ndarray, 
                     gt_loop: np.ndarray, method_trajectories: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = human_info["p1"], human_info["p2"], human_info["p3"], human_info["p4"]

    colors = {
        "LSE (Trilateration)": "#7f7f7f",
        "Baseline EKF (UWB only)": "#1f77b4",
        "EKF-CV (Constant Velocity)": "#ff7f0e",
        "CNN-EKF (Không Consensus)": "#2ca02c",
        "CC-EKF (Đề xuất: Có Consensus)": "#d62728"
    }
    linestyles = {
        "LSE (Trilateration)": ":",
        "Baseline EKF (UWB only)": "--",
        "EKF-CV (Constant Velocity)": "-.",
        "CNN-EKF (Không Consensus)": "--",
        "CC-EKF (Đề xuất: Có Consensus)": "-"
    }

    converged_methods = method_trajectories

    # 1. Trajectory 2D Comparison
    plt.figure(figsize=(11, 7), dpi=300)
    plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0], "k--", alpha=0.3, label="Phòng 315-G2 (10.2m x 5.9m)")

    for aid, pos in anchors.items():
        plt.scatter(pos[0], pos[1], marker="^", s=180, c="red", edgecolors="black", zorder=5)
        plt.text(pos[0] + 100, pos[1] + 100, f"{aid.upper()}", fontsize=9, weight="bold", color="darkred")

    rect_x = [P1[0], P2[0], P3[0], P4[0], P1[0]]
    rect_y = [P1[1], P2[1], P3[1], P4[1], P1[1]]
    plt.plot(rect_x, rect_y, "k-", linewidth=3.2, label=f"Ground Truth Người ({int(human_info['dim_x'])}x{int(human_info['dim_y'])} mm)", zorder=4)

    for name, pos in converged_methods.items():
        plt.plot(pos[:, 0], pos[:, 1], label=name, color=colors.get(name, "blue"),
                 linestyle=linestyles.get(name, "-"), linewidth=2.0, alpha=0.85)

    plt.scatter([P1[0]], [P1[1]], marker="*", s=320, c="gold", edgecolors="black", zorder=6, label="Xuất phát (301, 789)")
    plt.xlabel("X (mm)", fontsize=12, fontweight="bold")
    plt.ylabel("Y (mm)", fontsize=12, fontweight="bold")
    plt.title("Quỹ đạo 2D Người Đi Bộ (h = 0, Không dùng Sensor Fusion)", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    plt.xlim(-500, 11000)
    plt.ylim(-500, 6500)
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_2d_comparison.png")
    plt.close()

    # 2. Error CDF Distribution
    plt.figure(figsize=(9, 6), dpi=300)
    for name, pos in converged_methods.items():
        err = np.linalg.norm(pos - gt_loop, axis=1)
        err_sorted = np.sort(err)
        cdf = np.linspace(0, 1, len(err_sorted))
        plt.plot(err_sorted, cdf, label=f"{name} (P90={np.percentile(err, 90):.0f}mm)",
                 color=colors.get(name, "blue"), linestyle=linestyles.get(name, "-"), linewidth=2.2)

    plt.xlabel("Sai số định vị 2D (mm)", fontsize=12, fontweight="bold")
    plt.ylabel("Xác suất tích lũy (CDF)", fontsize=12, fontweight="bold")
    plt.title("Phân bố Sai số Tích lũy (CDF) - Người Đi Bộ (h = 0, Không SF)", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.axvline(x=200, color="k", linestyle=":", alpha=0.4, label="Ngưỡng 200 mm")
    plt.axvline(x=500, color="gray", linestyle=":", alpha=0.4, label="Ngưỡng 500 mm")
    plt.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    plt.xlim(0, 1300)
    plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "error_cdf_distribution.png")
    plt.close()

    # 3. Error Over Time
    plt.figure(figsize=(12, 5), dpi=300)
    for name, pos in converged_methods.items():
        err = np.linalg.norm(pos - gt_loop, axis=1)
        plt.plot(time_axis, err, label=name, color=colors.get(name, "blue"),
                 linestyle=linestyles.get(name, "-"), alpha=0.85, linewidth=1.8)

    plt.xlabel("Thời gian (giây)", fontsize=12, fontweight="bold")
    plt.ylabel("Sai số tức thời (mm)", fontsize=12, fontweight="bold")
    plt.title("Biến thiên Sai số Định vị theo Thời gian - Người Đi Bộ (h = 0, Không SF)", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    plt.ylim(0, 1500)
    plt.tight_layout()
    plt.savefig(output_dir / "error_over_time.png")
    plt.close()

    # 4. Tracking X(t) và Y(t)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=300, sharex=True)
    axes[0].plot(time_axis, gt_loop[:, 0], "k-", linewidth=3.0, label="Ground Truth X", zorder=3)
    for name, pos in converged_methods.items():
        axes[0].plot(time_axis, pos[:, 0], label=name, color=colors.get(name, "blue"),
                     linestyle=linestyles.get(name, "-"), alpha=0.8, linewidth=1.6)
    axes[0].set_ylabel("Tọa độ X (mm)", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", fontsize=8, framealpha=0.9)
    axes[0].set_title("Bám vết Tọa độ X(t) & Y(t) - Người Đi Bộ (h = 0, Không SF)", fontsize=12, fontweight="bold")

    axes[1].plot(time_axis, gt_loop[:, 1], "k-", linewidth=3.0, label="Ground Truth Y", zorder=3)
    for name, pos in converged_methods.items():
        axes[1].plot(time_axis, pos[:, 1], label=name, color=colors.get(name, "blue"),
                     linestyle=linestyles.get(name, "-"), alpha=0.8, linewidth=1.6)
    axes[1].set_ylabel("Tọa độ Y (mm)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Thời gian (giây)", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left", fontsize=8, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(output_dir / "tracking_xy_time.png")
    plt.close()

    # 5. Metrics Bar Chart (Cả Point-to-Point 2D và Contour Error)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    methods_list = list(converged_methods.keys())
    
    # 5A. 2D Trajectory Error
    maes_2d = [np.mean(np.linalg.norm(converged_methods[m] - gt_loop, axis=1)) for m in methods_list]
    rmses_2d = [np.sqrt(np.mean(np.linalg.norm(converged_methods[m] - gt_loop, axis=1)**2)) for m in methods_list]
    p90s_2d = [np.percentile(np.linalg.norm(converged_methods[m] - gt_loop, axis=1), 90) for m in methods_list]

    x = np.arange(len(methods_list))
    w = 0.25
    axes[0].bar(x - w, maes_2d, w, label="MAE", color="#2b5c8f", alpha=0.88)
    axes[0].bar(x, rmses_2d, w, label="RMSE", color="#d95f02", alpha=0.88)
    axes[0].bar(x + w, p90s_2d, w, label="P90", color="#7570b3", alpha=0.88)

    for i in range(len(methods_list)):
        axes[0].text(x[i] - w, maes_2d[i] + 8, f"{maes_2d[i]:.0f}", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(x[i], rmses_2d[i] + 8, f"{rmses_2d[i]:.0f}", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(x[i] + w, p90s_2d[i] + 8, f"{p90s_2d[i]:.0f}", ha="center", fontsize=8, fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace(" (", "\n(") for m in methods_list], fontsize=8)
    axes[0].set_ylabel("Sai số (mm)", fontsize=11, fontweight="bold")
    axes[0].set_title("(A) Sai số 2D Point-to-Point (mm)", fontsize=12, fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    axes[0].set_ylim(0, max(rmses_2d) * 1.3)

    # 5B. Contour Distance Error (Khoảng cách vuông góc tới chu vi)
    maes_c = [np.mean([dist_to_rect(p, P1, P2, P3, P4) for p in converged_methods[m]]) for m in methods_list]
    rmses_c = [np.sqrt(np.mean([dist_to_rect(p, P1, P2, P3, P4)**2 for p in converged_methods[m]])) for m in methods_list]
    p90s_c = [np.percentile([dist_to_rect(p, P1, P2, P3, P4) for p in converged_methods[m]], 90) for m in methods_list]

    axes[1].bar(x - w, maes_c, w, label="MAE", color="#1b9e77", alpha=0.88)
    axes[1].bar(x, rmses_c, w, label="RMSE", color="#e7298a", alpha=0.88)
    axes[1].bar(x + w, p90s_c, w, label="P90", color="#e6ab02", alpha=0.88)

    for i in range(len(methods_list)):
        axes[1].text(x[i] - w, maes_c[i] + 4, f"{maes_c[i]:.0f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(x[i], rmses_c[i] + 4, f"{rmses_c[i]:.0f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(x[i] + w, p90s_c[i] + 4, f"{p90s_c[i]:.0f}", ha="center", fontsize=8, fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace(" (", "\n(") for m in methods_list], fontsize=8)
    axes[1].set_ylabel("Sai số (mm)", fontsize=11, fontweight="bold")
    axes[1].set_title("(B) Sai số Hình học Contour tới Chu vi (mm)", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    axes[1].set_ylim(0, max(rmses_c) * 1.35)

    plt.suptitle("So sánh Hiệu năng Định vị - Người Đi Bộ (h = 0, Không có Odometry/Sensor Fusion)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_bar_chart.png")
    plt.close()


def main():
    print("=" * 82)
    print("   ĐÁNH GIÁ ĐỊNH VỊ TRÊN TẬP DỮ LIỆU NGƯỜI (Moving_Human_315G2.csv)")
    print("   Cấu hình: h = 0 mm, use_sf = False (Không dùng Sensor Fusion)")
    print("=" * 82)

    master_out = Path("result/Moving/Human_NoSF_Evaluation")
    if Path("../../result/Moving").exists():
        master_out = Path("../../result/Moving/Human_NoSF_Evaluation")
    elif Path("../result/Moving").exists():
        master_out = Path("../result/Moving/Human_NoSF_Evaluation")
    master_out.mkdir(parents=True, exist_ok=True)

    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, human_info = parse_setup_file(setup_path)

    print("\n[*] Tọa độ các Anchor (mm):")
    for k, v in anchors.items():
        print(f"    - {k}: X = {v[0]:.1f}, Y = {v[1]:.1f}")
    print(f"[*] Quỹ đạo Người: {human_info['dim_x']} x {human_info['dim_y']} mm, Start = {human_info['start']}, h = {human_info['h']} mm")

    # 1. Huấn luyện Multi-Task Tiny 1D-CNN (CC-EKF) và KalmanNet trên tập chuẩn
    print("\n[1/4] Huấn luyện các mô hình AI trên đoạn chuyển động chuẩn (315G2_forward_6163mm.csv)...")
    cycles_straight, anchor_keys = load_cycles_with_features(get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors, anchor_height=1200.0)
    X_tr_raw, y_tr_raw = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        split_data = np.load(split_path)
        scaler.fit(split_data["X_tr"])
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
    else:
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    ccekf_model = train_ccekf_model(X_tr, y_tr_raw, scaler)
    print(f"  -> Đã huấn luyện xong Multi-Task Tiny 1D-CNN ({ccekf_model.count_params():,} params).")

    # 2. Tải và xử lý tập dữ liệu Human
    print("\n[2/3] Nạp dữ liệu Người di chuyển (Moving_Human_315G2.csv) với h = 0 mm...")
    cycles_human, _ = load_cycles_with_features(get_path("Data/Moving_Human_315G2.csv"), anchors, anchor_height=0.0)
    print(f"  -> Tổng số chu kỳ đo đầy đủ 4 anchors: {len(cycles_human)} chu kỳ.")

    gt_human_all, loop_idx, edge_slices = build_human_ground_truth(cycles_human, human_info)
    gt_human = gt_human_all[loop_idx]

    t0_human = cycles_human[loop_idx[0]]["dt"]
    time_human = np.array([(cycles_human[k]["dt"] - t0_human).total_seconds() for k in loop_idx])

    # 3. Chạy các giải thuật định vị (TẤT CẢ ĐỀU use_sf = False)
    print("\n[3/3] Đang chạy các giải thuật định vị (Toàn bộ UWB thuần, KHÔNG DÙNG SF)...")
    lse_all = run_lse_tracking(cycles_human, anchor_keys, anchors)
    init_pos = lse_all[0]
    print(f"  - Điểm khởi tạo: X = {init_pos[0]:.1f}, Y = {init_pos[1]:.1f}")

    pos_lse     = lse_all[loop_idx]
    pos_base    = run_ccekf_tracking(cycles_human, anchor_keys, anchors, init_pos, model=None, scaler=None, use_sf=False, use_consensus=False)[loop_idx]
    pos_ekf_cv  = run_ekf_constant_velocity(cycles_human, anchor_keys, anchors, init_pos)[loop_idx]
    pos_nocons  = run_ccekf_tracking(cycles_human, anchor_keys, anchors, init_pos, model=ccekf_model, scaler=scaler, use_sf=False, use_consensus=False, prioritize_los=False)[loop_idx]
    pos_ccekf   = run_ccekf_tracking(cycles_human, anchor_keys, anchors, init_pos, model=ccekf_model, scaler=scaler, use_sf=False, use_consensus=True, prioritize_los=True)[loop_idx]

    methods = {
        "LSE (Trilateration)": pos_lse,
        "Baseline EKF (UWB only)": pos_base,
        "EKF-CV (Constant Velocity)": pos_ekf_cv,
        "CNN-EKF (Không Consensus)": pos_nocons,
        "CC-EKF (Đề xuất: Có Consensus)": pos_ccekf
    }

    # 4. Tính toán số liệu sai số
    print("\n[4/4] Đang tính toán các chỉ số sai số & xuất đồ thị...")
    P1, P2, P3, P4 = human_info["p1"], human_info["p2"], human_info["p3"], human_info["p4"]

    summary_records = []
    contour_records = []

    for name, pos in methods.items():
        # A. Point-to-Point 2D Euclidean Error
        err_2d = np.linalg.norm(pos - gt_human, axis=1)
        m_2d = calculate_metrics(err_2d)
        summary_records.append({"Method": name, **m_2d})

        # B. Contour Error (Khoảng cách vuông góc tới chu vi hình chữ nhật)
        err_contour = np.array([dist_to_rect(p, P1, P2, P3, P4) for p in pos])
        m_contour = calculate_metrics(err_contour)
        contour_records.append({"Method": name, **m_contour})

    df_2d = pd.DataFrame(summary_records)
    df_contour = pd.DataFrame(contour_records)

    df_2d.to_csv(master_out / "metrics_summary.csv", index=False)
    df_contour.to_csv(master_out / "contour_metrics_summary.csv", index=False)

    # Xuất quỹ đạo tọa độ chi tiết
    traj_dict = {
        "time_sec": time_human,
        "GT_X": gt_human[:, 0],
        "GT_Y": gt_human[:, 1],
    }
    for name, pos in methods.items():
        clean_name = name.split(" (")[0].replace("-", "_")
        traj_dict[f"{clean_name}_X"] = pos[:, 0]
        traj_dict[f"{clean_name}_Y"] = pos[:, 1]
    pd.DataFrame(traj_dict).to_csv(master_out / "trajectory_estimates.csv", index=False)

    # Xuất toàn bộ 5 hình ảnh chất lượng cao
    plot_all_figures(master_out, human_info, anchors, time_human, gt_human, methods)

    print("\n" + "=" * 82)
    print("BẢNG TỔNG HỢP SAI SỐ 2D TRAJECTORY (POINT-TO-POINT) - DỮ LIỆU NGƯỜI (h = 0, NO SF):")
    print(df_2d.to_string(index=False))
    print("=" * 82)

    print("\n" + "=" * 82)
    print("BẢNG TỔNG HỢP SAI SỐ CONTOUR (KHOẢNG CÁCH TỚI CHU VI) - DỮ LIỆU NGƯỜI (h = 0, NO SF):")
    print(df_contour.to_string(index=False))
    print("=" * 82)

    # Đánh giá riêng từng cạnh
    print("\n" + "=" * 82)
    print("CHI TIẾT SAI SỐ TỪNG CẠNH CHO PHƯƠNG PHÁP ĐỀ XUẤT CC-EKF:")
    edge_rows = []
    for edge_name, r_slice in edge_slices.items():
        sub_idx = np.array(list(r_slice))
        err_sub = np.linalg.norm(methods["CC-EKF (Đề xuất: Có Consensus)"][sub_idx] - gt_human_all[sub_idx], axis=1)
        m_sub = calculate_metrics(err_sub)
        edge_rows.append({"Cạnh": edge_name, **m_sub})
    df_edges = pd.DataFrame(edge_rows)
    print(df_edges.to_string(index=False))
    df_edges.to_csv(master_out / "ccekf_per_edge_metrics.csv", index=False)
    print("=" * 82)

    print(f"\n[HOÀN TẤT] Toàn bộ kết quả đã được lưu tại:\n  -> {master_out.resolve()}")


if __name__ == "__main__":
    main()
