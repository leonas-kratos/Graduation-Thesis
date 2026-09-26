#!/usr/bin/env python3
"""
exp_spag_ekf_correction.py
==========================
Thử nghiệm kết hợp SPaG và Sensor Fusion (SF: Odometry + IMU) với EKF:
  1. Huấn luyện mô hình hiệu chỉnh sai số cự ly (SPaG-Regressor) trên đoạn đi thẳng
     (Data/Moving/315G2_forward_6163mm.csv) với Ground Truth đã biết.
  2. Tích hợp Sensor Fusion (vận tốc bánh xe robot_V + góc la bàn robot_deg) vào pha Prediction.
  3. Tích hợp cự ly UWB đã hiệu chỉnh từ SPaG vào pha Update của EKF.
  4. Kiểm chứng hiệu năng trên 2 quỹ đạo khép kín:
     - Kịch bản 1: Hình vuông (Data/Moving/Square_315G2_2400x3618mm.csv)
     - Kịch bản 2: Hình chữ nhật (Data/Moving/Rectangle_315G2_8294x3609.csv)
  5. So sánh 3 cấu hình:
     - Baseline EKF (UWB thuần túy)
     - EKF + SF (UWB + Odometry/IMU)
     - Đề xuất: SPaG-SF-EKF (Full Fusion)
"""

import argparse
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.optimize import least_squares

# Thiết lập seed cố định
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
    rectangle_info = {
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
    return anchors, straight_info, square_info, rectangle_info


def load_cycles_with_features(csv_path: Path, anchors: dict, anchor_height: float = 1200.0):
    """Đọc dữ liệu CSV và lưu kèm đầy đủ 57 đặc trưng CIR + PHY cho từng anchor trong từng chu kỳ."""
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
    """Trích xuất cặp (X, y_bias) từ đoạn chạy thẳng 315G2_forward_6163mm.csv."""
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
    aid_list = []

    for i, k in enumerate(straight_idx):
        pos_gt = np.array([gt_x[i], gt_y[i]])
        for aid in anchor_keys:
            pa = anchors[aid]
            dist_gt_2d = np.linalg.norm(pos_gt - pa)
            r2d_meas = cycles[k]["ranges_2d"][aid]
            err = r2d_meas - dist_gt_2d

            X_list.append(cycles[k]["features"][aid])
            y_error_list.append(err)
            aid_list.append(aid)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_error_list, dtype=np.float32)
    print(f"[*] Tập huấn luyện thu thập được {len(X)} mẫu (722 chu kỳ x 4 anchors)")
    print(f"[*] Sai số cự ly đo 2D trung bình trước hiệu chỉnh (Mean Bias): {np.mean(y):+.2f} mm (MAE={np.mean(np.abs(y)):.2f} mm, Std={np.std(y):.2f} mm)")
    return X, y, aid_list


class PCAGate(tf.keras.layers.Layer):
    """Cổng SPaG-Net có khả năng học độ thưa trên các thành phần PCA."""
    def __init__(self, n, n_trainable=None, l1=0.0, **kw):
        super().__init__(**kw)
        self.n = n
        self.n_trainable = n if n_trainable is None else n_trainable
        self.l1 = l1

    def build(self, _):
        self.g = self.add_weight(shape=(self.n_trainable,), initializer="ones", trainable=True, name="gate")

    def gate_full(self):
        if self.n_trainable == self.n:
            return self.g
        return tf.concat([self.g, tf.ones([self.n - self.n_trainable])], axis=0)

    def call(self, x, training=None):
        if training and self.l1 > 0:
            self.add_loss(self.l1 * tf.reduce_sum(tf.abs(self.g)))
        return x * self.gate_full()


def train_spag_regressor(X_train, y_train, p_matrix):
    """Huấn luyện mạng SPaG Regressor để ước lượng sai số cự ly."""
    inp = tf.keras.Input(shape=(N_IN,), name="cir_phy_raw")

    W = np.zeros((N_IN, N_IN), dtype=np.float32)
    W[:N_CIR, :N_CIR] = p_matrix
    W[N_CIR:, N_CIR:] = np.eye(N_PHY)

    pl = tf.keras.layers.Dense(N_IN, use_bias=False, trainable=False, name="pca_proj")(inp)
    gated = PCAGate(N_IN, n_trainable=N_CIR, l1=1e-3, name="pca_gate")(pl)

    x = tf.keras.layers.Dense(64, name="dense_1")(gated)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Dense(64, name="dense_2")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    x = tf.keras.layers.Dense(32, name="dense_3")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)

    out = tf.keras.layers.Dense(1, activation="linear", name="bias_correction")(x)

    model = tf.keras.Model(inp, out, name="SPaG_Error_Regressor")
    model.get_layer("pca_proj").set_weights([W])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3), loss="huber", metrics=["mae"])

    model.fit(
        X_train, y_train,
        epochs=120,
        batch_size=64,
        validation_split=0.2,
        verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)]
    )
    return model


def run_fusion_ekf(cycles, anchor_keys, anchors, lse_positions, correction_model=None, scaler=None, use_sf=True, sigma_range=120.0, sigma_odom=80.0):
    """
    Bộ lọc Kalman mở rộng EKF hỗ trợ cả Sensor Fusion (Odometry+IMU) và SPaG hiệu chỉnh cự ly.
    """
    N = len(cycles)
    M = len(anchor_keys)
    ekf_positions = []
    x0, y0 = lse_positions[0]
    state = np.array([x0, y0], dtype=float)
    P = np.diag([200.0**2, 200.0**2])

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5: dt = 0.05
        else:
            dt = 0.05

        # Pha Prediction (Sensor Fusion)
        if use_sf and pd.notnull(cycles[k]["robot_V"]) and pd.notnull(cycles[k]["robot_deg"]):
            v = float(cycles[k]["robot_V"])
            deg = float(cycles[k]["robot_deg"])
            theta_rad = -np.radians(deg) # Chuẩn hóa góc quay sang hệ trục thế giới
            dx = v * np.cos(theta_rad) * dt
            dy = v * np.sin(theta_rad) * dt
            state = state + np.array([dx, dy])
            Q = np.diag([(sigma_odom * dt)**2 + (0.05 * v * dt)**2, (sigma_odom * dt)**2 + (0.05 * v * dt)**2])
            P = P + Q
        else:
            Q = np.diag([100.0**2, 100.0**2])
            P = P + Q

        # Pha Update (UWB Measurements)
        z_raw = np.array([cycles[k]["ranges_2d"][aid] for aid in anchor_keys])
        if correction_model is not None and scaler is not None:
            feat_batch = np.array([cycles[k]["features"][aid] for aid in anchor_keys])
            feat_norm = scaler.transform(feat_batch)
            pred_bias = correction_model.predict(feat_norm, verbose=0).flatten()
            z = z_raw - pred_bias
            R_dyn = np.diag([(sigma_range + 0.2 * np.abs(b))**2 for b in pred_bias])
        else:
            z = z_raw
            R_dyn = np.eye(M) * (sigma_range**2)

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

        y_innov = z - h
        S = H_jac @ P @ H_jac.T + R_dyn
        K = P @ H_jac.T @ np.linalg.inv(S)
        state = state + K @ y_innov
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


def evaluate_trajectory_metrics(cycles, pos_estimates, loop_info):
    """Tính các chỉ số sai số 2D quỹ đạo khép kín."""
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

    gt_trajectory = gt[loop_idx]
    pos_loop = pos_estimates[loop_idx]
    err_2d = np.linalg.norm(pos_loop - gt_trajectory, axis=1)

    return {
        "MAE_mm": float(np.mean(err_2d)),
        "RMSE_mm": float(np.sqrt(np.mean(err_2d**2))),
        "Std_mm": float(np.std(err_2d, ddof=1)),
        "Max_mm": float(np.max(err_2d)),
        "P90_mm": float(np.percentile(err_2d, 90)),
        "Median_mm": float(np.median(err_2d))
    }


def main():
    print("=" * 82)
    print("   THỬ NGHIỆM ĐÁNH GIÁ SENSOR FUSION (SF) VÀ SPaG VỚI BỘ LỌC EKF ĐỊNH VỊ")
    print("=" * 82)

    setup_path = Path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # 1. Thu thập dữ liệu huấn luyện từ đoạn chạy thẳng
    print("\n[BƯỚC 1] Trích xuất dữ liệu huấn luyện từ đoạn thẳng: 315G2_forward_6163mm.csv")
    cycles_straight, anchor_keys = load_cycles_with_features(Path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_train_raw, y_train, _ = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)

    pca = PCA(n_components=N_CIR, random_state=SEED)
    pca.fit(X_train[:, :N_CIR])
    P_matrix = pca.components_.T.astype(np.float32)

    # 2. Huấn luyện mô hình SPaG Regressor
    print("\n[BƯỚC 2] Huấn luyện SPaG Error Regressor (ước lượng bias từ CIR + PHY)...")
    spag_model = train_spag_regressor(X_train, y_train, P_matrix)

    y_pred = spag_model.predict(X_train, verbose=0).flatten()
    res_err = y_train - y_pred
    print(f"  -> Sai số sau khi SPaG bù trừ: Mean={np.mean(res_err):+.2f} mm | MAE={np.mean(np.abs(res_err)):.2f} mm | RMSE={np.sqrt(np.mean(res_err**2)):.2f} mm")
    print(f"  -> Độ cải thiện MAE cự ly: {np.mean(np.abs(y_train)):.2f} mm -> {np.mean(np.abs(res_err)):.2f} mm (giảm {100*(1 - np.mean(np.abs(res_err))/np.mean(np.abs(y_train))):.1f}%)")

    # 3. Đánh giá Quỹ đạo 1: Hình vuông 2400 x 3618 mm
    print("\n" + "=" * 82)
    print("[BƯỚC 3] Đánh giá trên Quỹ đạo 1: Hình vuông 2400 x 3618 mm")
    print("=" * 82)
    cycles_sq, _ = load_cycles_with_features(Path("Data/Moving/Square_315G2_2400x3618mm.csv"), anchors)
    lse_sq = run_lse_tracking(cycles_sq, anchor_keys, anchors)

    pos_base_sq = run_fusion_ekf(cycles_sq, anchor_keys, anchors, lse_sq, correction_model=None, use_sf=False)
    pos_sf_sq = run_fusion_ekf(cycles_sq, anchor_keys, anchors, lse_sq, correction_model=None, use_sf=True)
    pos_prop_sq = run_fusion_ekf(cycles_sq, anchor_keys, anchors, lse_sq, correction_model=spag_model, scaler=scaler, use_sf=True)

    m_base_sq = evaluate_trajectory_metrics(cycles_sq, pos_base_sq, square_info)
    m_sf_sq = evaluate_trajectory_metrics(cycles_sq, pos_sf_sq, square_info)
    m_prop_sq = evaluate_trajectory_metrics(cycles_sq, pos_prop_sq, square_info)

    print(f"  [Square 2400x3618mm]")
    print(f"    1. Baseline EKF (UWB only)    : MAE={m_base_sq['MAE_mm']:6.2f} mm | RMSE={m_base_sq['RMSE_mm']:6.2f} mm | Max={m_base_sq['Max_mm']:6.2f} mm")
    print(f"    2. EKF + SF (UWB + Odom/IMU)  : MAE={m_sf_sq['MAE_mm']:6.2f} mm | RMSE={m_sf_sq['RMSE_mm']:6.2f} mm | Max={m_sf_sq['Max_mm']:6.2f} mm")
    print(f"    3. Đề xuất: SPaG-SF-EKF       : MAE={m_prop_sq['MAE_mm']:6.2f} mm | RMSE={m_prop_sq['RMSE_mm']:6.2f} mm | Max={m_prop_sq['Max_mm']:6.2f} mm")
    red_mae_sq = (m_base_sq['MAE_mm'] - m_prop_sq['MAE_mm']) / m_base_sq['MAE_mm'] * 100
    red_rmse_sq = (m_base_sq['RMSE_mm'] - m_prop_sq['RMSE_mm']) / m_base_sq['RMSE_mm'] * 100
    print(f"    -> MỨC GIẢM SAI SỐ TOÀN DIỆN  : MAE giảm {red_mae_sq:+.2f}% | RMSE giảm {red_rmse_sq:+.2f}%")

    # 4. Đánh giá Quỹ đạo 2: Hình chữ nhật 8294 x 3609 mm
    print("\n" + "=" * 82)
    print("[BƯỚC 4] Đánh giá trên Quỹ đạo 2: Hình chữ nhật 8294 x 3609 mm")
    print("=" * 82)
    cycles_rect, _ = load_cycles_with_features(Path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    lse_rect = run_lse_tracking(cycles_rect, anchor_keys, anchors)

    pos_base_rect = run_fusion_ekf(cycles_rect, anchor_keys, anchors, lse_rect, correction_model=None, use_sf=False)
    pos_sf_rect = run_fusion_ekf(cycles_rect, anchor_keys, anchors, lse_rect, correction_model=None, use_sf=True)
    pos_prop_rect = run_fusion_ekf(cycles_rect, anchor_keys, anchors, lse_rect, correction_model=spag_model, scaler=scaler, use_sf=True)

    m_base_rect = evaluate_trajectory_metrics(cycles_rect, pos_base_rect, rect_info)
    m_sf_rect = evaluate_trajectory_metrics(cycles_rect, pos_sf_rect, rect_info)
    m_prop_rect = evaluate_trajectory_metrics(cycles_rect, pos_prop_rect, rect_info)

    print(f"  [Rectangle 8294x3609mm]")
    print(f"    1. Baseline EKF (UWB only)    : MAE={m_base_rect['MAE_mm']:6.2f} mm | RMSE={m_base_rect['RMSE_mm']:6.2f} mm | Max={m_base_rect['Max_mm']:6.2f} mm")
    print(f"    2. EKF + SF (UWB + Odom/IMU)  : MAE={m_sf_rect['MAE_mm']:6.2f} mm | RMSE={m_sf_rect['RMSE_mm']:6.2f} mm | Max={m_sf_rect['Max_mm']:6.2f} mm")
    print(f"    3. Đề xuất: SPaG-SF-EKF       : MAE={m_prop_rect['MAE_mm']:6.2f} mm | RMSE={m_prop_rect['RMSE_mm']:6.2f} mm | Max={m_prop_rect['Max_mm']:6.2f} mm")
    red_mae_rect = (m_base_rect['MAE_mm'] - m_prop_rect['MAE_mm']) / m_base_rect['MAE_mm'] * 100
    red_rmse_rect = (m_base_rect['RMSE_mm'] - m_prop_rect['RMSE_mm']) / m_base_rect['RMSE_mm'] * 100
    print(f"    -> MỨC GIẢM SAI SỐ TOÀN DIỆN  : MAE giảm {red_mae_rect:+.2f}% | RMSE giảm {red_rmse_rect:+.2f}%")

    # Lưu bảng so sánh gọn
    records = [
        {"Dataset": "Square 2400x3618mm", "Method": "1. Baseline EKF (UWB only)", "MAE_mm": m_base_sq["MAE_mm"], "RMSE_mm": m_base_sq["RMSE_mm"], "Max_mm": m_base_sq["Max_mm"], "P90_mm": m_base_sq["P90_mm"], "RMSE_Reduction_%": 0.0},
        {"Dataset": "Square 2400x3618mm", "Method": "2. EKF + SF (UWB + Odom/IMU)", "MAE_mm": m_sf_sq["MAE_mm"], "RMSE_mm": m_sf_sq["RMSE_mm"], "Max_mm": m_sf_sq["Max_mm"], "P90_mm": m_sf_sq["P90_mm"], "RMSE_Reduction_%": (m_base_sq['RMSE_mm'] - m_sf_sq['RMSE_mm'])/m_base_sq['RMSE_mm']*100},
        {"Dataset": "Square 2400x3618mm", "Method": "3. Đề xuất: SPaG-SF-EKF (Full Fusion)", "MAE_mm": m_prop_sq["MAE_mm"], "RMSE_mm": m_prop_sq["RMSE_mm"], "Max_mm": m_prop_sq["Max_mm"], "P90_mm": m_prop_sq["P90_mm"], "RMSE_Reduction_%": red_rmse_sq},

        {"Dataset": "Rectangle 8294x3609mm", "Method": "1. Baseline EKF (UWB only)", "MAE_mm": m_base_rect["MAE_mm"], "RMSE_mm": m_base_rect["RMSE_mm"], "Max_mm": m_base_rect["Max_mm"], "P90_mm": m_base_rect["P90_mm"], "RMSE_Reduction_%": 0.0},
        {"Dataset": "Rectangle 8294x3609mm", "Method": "2. EKF + SF (UWB + Odom/IMU)", "MAE_mm": m_sf_rect["MAE_mm"], "RMSE_mm": m_sf_rect["RMSE_mm"], "Max_mm": m_sf_rect["Max_mm"], "P90_mm": m_sf_rect["P90_mm"], "RMSE_Reduction_%": (m_base_rect['RMSE_mm'] - m_sf_rect['RMSE_mm'])/m_base_rect['RMSE_mm']*100},
        {"Dataset": "Rectangle 8294x3609mm", "Method": "3. Đề xuất: SPaG-SF-EKF (Full Fusion)", "MAE_mm": m_prop_rect["MAE_mm"], "RMSE_mm": m_prop_rect["RMSE_mm"], "Max_mm": m_prop_rect["Max_mm"], "P90_mm": m_prop_rect["P90_mm"], "RMSE_Reduction_%": red_rmse_rect},
    ]
    df_out = pd.DataFrame(records)
    out_csv = Path("result/Moving/spag_ekf_sf_comparison.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"\n[+] Đã cập nhật file kết quả CSV chuẩn: {out_csv}")


if __name__ == "__main__":
    main()
