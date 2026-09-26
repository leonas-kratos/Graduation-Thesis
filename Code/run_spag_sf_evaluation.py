#!/usr/bin/env python3
"""
run_spag_sf_evaluation.py
=========================
Chương trình hoàn chỉnh:
  1. Huấn luyện mô hình SPaG Regressor trên đoạn đường thẳng (315G2_forward_6163mm.csv)
  2. Thực hiện định vị 2D và Sensor Fusion trên 2 quỹ đạo khép kín:
     - Square 2400 x 3618 mm
     - Rectangle 8294 x 3609 mm
  3. So sánh 3 cấu hình:
     - Baseline EKF (UWB only)
     - EKF + SF (UWB + Odometry/IMU)
     - SPaG-SF-EKF (Full Fusion: SPaG bias correction + Odometry/IMU)
  4. Xuất toàn bộ biểu đồ chất lượng cao (300 DPI) và dữ liệu CSV vào MỘT THƯ MỤC DUY NHẤT:
     result/Moving/SPaG_SF_Fusion/
       ├── Square/
       │   ├── trajectory_2d_comparison.png
       │   ├── error_cdf_distribution.png
       │   ├── error_over_time.png
       │   ├── tracking_xy_time.png
       │   ├── metrics_bar_chart.png
       │   ├── trajectory_estimates.csv
       │   └── metrics_summary.csv
       ├── Rectangle/
       │   ├── (tương tự)
       └── spag_sf_ekf_overall_summary.csv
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
from sklearn.decomposition import PCA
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
N_IN = len(FEATURE_COLS)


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

    X_list, y_error_list = [], []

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


class PCAGate(tf.keras.layers.Layer):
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


def run_fusion_ekf(cycles, anchor_keys, anchors, init_pos, correction_model=None, scaler=None, use_sf=True, sigma_range=120.0, sigma_odom=80.0):
    N = len(cycles)
    M = len(anchor_keys)
    ekf_positions = []
    state = init_pos.copy()
    P = np.diag([200.0**2, 200.0**2])

    for k in range(N):
        if k > 0:
            dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
            if dt <= 0.0 or dt > 0.5: dt = 0.05
        else:
            dt = 0.05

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


def plot_all_evaluation_figures(output_dir, loop_name, loop_info, anchors, time_axis, gt_loop, pos_base, pos_sf, pos_knet, pos_prop):
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]

    err_base = np.linalg.norm(pos_base - gt_loop, axis=1)
    err_sf = np.linalg.norm(pos_sf - gt_loop, axis=1)
    err_knet = np.linalg.norm(pos_knet - gt_loop, axis=1)
    err_prop = np.linalg.norm(pos_prop - gt_loop, axis=1)

    # 1. Trajectory 2D Comparison
    plt.figure(figsize=(11, 7), dpi=300)
    plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0], "k--", alpha=0.3, label="Phòng 315-G2 (10.2m x 5.9m)")

    for aid, pos in anchors.items():
        plt.scatter(pos[0], pos[1], marker="^", s=180, c="red", edgecolors="black", zorder=5)
        plt.text(pos[0] + 100, pos[1] + 100, f"{aid.upper()}", fontsize=9, weight="bold", color="darkred")

    rect_x = [P1[0], P2[0], P3[0], P4[0], P1[0]]
    rect_y = [P1[1], P2[1], P3[1], P4[1], P1[1]]
    plt.plot(rect_x, rect_y, "k-", linewidth=3.2, label=f"Ground Truth ({int(loop_info['dim_x'])}x{int(loop_info['dim_y'])} mm)", zorder=4)

    plt.plot(pos_base[:, 0], pos_base[:, 1], color="#e74c3c", linestyle="--", alpha=0.6, linewidth=1.6, label="1. Baseline EKF (UWB only)")
    plt.plot(pos_sf[:, 0], pos_sf[:, 1], color="#3498db", linestyle="-.", alpha=0.7, linewidth=1.8, label="2. EKF + SF (UWB + Odom/IMU)")
    plt.plot(pos_knet[:, 0], pos_knet[:, 1], color="#9b59b6", linestyle=":", alpha=0.85, linewidth=2.0, label="3. KalmanNet (IEEE TSP 2022)")
    plt.plot(pos_prop[:, 0], pos_prop[:, 1], color="#27ae60", linestyle="-", linewidth=2.5, label="4. Đề xuất: SPaG-SF-EKF (Full Fusion)")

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
        ("1. Baseline EKF (UWB only)", err_base, "#e74c3c", "--"),
        ("2. EKF + SF (UWB + Odom/IMU)", err_sf, "#3498db", "-."),
        ("3. KalmanNet (IEEE TSP 2022)", err_knet, "#9b59b6", ":"),
        ("4. Đề xuất: SPaG-SF-EKF", err_prop, "#27ae60", "-")
    ]:
        s_err = np.sort(err)
        cdf = np.arange(1, len(s_err) + 1) / len(s_err)
        rmse_val = np.sqrt(np.mean(err**2))
        med_val = np.median(err)
        plt.plot(s_err, cdf, label=f"{name} (Trung vị: {med_val:.1f}mm, RMSE: {rmse_val:.1f}mm)", color=col, linestyle=ls, linewidth=2.2)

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
    plt.plot(time_axis, err_base, color="#e74c3c", linestyle="--", alpha=0.6, label="1. Baseline EKF (UWB only)")
    plt.plot(time_axis, err_sf, color="#3498db", linestyle="-.", alpha=0.7, label="2. EKF + SF (UWB + Odom/IMU)")
    plt.plot(time_axis, err_knet, color="#9b59b6", linestyle=":", alpha=0.8, linewidth=1.8, label="3. KalmanNet (IEEE TSP 2022)")
    plt.plot(time_axis, err_prop, color="#27ae60", linewidth=2.0, label="4. Đề xuất: SPaG-SF-EKF")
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
    ax1.plot(time_axis, pos_base[:, 0], color="#e74c3c", linestyle="--", alpha=0.6, label="Baseline EKF")
    ax1.plot(time_axis, pos_sf[:, 0], color="#3498db", linestyle="-.", alpha=0.7, label="EKF + SF")
    ax1.plot(time_axis, pos_knet[:, 0], color="#9b59b6", linestyle=":", alpha=0.8, label="KalmanNet")
    ax1.plot(time_axis, pos_prop[:, 0], color="#27ae60", linewidth=2.0, label="SPaG-SF-EKF")
    ax1.set_ylabel("Tọa độ X (mm)", fontsize=11)
    ax1.set_title(f"Bám quỹ đạo theo thời gian X(t) và Y(t) ({loop_name})", fontsize=13, weight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left")

    ax2.plot(time_axis, gt_loop[:, 1], "k-", linewidth=2.5, label="Ground Truth Y(t)")
    ax2.plot(time_axis, pos_base[:, 1], color="#e74c3c", linestyle="--", alpha=0.6, label="Baseline EKF")
    ax2.plot(time_axis, pos_sf[:, 1], color="#3498db", linestyle="-.", alpha=0.7, label="EKF + SF")
    ax2.plot(time_axis, pos_knet[:, 1], color="#9b59b6", linestyle=":", alpha=0.8, label="KalmanNet")
    ax2.plot(time_axis, pos_prop[:, 1], color="#27ae60", linewidth=2.0, label="SPaG-SF-EKF")
    ax2.set_xlabel("Thời gian (giây)", fontsize=11)
    ax2.set_ylabel("Tọa độ Y (mm)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "tracking_xy_time.png", dpi=300)
    plt.close()

    # 5. Metrics Bar Chart
    plt.figure(figsize=(10, 5.5), dpi=300)
    labels = ["Baseline EKF", "EKF + SF", "KalmanNet", "SPaG-SF-EKF"]
    mae_vals = [np.mean(err_base), np.mean(err_sf), np.mean(err_knet), np.mean(err_prop)]
    rmse_vals = [np.sqrt(np.mean(err_base**2)), np.sqrt(np.mean(err_sf**2)), np.sqrt(np.mean(err_knet**2)), np.sqrt(np.mean(err_prop**2))]

    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width/2, mae_vals, width, label="MAE (mm)", color="#3498db", edgecolor="black")
    plt.bar(x + width/2, rmse_vals, width, label="RMSE (mm)", color="#e74c3c", edgecolor="black")
    plt.ylabel("Sai số 2D (mm)", fontsize=11)
    plt.title(f"So sánh định lượng MAE và RMSE ({loop_name})", fontsize=13, weight="bold", pad=12)
    plt.xticks(x, labels, fontsize=11, weight="bold")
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
        "SPaG_SF_X": pos_prop[:, 0], "SPaG_SF_Y": pos_prop[:, 1], "SPaG_SF_Err": err_prop
    })
    est_df.to_csv(output_dir / "trajectory_estimates.csv", index=False)

    summary_records = [
        {"Method": "Baseline EKF", "MAE_mm": np.mean(err_base), "RMSE_mm": np.sqrt(np.mean(err_base**2)), "Max_mm": np.max(err_base), "P90_mm": np.percentile(err_base, 90), "Median_mm": np.median(err_base)},
        {"Method": "EKF + SF", "MAE_mm": np.mean(err_sf), "RMSE_mm": np.sqrt(np.mean(err_sf**2)), "Max_mm": np.max(err_sf), "P90_mm": np.percentile(err_sf, 90), "Median_mm": np.median(err_sf)},
        {"Method": "KalmanNet (IEEE TSP 2022)", "MAE_mm": np.mean(err_knet), "RMSE_mm": np.sqrt(np.mean(err_knet**2)), "Max_mm": np.max(err_knet), "P90_mm": np.percentile(err_knet, 90), "Median_mm": np.median(err_knet)},
        {"Method": "SPaG-SF-EKF", "MAE_mm": np.mean(err_prop), "RMSE_mm": np.sqrt(np.mean(err_prop**2)), "Max_mm": np.max(err_prop), "P90_mm": np.percentile(err_prop, 90), "Median_mm": np.median(err_prop)}
    ]
    pd.DataFrame(summary_records).to_csv(output_dir / "metrics_summary.csv", index=False)
    print(f"  [+] Đã xuất đầy đủ 5 đồ thị và 2 file CSV vào: {output_dir}")


def main():
    print("=" * 82)
    print("   XUẤT ĐỒ THỊ CDF, QUỸ ĐẠO & BẢNG SỐ LIỆU CHO HỆ THỐNG SPaG-SF-EKF")
    print("=" * 82)

    master_out = Path("result/Moving/SPaG_SF_Fusion")
    master_out.mkdir(parents=True, exist_ok=True)

    setup_path = Path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # 1. Huấn luyện SPaG trên đoạn thẳng
    print("\n[1/3] Đang nạp dữ liệu đoạn thẳng và huấn luyện SPaG Regressor...")
    cycles_straight, anchor_keys = load_cycles_with_features(Path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_raw, y_tr_raw = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    pca = PCA(n_components=N_CIR, random_state=SEED)
    pca.fit(X_tr[:, :N_CIR])
    P_matrix = pca.components_.T.astype(np.float32)

    spag_model = train_spag_regressor(X_tr, y_tr_raw, P_matrix)
    print("  -> Đã huấn luyện xong mô hình SPaG Regressor.")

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

    init_pos_sq = gt_sq[0]
    pos_base_sq = run_fusion_ekf(cycles_sq, anchor_keys, anchors, init_pos_sq, correction_model=None, use_sf=False)[loop_sq_idx]
    pos_sf_sq = run_fusion_ekf(cycles_sq, anchor_keys, anchors, init_pos_sq, correction_model=None, use_sf=True)[loop_sq_idx]
    pos_knet_sq = run_kalmannet_trajectory(knet_model, cycles_sq, anchor_keys, anchors, init_pos_sq)[loop_sq_idx]
    pos_prop_sq = run_fusion_ekf(cycles_sq, anchor_keys, anchors, init_pos_sq, correction_model=spag_model, scaler=scaler, use_sf=True)[loop_sq_idx]

    dir_sq = master_out / "Square"
    plot_all_evaluation_figures(dir_sq, "Square 2400x3618mm", square_info, anchors, time_sq, gt_sq, pos_base_sq, pos_sf_sq, pos_knet_sq, pos_prop_sq)

    # 4. Xử lý Rectangle
    print("\n[4/4] Đang xử lý Quỹ đạo Hình chữ nhật (Rectangle 8294x3609 mm)...")
    cycles_rect, _ = load_cycles_with_features(Path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors)
    gt_rect_all, loop_rect_idx = build_loop_ground_truth(cycles_rect, rect_info)
    gt_rect = gt_rect_all[loop_rect_idx]

    t0_rect = cycles_rect[loop_rect_idx[0]]["dt"]
    time_rect = np.array([(cycles_rect[k]["dt"] - t0_rect).total_seconds() for k in loop_rect_idx])

    init_pos_rect = gt_rect[0]
    pos_base_rect = run_fusion_ekf(cycles_rect, anchor_keys, anchors, init_pos_rect, correction_model=None, use_sf=False)[loop_rect_idx]
    pos_sf_rect = run_fusion_ekf(cycles_rect, anchor_keys, anchors, init_pos_rect, correction_model=None, use_sf=True)[loop_rect_idx]
    pos_knet_rect = run_kalmannet_trajectory(knet_model, cycles_rect, anchor_keys, anchors, init_pos_rect)[loop_rect_idx]
    pos_prop_rect = run_fusion_ekf(cycles_rect, anchor_keys, anchors, init_pos_rect, correction_model=spag_model, scaler=scaler, use_sf=True)[loop_rect_idx]

    dir_rect = master_out / "Rectangle"
    plot_all_evaluation_figures(dir_rect, "Rectangle 8294x3609mm", rect_info, anchors, time_rect, gt_rect, pos_base_rect, pos_sf_rect, pos_knet_rect, pos_prop_rect)

    # Tạo bảng tổng kết chung
    err_base_sq = np.linalg.norm(pos_base_sq - gt_sq, axis=1)
    err_sf_sq = np.linalg.norm(pos_sf_sq - gt_sq, axis=1)
    err_knet_sq = np.linalg.norm(pos_knet_sq - gt_sq, axis=1)
    err_prop_sq = np.linalg.norm(pos_prop_sq - gt_sq, axis=1)

    err_base_rect = np.linalg.norm(pos_base_rect - gt_rect, axis=1)
    err_sf_rect = np.linalg.norm(pos_sf_rect - gt_rect, axis=1)
    err_knet_rect = np.linalg.norm(pos_knet_rect - gt_rect, axis=1)
    err_prop_rect = np.linalg.norm(pos_prop_rect - gt_rect, axis=1)

    rmse_base_sq = np.sqrt(np.mean(err_base_sq**2))
    rmse_base_rect = np.sqrt(np.mean(err_base_rect**2))

    overall_df = pd.DataFrame([
        {"Quỹ đạo": "Square 2400x3618mm", "Phương pháp": "1. Baseline EKF", "MAE (mm)": np.mean(err_base_sq), "RMSE (mm)": rmse_base_sq, "Max (mm)": np.max(err_base_sq), "Mức giảm RMSE": "0.0%"},
        {"Quỹ đạo": "Square 2400x3618mm", "Phương pháp": "2. EKF + SF", "MAE (mm)": np.mean(err_sf_sq), "RMSE (mm)": np.sqrt(np.mean(err_sf_sq**2)), "Max (mm)": np.max(err_sf_sq), "Mức giảm RMSE": f"{(rmse_base_sq - np.sqrt(np.mean(err_sf_sq**2))) / rmse_base_sq * 100:.2f}%"},
        {"Quỹ đạo": "Square 2400x3618mm", "Phương pháp": "3. KalmanNet (IEEE TSP 2022)", "MAE (mm)": np.mean(err_knet_sq), "RMSE (mm)": np.sqrt(np.mean(err_knet_sq**2)), "Max (mm)": np.max(err_knet_sq), "Mức giảm RMSE": f"{(rmse_base_sq - np.sqrt(np.mean(err_knet_sq**2))) / rmse_base_sq * 100:.2f}%"},
        {"Quỹ đạo": "Square 2400x3618mm", "Phương pháp": "4. SPaG-SF-EKF", "MAE (mm)": np.mean(err_prop_sq), "RMSE (mm)": np.sqrt(np.mean(err_prop_sq**2)), "Max (mm)": np.max(err_prop_sq), "Mức giảm RMSE": f"{(rmse_base_sq - np.sqrt(np.mean(err_prop_sq**2))) / rmse_base_sq * 100:.2f}%"},

        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "1. Baseline EKF", "MAE (mm)": np.mean(err_base_rect), "RMSE (mm)": rmse_base_rect, "Max (mm)": np.max(err_base_rect), "Mức giảm RMSE": "0.0%"},
        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "2. EKF + SF", "MAE (mm)": np.mean(err_sf_rect), "RMSE (mm)": np.sqrt(np.mean(err_sf_rect**2)), "Max (mm)": np.max(err_sf_rect), "Mức giảm RMSE": f"{(rmse_base_rect - np.sqrt(np.mean(err_sf_rect**2))) / rmse_base_rect * 100:.2f}%"},
        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "3. KalmanNet (IEEE TSP 2022)", "MAE (mm)": np.mean(err_knet_rect), "RMSE (mm)": np.sqrt(np.mean(err_knet_rect**2)), "Max (mm)": np.max(err_knet_rect), "Mức giảm RMSE": f"{(rmse_base_rect - np.sqrt(np.mean(err_knet_rect**2))) / rmse_base_rect * 100:.2f}%"},
        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "4. SPaG-SF-EKF", "MAE (mm)": np.mean(err_prop_rect), "RMSE (mm)": np.sqrt(np.mean(err_prop_rect**2)), "Max (mm)": np.max(err_prop_rect), "Mức giảm RMSE": f"{(rmse_base_rect - np.sqrt(np.mean(err_prop_rect**2))) / rmse_base_rect * 100:.2f}%"}
    ])
    overall_df.to_csv(master_out / "spag_sf_ekf_overall_summary.csv", index=False)
    print(f"\n[+] ĐÃ HOÀN THÀNH TOÀN BỘ! Mọi đồ thị và số liệu được lưu tại:\n    {master_out.resolve()}")


if __name__ == "__main__":
    main()
