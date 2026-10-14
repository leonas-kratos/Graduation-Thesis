#!/usr/bin/env python3
"""
benchmark_target_papers.py
==========================
Đánh giá độc lập 3 bài báo mới IEEE Internet of Things Journal:
  1. Paper 1 (2024): Modified Matrix-Weighted Fusion Estimator (MMW-FE)
     [Li Li, Dan Zhao, Yuanqing Xia - IEEE IoTJ Vol 11, No 24, Dec 2024]
  2. Paper 2 (2025): Parallel Deep Learning PSTFFN + STARN
     [Qiu Wang et al. - IEEE IoTJ Vol 12, No 20, Oct 2025]
  3. Paper 3 (2025): Gramian Angular Field (GAF) + Hybrid Fusion Neural Network (MFHF)
     [Changke Zhu, Hongmei Zhao, Yukang Su - IEEE IoTJ Vol 12, No 24, Dec 2025]
  4. Đề xuất: FGO-EKF (Tiny 1D-CNN + Sliding Window FGO)

Quy trình chuẩn:
  - Huấn luyện trên cùng dữ liệu đi thẳng tự hiệu chuẩn (chu kỳ 149 -> 899).
  - Đánh giá kiểm thử trên 3 quỹ đạo di chuyển thực tế:
      + Board_Rectangle (bị bảng gỗ và bàn che khuất NLOS nặng nhất)
      + Rectangle (chu vi lớn 8.3m x 3.6m)
      + Square (hình vuông 2.4m x 3.6m)
  - Xuất bảng riêng các chỉ số định lượng (P2P MAE, P2P RMSE, Contour MAE, Contour RMSE tính bằng mét).
  - Vẽ đồ thị quỹ đạo 2D và đường cong CDF.
"""

import sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import torch
from scipy.linalg import solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent / "Code"))
from eval_pipeline import (
    get_path, parse_setup_file, load_cycles_with_features,
    build_straight_training_data, build_loop_ground_truth,
    train_fgo_ekf_model, dist_to_rect, PHY_COLS, CIR_COLS, FEATURE_COLS
)
from fgo_ekf import run_fgoekf_tracking, compute_gdop
from exp_kalmannet import GRUKalmanNet, train_kalmannet, run_kalmannet_trajectory

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1. BIẾN ĐỔI ĐẶC TRƯNG TOÁN HỌC CHO BÀI 2 VÀ BÀI 3
# ─────────────────────────────────────────────────────────────────────────────

def compute_batch_gasf(X_cir):
    """
    Biến đổi Gramian Angular Summation Field (GASF) từ 50 mẫu CIR (Paper 3).
    Công thức theo Bài 3 (Eq. 5-9):
      x_norm = (x - min) / (max - min)
      phi = arccos(x_norm)
      GASF = cos(phi_i + phi_j) = cos(phi_i)*cos(phi_j) - sin(phi_i)*sin(phi_j)
    Đầu ra: shape (N, 50, 50, 1)
    """
    x_min = np.min(X_cir, axis=1, keepdims=True)
    x_max = np.max(X_cir, axis=1, keepdims=True)
    denom = np.where((x_max - x_min) < 1e-7, 1e-7, x_max - x_min)
    x_norm = np.clip((X_cir - x_min) / denom, 0.0, 1.0)
    phi = np.arccos(x_norm)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    gasf = np.einsum("bi,bj->bij", cos_phi, cos_phi) - np.einsum("bi,bj->bij", sin_phi, sin_phi)
    return np.expand_dims(gasf.astype(np.float32), axis=-1)


def compute_batch_cwt_ricker(X_cir, widths=np.arange(1, 26)):
    """
    Biến đổi Continuous Wavelet Transform (CWT) dùng hàm sóng con Ricker (Paper 2).
    Chuyển tín hiệu 1D-CIR 50 mẫu thành ảnh phổ thời gian - tần số (Time-Frequency Diagram).
    Đầu ra: shape (N, 25, 50, 1)
    """
    N, L = X_cir.shape
    num_scales = len(widths)
    cwt = np.zeros((N, num_scales, L), dtype=np.float32)
    for s_idx, a in enumerate(widths):
        points = min(10 * int(a), L)
        vec = np.arange(0, points) - (points - 1.0) / 2
        A = 2.0 / (np.sqrt(3.0 * a) * (np.pi**0.25))
        wsq = float(a**2)
        wav = A * (1.0 - (vec**2) / wsq) * np.exp(-(vec**2) / (2.0 * wsq))
        for i in range(N):
            cwt[i, s_idx, :] = np.convolve(X_cir[i], wav, mode="same")[:L]
    return np.expand_dims(cwt, axis=-1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. XÂY DỰNG MÔ HÌNH HỌC SÂU CHO BÀI 2 (PSTFFN + STARN)
# ─────────────────────────────────────────────────────────────────────────────

def build_paper2_starn_model():
    """
    Mô hình STARN (Spatiotemporal Attention Regression Network - Paper 2 scale ~100k params):
      - Nhánh 1 (CWT Image 25x50x1): 2D-CNN (32 -> 64 filters) trích xuất đặc trưng thời gian - tần số.
      - Nhánh 2 (1D-CIR 50x1): Conv1D (32 filters) + BiLSTM (60 units) trích xuất quan hệ chuỗi.
      - Nhánh 3 (PHY 7D): Dense (32 units) học đặc trưng vật lý DW1000.
      - Tầng Attention Squeeze-and-Excitation (SE block).
      - Regression Head: Dense (100 units) -> Linear(1).
    Đầu ra: Ước lượng Range Bias b̂ (Regression).
    Tổng tham số: ~99,777 params.
    """
    # Inputs
    inp_cwt = tf.keras.Input(shape=(25, 50, 1), name="cwt_tfdocir_in")
    inp_cir = tf.keras.Input(shape=(50, 1), name="cir_raw_in")
    inp_phy = tf.keras.Input(shape=(7,), name="phy_in")

    # Nhánh 1: CWT 2D-CNN
    x_cwt = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inp_cwt)
    x_cwt = tf.keras.layers.MaxPool2D((2, 2))(x_cwt)
    x_cwt = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x_cwt)
    x_cwt = tf.keras.layers.GlobalAveragePooling2D()(x_cwt)

    # Nhánh 2: 1D-CIR + BiLSTM
    x_cir = tf.keras.layers.Conv1D(32, 5, padding="same", activation="relu")(inp_cir)
    x_cir = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(60, return_sequences=False))(x_cir)

    # Nhánh 3: Handcrafted PHY Dense
    x_phy = tf.keras.layers.Dense(32, activation="relu")(inp_phy)

    # Fusion
    merged = tf.keras.layers.Concatenate()([x_cwt, x_cir, x_phy])

    # SE Attention Block
    se = tf.keras.layers.Dense(32, activation="relu")(merged)
    se = tf.keras.layers.Dense(merged.shape[-1], activation="sigmoid")(se)
    attended = tf.keras.layers.Multiply()([merged, se])

    dense = tf.keras.layers.Dense(100, activation="relu")(attended)
    out_bias = tf.keras.layers.Dense(1, activation="linear", name="bias_out")(dense)

    model = tf.keras.Model(inputs=[inp_cwt, inp_cir, inp_phy], outputs=out_bias, name="Paper2_STARN_100k")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.Huber(delta=50.0),
        metrics=["mae"]
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 3. XÂY DỰNG MÔ HÌNH HỌC SÂU CHO BÀI 3 (MFHF - GAF + HYBRID FUSION)
# ─────────────────────────────────────────────────────────────────────────────

def build_paper3_mfhf_model():
    """
    Mô hình MFHF (Multifeature Hybrid Fusion - Paper 3, cấu hình TỐI ƯU ~12k params):
      - Nhánh 1: 2D-CNN học ảnh Gramian Angular Field (GASF 50x50x1, 16 & 32 filters).
      - Nhánh 2: 1D-CNN học chuỗi thời gian CIR (50x1, 16 & 32 filters).
      - Nhánh 3: DNN học tham số vật lý PHY phụ trợ (7D -> 32 units).
      - Hybrid Fusion: Kết hợp liên kết đặc trưng đa mức (Dense 48 units).
    Đầu ra: Ước lượng Range Bias b̂ (Regression).
    Ghi chú: Đã khảo sát 12k / 28k / 100k params; bản ~12k cho MAE trung bình thấp nhất
    (bản lớn hơn overfit ảnh GASF trên tập huấn luyện 2888 mẫu).
    """
    inp_gasf = tf.keras.Input(shape=(50, 50, 1), name="gasf_image_in")
    inp_cir  = tf.keras.Input(shape=(50, 1), name="cir_time_in")
    inp_phy  = tf.keras.Input(shape=(7,), name="phy_aux_in")

    # Nhánh 1: GAF 2D-CNN
    x_gaf = tf.keras.layers.Conv2D(16, (5, 5), padding="same", activation="relu")(inp_gasf)
    x_gaf = tf.keras.layers.BatchNormalization()(x_gaf)
    x_gaf = tf.keras.layers.MaxPool2D((2, 2))(x_gaf)
    x_gaf = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x_gaf)
    x_gaf = tf.keras.layers.GlobalAveragePooling2D()(x_gaf)

    # Nhánh 2: CIR 1D-CNN
    x_cir = tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu")(inp_cir)
    x_cir = tf.keras.layers.BatchNormalization()(x_cir)
    x_cir = tf.keras.layers.MaxPool1D(2)(x_cir)
    x_cir = tf.keras.layers.Conv1D(32, 3, padding="same", activation="relu")(x_cir)
    x_cir = tf.keras.layers.GlobalAveragePooling1D()(x_cir)

    # Nhánh 3: Auxiliary PHY DNN
    x_phy = tf.keras.layers.Dense(32, activation="relu")(inp_phy)
    x_phy = tf.keras.layers.BatchNormalization()(x_phy)

    # Hybrid Fusion Layer
    fused_early = tf.keras.layers.Concatenate()([x_gaf, x_cir, x_phy])
    dense_shared = tf.keras.layers.Dense(48, activation="relu")(fused_early)

    out_bias = tf.keras.layers.Dense(1, activation="linear", name="bias_out")(dense_shared)

    model = tf.keras.Model(inputs=[inp_gasf, inp_cir, inp_phy], outputs=out_bias, name="Paper3_MFHF_opt")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.Huber(delta=50.0),
        metrics=["mae"]
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 4. BỘ LỌC CHO BÀI 1: MODIFIED MATRIX-WEIGHTED FUSION ESTIMATOR (MMW-FE)
# ─────────────────────────────────────────────────────────────────────────────

def run_paper1_matrix_weighted_fusion(cycles, anchor_keys, anchors, init_pos, R_base=140.0**2):
    r"""
    Bộ ước lượng Matrix-Weighted Fusion (Paper 1 - Li et al., IEEE IoTJ 2024):
    Nguyên lý:
      - Xây dựng L bộ lọc cục bộ (local estimators) tương ứng với từng Anchor.
      - Pha cập nhật: Hiệu chỉnh nhiễu theo phân phối Student-t đuôi nặng (Eq. 11, 14):
          \tilde{y}_{i,k} = y_{i,k} - H_i x_{i,k|k-1}
          \xi_{i,k} = (\nu_0 - 2 + o_{i,k}^2) / (\nu_0 + m - 2)
      - Pha hợp nhất toàn cục (Matrix-Weighted Fusion, Eq. 22-23):
          x_{F,k} = \sum_{i=1}^L A_{i,k} x_{i,k|k}
          A_{F,k} = \Phi_k^{-1} e (e^T \Phi_k^{-1} e)^{-1}
        trong đó \Phi_k là ma trận hiệp biến ghép giữa các bộ ước lượng cục bộ.
    """
    L = len(anchor_keys)
    state = np.array(init_pos, dtype=np.float64)

    # Khởi tạo L ước lượng cục bộ
    local_states = [state.copy() for _ in range(L)]
    local_covs   = [np.eye(2, dtype=np.float64) * 300.0 for _ in range(L)]

    # Tham số bậc tự do Student-t
    nu_0 = 4.0
    nu_w = 4.0
    nu_v = 4.0
    factor_w = (nu_w * (nu_0 - 2.0)) / max(1e-4, (nu_w - 2.0) * nu_0)
    factor_v = (nu_v * (nu_0 - 2.0)) / max(1e-4, (nu_v - 2.0) * nu_0)

    positions = []
    Q_base = np.eye(2, dtype=np.float64) * 45.0

    # Buffer để nhận diện NLOS theo khoảng cách thay đổi liên tiếp \Delta r_i (Eq. 8-9)
    prev_ranges = {aid: None for aid in anchor_keys}

    for k in range(len(cycles)):
        dt = 0.05
        if k > 0:
            dt_raw = (cycles[k]["dt"] - cycles[k-1]["dt"]).total_seconds()
            if 0.01 < dt_raw < 0.5: dt = dt_raw

        v   = float(cycles[k]["robot_V"]) if pd.notnull(cycles[k].get("robot_V")) else 0.0
        deg = float(cycles[k]["robot_deg"]) if pd.notnull(cycles[k].get("robot_deg")) else 0.0
        theta = -np.radians(deg)
        delta_u = np.array([v * np.cos(theta) * dt, v * np.sin(theta) * dt])
        Q_k = Q_base * (1.0 + (v / 100.0)**2) * factor_w

        # 1. Local Time Update (Eq. 12-13)
        for i in range(L):
            local_states[i] = local_states[i] + delta_u
            local_covs[i]   = local_covs[i] + Q_k

        # 2. Local Measurement Update với Student-t scale (Eq. 11, 14-15)
        for i, aid in enumerate(anchor_keys):
            pa = anchors[aid]
            dist_pred = np.linalg.norm(local_states[i] - pa)
            if dist_pred < 1e-4:
                continue
            h_vec = (local_states[i] - pa) / dist_pred
            H_i = h_vec.reshape(1, 2)

            r_meas = cycles[k]["ranges_2d"][aid]
            inn = r_meas - dist_pred

            # Kiểm tra NLOS nhảy bậc (Eq. 8-9 trong Paper 1)
            gamma_i = 1.0
            if prev_ranges[aid] is not None:
                delta_r = abs(r_meas - prev_ranges[aid])
                expected_max_dr = (v * dt) + 180.0  # mm
                if delta_r > expected_max_dr:
                    gamma_i = 0.1  # Phát hiện outlier NLOS nặng -> giảm trọng số
            prev_ranges[aid] = r_meas

            # Scale ma trận Student-t
            R_scaled = R_base * factor_v / gamma_i
            S_i = float((H_i @ local_covs[i] @ H_i.T + R_scaled)[0, 0])
            o2_i = (inn**2) / max(1e-4, S_i)
            xi_i = ((nu_0 - 2.0) * (nu_0 + o2_i)) / max(1e-4, nu_0 * (nu_0 + 1.0 - 2.0))

            K_i = (local_covs[i] @ H_i.T) / S_i
            local_states[i] = local_states[i] + (K_i * inn).flatten()
            local_covs[i]   = xi_i * (local_covs[i] - K_i @ H_i @ local_covs[i])

        # 3. Modified Matrix-Weighted Fusion (Eq. 22-23)
        # Ghép ma trận hiệp biến khối Phi_k (2L x 2L)
        dim_total = 2 * L
        Phi = np.zeros((dim_total, dim_total), dtype=np.float64)
        for i in range(L):
            Phi[2*i:2*i+2, 2*i:2*i+2] = local_covs[i] + np.eye(2)*1e-4

        e_mat = np.tile(np.eye(2), (L, 1)) # (2L, 2)
        try:
            Phi_inv = np.linalg.inv(Phi)
            denom = e_mat.T @ Phi_inv @ e_mat
            A_weights = np.linalg.inv(denom) @ (e_mat.T @ Phi_inv) # shape (2, 2L)

            # Hợp nhất trạng thái toàn cục x_F
            stacked_states = np.concatenate(local_states) # (2L,)
            fused_state = A_weights @ stacked_states
        except Exception:
            fused_state = np.mean(local_states, axis=0)

        # Cập nhật phản hồi cho các bộ ước lượng cục bộ
        for i in range(L):
            local_states[i] = 0.5 * local_states[i] + 0.5 * fused_state

        positions.append(fused_state.copy())

    return np.array(positions)


# ─────────────────────────────────────────────────────────────────────────────
# 5. EKF TRACKER CHUẨN KẾT HỢP VỚI MÔ HÌNH HỌC SÂU (BÀI 2 & BÀI 3)
# ─────────────────────────────────────────────────────────────────────────────

def run_deep_learning_ekf_tracking(
    cycles, anchor_keys, anchors, init_pos,
    bias_predictor_fn, R_base=120.0**2
):
    """
    Chạy bộ lọc Sensor Fusion EKF chuẩn với giá trị Range Bias được dự đoán
    bởi các mô hình học sâu của Paper 2 (STARN) hoặc Paper 3 (MFHF).
    """
    state = np.array(init_pos, dtype=np.float64)
    P = np.eye(2, dtype=np.float64) * 200.0
    Q_base = np.eye(2, dtype=np.float64) * 45.0

    # Lấy toàn bộ bias dự đoán trước (batch)
    ai_bias_dict = bias_predictor_fn(cycles, anchor_keys)

    positions = []
    for k in range(len(cycles)):
        dt = 0.05
        if k > 0:
            dt_raw = (cycles[k]["dt"] - cycles[k-1]["dt"]).total_seconds()
            if 0.01 < dt_raw < 0.5: dt = dt_raw

        # 1. Prediction (Odometry)
        v   = float(cycles[k]["robot_V"]) if pd.notnull(cycles[k].get("robot_V")) else 0.0
        deg = float(cycles[k]["robot_deg"]) if pd.notnull(cycles[k].get("robot_deg")) else 0.0
        theta = -np.radians(deg)
        dx = v * np.cos(theta) * dt
        dy = v * np.sin(theta) * dt
        state = state + np.array([dx, dy])
        Q_k = Q_base * (1.0 + (v / 100.0)**2)
        P = P + Q_k

        # 2. Measurement Update
        for aid in anchor_keys:
            pa = anchors[aid]
            dist_pred = np.linalg.norm(state - pa)
            if dist_pred < 1e-4:
                continue
            h_vec = (state - pa) / dist_pred
            H_row = h_vec.reshape(1, 2)

            raw_r = cycles[k]["ranges_2d"][aid]
            b_hat = ai_bias_dict.get((k, aid), 0.0)
            corr_r = max(10.0, raw_r - b_hat)

            inn = corr_r - dist_pred
            S = float((H_row @ P @ H_row.T + R_base)[0, 0])
            K = (P @ H_row.T) / S

            state = state + (K * inn).flatten()
            P = (np.eye(2) - K @ H_row) @ P

        positions.append(state.copy())

    return np.array(positions)


# ─────────────────────────────────────────────────────────────────────────────
# 6. CHƯƠNG TRÌNH HUẤN LUYỆN VÀ ĐÁNH GIÁ CHÍNH
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 86)
    print("  ĐÁNH GIÁ ĐỐI SÁNH CÁC MÔ HÌNH MITIGATION MỚI & SOTA VỚI FGO-EKF")
    print("  1. Paper 1 (2024): Modified Matrix-Weighted Fusion Estimator (MMW-FE)")
    print("  2. Paper 2 (2025): Parallel DL (PSTFFN + STARN) - CWT Time-Frequency (~100k params)")
    print("  3. Paper 3 (2025): GAF + Hybrid Fusion (MFHF) - Gramian Angular Field (tối ưu ~12k params)")
    print("  4. KalmanNet (2022): GRU-KalmanNet chuẩn IEEE TSP (tối ưu ~56k params)")
    print("  5. Đề xuất:       FGO-EKF (Tiny 1D-CNN ~16k params + Sliding Window FGO)")
    print("=" * 86)

    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info, board_info = parse_setup_file(setup_path, return_board=True)

    # ── [A] Nạp dữ liệu huấn luyện tự hiệu chuẩn đi thẳng ──
    print("\n[1/5] Chuẩn bị dữ liệu huấn luyện...")
    cycles_straight, anchor_keys = load_cycles_with_features(get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_57, y_tr = build_straight_training_data(cycles_straight, anchor_keys, anchors, straight_info)

    X_cir_tr = X_tr_57[:, :50]
    X_phy_tr = X_tr_57[:, 50:]

    scaler_phy = StandardScaler()
    X_phy_tr_scaled = scaler_phy.fit_transform(X_phy_tr).astype(np.float32)

    scaler_57 = StandardScaler()
    X_tr_57_scaled = scaler_57.fit_transform(X_tr_57).astype(np.float32)

    # ── [B] Huấn luyện KalmanNet (tối ưu ~56k params) ──
    print("\n[2/5] Huấn luyện KalmanNet (IEEE TSP 2022) tối ưu hidden=80, 40 epochs...")
    knet_model = GRUKalmanNet(n_anchors=len(anchor_keys), state_dim=2, hidden_dim=80)
    train_kalmannet(knet_model, cycles_straight, anchor_keys, anchors, straight_info, epochs=40)
    knet_params = sum(p.numel() for p in knet_model.parameters())
    print(f"  -> KalmanNet: {knet_params:,} tham số.")

    # ── [C] Huấn luyện mô hình Đề xuất (FGO-EKF Tiny CNN ~16k params) ──
    print("\n[3/5] Huấn luyện mô hình Đề xuất: FGO-EKF Tiny 1D-CNN...")
    fgo_cnn_model = train_fgo_ekf_model(X_tr_57_scaled, y_tr, scaler_57)
    fgo_params = fgo_cnn_model.count_params()
    print(f"  -> FGO-EKF CNN: {fgo_params:,} tham số.")

    # ── [D] Huấn luyện mô hình Paper 2: STARN (CWT + BiLSTM + Attention ~100k params) ──
    print("\n[4/5] Chuẩn bị ảnh CWT & Huấn luyện Paper 2 (STARN ~100k)...")
    X_cwt_tr = compute_batch_cwt_ricker(X_cir_tr)
    X_cir_seq_tr = np.expand_dims(X_cir_tr, axis=-1)

    model_paper2 = build_paper2_starn_model()
    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="loss", patience=12, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=5, min_lr=1e-5)
    ]
    model_paper2.fit(
        [X_cwt_tr, X_cir_seq_tr, X_phy_tr_scaled], y_tr,
        epochs=80, batch_size=32, verbose=0, callbacks=cb
    )
    p2_params = model_paper2.count_params()
    print(f"  -> Paper 2 STARN: {p2_params:,} tham số.")

    # ── [E] Huấn luyện mô hình Paper 3: MFHF (GAF 2D-CNN + 1D-CNN + Hybrid Fusion ~100k params) ──
    print("\n[5/5] Chuẩn bị ảnh GASF & Huấn luyện Paper 3 (MFHF tối ưu ~12k)...")
    X_gasf_tr = compute_batch_gasf(X_cir_tr)

    model_paper3 = build_paper3_mfhf_model()
    model_paper3.fit(
        [X_gasf_tr, X_cir_seq_tr, X_phy_tr_scaled], y_tr,
        epochs=80, batch_size=32, verbose=0, callbacks=cb
    )
    p3_params = model_paper3.count_params()
    print(f"  -> Paper 3 MFHF: {p3_params:,} tham số.")

    # Helper dự đoán batch cho Paper 2
    def predict_paper2_bias(cycles, a_keys):
        X_cir_list, X_phy_list, pairs = [], [], []
        for k_idx, c in enumerate(cycles):
            for aid in a_keys:
                feat = c["features"][aid]
                X_cir_list.append(feat[:50])
                X_phy_list.append(feat[50:])
                pairs.append((k_idx, aid))
        X_c = np.array(X_cir_list, dtype=np.float32)
        X_p = scaler_phy.transform(np.array(X_phy_list, dtype=np.float32))
        X_cwt = compute_batch_cwt_ricker(X_c)
        X_c_seq = np.expand_dims(X_c, axis=-1)
        preds = model_paper2.predict([X_cwt, X_c_seq, X_p], batch_size=512, verbose=0)
        return {pairs[i]: float(preds[i][0]) for i in range(len(pairs))}

    # Helper dự đoán batch cho Paper 3
    def predict_paper3_bias(cycles, a_keys):
        X_cir_list, X_phy_list, pairs = [], [], []
        for k_idx, c in enumerate(cycles):
            for aid in a_keys:
                feat = c["features"][aid]
                X_cir_list.append(feat[:50])
                X_phy_list.append(feat[50:])
                pairs.append((k_idx, aid))
        X_c = np.array(X_cir_list, dtype=np.float32)
        X_p = scaler_phy.transform(np.array(X_phy_list, dtype=np.float32))
        X_gasf = compute_batch_gasf(X_c)
        X_c_seq = np.expand_dims(X_c, axis=-1)
        preds = model_paper3.predict([X_gasf, X_c_seq, X_p], batch_size=512, verbose=0)
        return {pairs[i]: float(preds[i][0]) for i in range(len(pairs))}

    # ── [F] Đánh giá trên 3 Quỹ đạo thực nghiệm ──
    trajectories = [
        ("Board_Rectangle", "Data/Moving/Moving_Rectangle_Board_3and4.csv", board_info),
        ("Rectangle",       "Data/Moving/Rectangle_315G2_8294x3609.csv",      rect_info),
        ("Square",          "Data/Moving/Square_315G2_2400x3618mm.csv",        square_info),
    ]

    out_dir = Path("result/Moving/Benchmark_Target_Papers")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_records = []

    param_map = {
        "Paper 1 (2024): MMW-FE": 0,
        "Paper 2 (2025): PSTFFN+STARN (~100k)": p2_params,
        "Paper 3 (2025): MFHF (~12k)": p3_params,
        "KalmanNet (2022) (~56k)": knet_params,
        "Proposed: FGO-EKF (~16k)": fgo_params,
    }

    for traj_name, csv_rel, loop_info in trajectories:
        print(f"\n{'='*70}\n[TEST] Đang chạy kiểm thử trên quỹ đạo: {traj_name}...\n{'='*70}")
        cycles, _ = load_cycles_with_features(get_path(csv_rel), anchors)
        init_pos = loop_info["start"].copy()
        gt, loop_idx = build_loop_ground_truth(cycles, loop_info)
        gt_loop = gt[loop_idx]

        # 1. Paper 1: Modified Matrix-Weighted Fusion Estimator (MMW-FE)
        pos_p1 = run_paper1_matrix_weighted_fusion(cycles, anchor_keys, anchors, init_pos)[loop_idx]

        # 2. Paper 2: Parallel DL (PSTFFN + STARN)
        pos_p2 = run_deep_learning_ekf_tracking(cycles, anchor_keys, anchors, init_pos, predict_paper2_bias)[loop_idx]

        # 3. Paper 3: GAF + Hybrid Fusion (MFHF)
        pos_p3 = run_deep_learning_ekf_tracking(cycles, anchor_keys, anchors, init_pos, predict_paper3_bias)[loop_idx]

        # 4. KalmanNet (2022)
        pos_knet = run_kalmannet_trajectory(knet_model, cycles, anchor_keys, anchors, init_pos)[loop_idx]

        # 5. Đề xuất: FGO-EKF
        pos_proposed = run_fgoekf_tracking(cycles, anchor_keys, anchors, init_pos, model=fgo_cnn_model, scaler=scaler_57)[loop_idx]

        methods_dict = {
            "Paper 1 (2024): MMW-FE": pos_p1,
            "Paper 2 (2025): PSTFFN+STARN (~100k)": pos_p2,
            "Paper 3 (2025): MFHF (~12k)": pos_p3,
            "KalmanNet (2022) (~56k)": pos_knet,
            "Proposed: FGO-EKF (~16k)": pos_proposed
        }

        P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
        P5 = loop_info.get("p5", None)

        print(f"\n--- BẢNG KẾT QUẢ ĐỐI SÁNH ({traj_name}) ---")
        print(f"{'Method':<36} | {'Params':<8} | {'P2P MAE':<9} | {'P2P RMSE':<9} | {'P2P Max':<9} | {'CTR MAE':<9} | {'CTR RMSE':<9}")
        print("-" * 103)

        for m_name, pos_m in methods_dict.items():
            err_p2p = np.linalg.norm(pos_m - gt_loop, axis=1) / 1000.0  # mét
            p2p_mae  = float(np.mean(err_p2p))
            p2p_rmse = float(np.sqrt(np.mean(err_p2p**2)))
            p2p_max  = float(np.max(err_p2p))

            err_ctr = np.array([dist_to_rect(p, P1, P2, P3, P4, P5) for p in pos_m]) / 1000.0  # mét
            ctr_mae  = float(np.mean(err_ctr))
            ctr_rmse = float(np.sqrt(np.mean(err_ctr**2)))
            ctr_max  = float(np.max(err_ctr))
            n_p = param_map[m_name]

            print(f"{m_name:<36} | {n_p:>8,} | {p2p_mae:7.3f}m | {p2p_rmse:7.3f}m | {p2p_max:7.3f}m | {ctr_mae:7.3f}m | {ctr_rmse:7.3f}m")

            summary_records.append({
                "Trajectory": traj_name,
                "Method": m_name,
                "Parameters": n_p,
                "P2P_MAE_m": p2p_mae,
                "P2P_RMSE_m": p2p_rmse,
                "P2P_Max_m": p2p_max,
                "Contour_MAE_m": ctr_mae,
                "Contour_RMSE_m": ctr_rmse,
                "Contour_Max_m": ctr_max
            })

        # ── Vẽ biểu đồ Quỹ đạo 2D ──
        plt.figure(figsize=(11, 7), dpi=300)
        plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0], "k--", alpha=0.3, label="Phòng 315-G2 (10.2m x 5.9m)")
        for aid, pa in anchors.items():
            plt.scatter(pa[0], pa[1], marker="^", s=150, c="red", edgecolors="black", zorder=5)
            plt.text(pa[0] + 120, pa[1] + 100, f"{aid.upper()}", fontsize=9, weight="bold", color="darkred")

        if P5 is not None:
            rx = [P1[0], P2[0], P3[0], P4[0], P5[0]]
            ry = [P1[1], P2[1], P3[1], P4[1], P5[1]]
        else:
            rx = [P1[0], P2[0], P3[0], P4[0], P1[0]]
            ry = [P1[1], P2[1], P3[1], P4[1], P1[1]]
        plt.plot(rx, ry, "k-", linewidth=3.0, label="Ground Truth", zorder=4)

        colors_map = {
            "Paper 1 (2024): MMW-FE":              ("#e67e22", ":", 1.8),
            "Paper 2 (2025): PSTFFN+STARN (~100k)": ("#e74c3c", "-.", 1.9),
            "Paper 3 (2025): MFHF (~12k)":         ("#2980b9", "--", 2.0),
            "KalmanNet (2022) (~56k)":             ("#8e44ad", ":", 2.0),
            "Proposed: FGO-EKF (~16k)":             ("#27ae60", "-", 2.5)
        }
        for m_name, pos_m in methods_dict.items():
            col, ls, lw = colors_map[m_name]
            plt.plot(pos_m[:, 0], pos_m[:, 1], color=col, linestyle=ls, linewidth=lw, label=m_name)

        plt.title(f"Đối sánh Quỹ đạo 2D: Các phương pháp IEEE 2022-2025 vs. Đề xuất ({traj_name})", fontsize=11, weight="bold")
        plt.xlabel("Tọa độ X (mm)")
        plt.ylabel("Tọa độ Y (mm)")
        plt.legend(loc="upper right", framealpha=0.9)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(out_dir / f"trajectory_2d_{traj_name}.png", dpi=300)
        plt.close()

        # ── Vẽ biểu đồ CDF P2P ──
        plt.figure(figsize=(9, 6), dpi=300)
        for m_name, pos_m in methods_dict.items():
            col, ls, lw = colors_map[m_name]
            err_p2p = np.linalg.norm(pos_m - gt_loop, axis=1) / 1000.0
            s_err = np.sort(err_p2p)
            cdf = np.arange(1, len(s_err) + 1) / len(s_err)
            plt.plot(s_err, cdf, color=col, linestyle=ls, linewidth=lw, label=f"{m_name} (MAE: {np.mean(err_p2p):.3f}m)")

        plt.title(f"Hàm phân bố tích lũy sai số P2P (CDF) - {traj_name}", fontsize=11, weight="bold")
        plt.xlabel("Sai số khoảng cách Euclid P2P (m)")
        plt.ylabel("Xác suất tích lũy P(Error <= x)")
        plt.legend(loc="lower right", framealpha=0.9)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(out_dir / f"cdf_p2p_{traj_name}.png", dpi=300)
        plt.close()

    # Lưu bảng tổng hợp
    df_summary = pd.DataFrame(summary_records)
    csv_file = out_dir / "target_papers_comparison_summary.csv"
    df_summary.to_csv(csv_file, index=False)
    print(f"\n[XONG] Toàn bộ kết quả và đồ thị đối sánh đã lưu tại: {out_dir}")
    print(f"File bảng số liệu: {csv_file}")
    print("=" * 86)


if __name__ == "__main__":
    main()
