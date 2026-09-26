#!/usr/bin/env python3
"""
exp_kalmannet.py
================
Triển khai ĐÚNG CHUẨN kiến trúc KalmanNet
(Revach, Shlezinger, Ni, Naffouri, Eldar — IEEE TSP 2022)
cho bài toán định vị UWB IPS (thay thế GPS bằng UWB).

Các sửa đổi so với phiên bản cũ:
  [FIX 1] Input vector đúng chuẩn paper: chỉ dùng Δy1 và Δy2, bỏ raw z
  [FIX 2] Output K_t ∈ R^{2×m} tự do, không ràng buộc bởi H^T
  [FIX 3] Jacobian H_t tính trong computation graph (không dùng .item())
  [FIX 4] Hai GRUCell riêng biệt: một theo dõi Q (evolution), một theo dõi R (measurement)

Kiến trúc GRU-KalmanNet theo paper:
  - GRU_Q: nhận Δy2_t = h(x̂_t) - h(x̂_{t-1}) → ước lượng ngầm P_t / Q
  - GRU_R: nhận Δy1_t = z_t - h(x̂_t) và Δy1_t - Δy1_{t-1} → ước lượng ngầm S_t / R
  - FC head: ánh xạ concat(h_Q, h_R) → K_t ∈ R^{2×m} (gain tự do, không ràng buộc H)

Bài toán: UWB IPS định vị robot trên sàn 2D
  - Huấn luyện: đoạn thẳng 315G2_forward_6163mm.csv
  - Kiểm thử: Square 2400×3618 mm, Rectangle 8294×3609 mm
  - So sánh: Baseline EKF | EKF+SF | KalmanNet+SF | SPaG-SF-EKF (đề xuất)
"""

import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path.append("Code")
from exp_spag_ekf_correction import (
    parse_setup_file, load_cycles_with_features, build_straight_training_data,
    evaluate_trajectory_metrics, run_fusion_ekf, run_lse_tracking,
    train_spag_regressor, N_CIR, SEED
)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
#  Kiến trúc GRU-KalmanNet chuẩn (IEEE TSP 2022)
# ─────────────────────────────────────────────────────────────────────────────

class GRUKalmanNet(nn.Module):
    """
    KalmanNet chuẩn (Revach et al., IEEE TSP 2022) thích nghi cho UWB IPS.

    STATE SPACE MODEL (2D UWB localization):
        x_t = F x_{t-1} + w_t        (process:   x = [px, py])
        z_t = h(x_t) + v_t           (measurement: z_i = ||x - a_i||)
        w_t ~ N(0, Q),  v_t ~ N(0, R)   — Q, R KHÔNG cần biết trước

    PAPER INPUT (Eq. 12, Section III-B):
        Δy1_t = z_t − h(x̂_t)                    ← measurement innovation
        Δy2_t = h(x̂_t) − h(x̂_{t-1})            ← evolution innovation (ước lượng Q ngầm)

    Hai GRU song song (theo Fig. 2 trong paper):
        GRU_Q: xử lý Δy2_t → hidden state hQ_t ~ ngầm ước lượng P_t·H^T
        GRU_R: xử lý [Δy1_t, Δy1_t − Δy1_{t-1}] → hidden state hR_t ~ ngầm ước lượng S_t

    OUTPUT (không ràng buộc bởi H, khác với phiên bản cũ):
        K_t = FC(concat(hQ_t, hR_t)) ∈ R^{2×m}   ← Kalman Gain tự do

    UPDATE:
        x̂_t = x̂_t^{-} + K_t · Δy1_t
    """

    def __init__(self, n_anchors: int = 4, state_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.n_anchors = n_anchors   # m = số anchor = chiều đo
        self.state_dim = state_dim   # n = 2 (px, py)
        self.hidden_dim = hidden_dim

        # [FIX 4] GRU_Q: theo dõi evolution innovation Δy2 ∈ R^m
        # → hQ ước lượng ngầm P_t H^T (chiều ảnh hưởng của process noise)
        self.gru_Q = nn.GRUCell(
            input_size=n_anchors,       # Δy2_t ∈ R^m
            hidden_size=hidden_dim
        )

        # [FIX 4] GRU_R: theo dõi measurement innovation Δy1 ∈ R^m và sai phân
        # → hR ước lượng ngầm S_t = H P_t H^T + R
        self.gru_R = nn.GRUCell(
            input_size=2 * n_anchors,   # [Δy1_t, Δy1_t − Δy1_{t-1}] ∈ R^{2m}
            hidden_size=hidden_dim
        )

        # [FIX 2] FC head: output K_t ∈ R^{n×m} = R^{2×m} — tự do, không ràng buộc H
        # (phiên bản cũ dùng K = H^T · w với w ∈ R^m — SAI, mất bậc tự do)
        self.fc_gain = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim * n_anchors)   # flatten K_t
        )
        self.init_weights()

    def init_weights(self):
        """Khởi tạo trọng số đầu ra K_t gần 0 để hệ thống hồi tiếp kín không bị bùng nổ khi chưa hội tụ."""
        nn.init.zeros_(self.fc_gain[-1].bias)
        nn.init.normal_(self.fc_gain[-1].weight, std=1e-3)

    def init_hidden(self, batch_size: int = 1):
        """Khởi tạo hidden state cho cả hai GRU về 0."""
        hQ = torch.zeros(batch_size, self.hidden_dim)
        hR = torch.zeros(batch_size, self.hidden_dim)
        return hQ, hR

    def forward(
        self,
        delta_y1: torch.Tensor,        # (batch, m)   measurement innovation
        delta_y1_diff: torch.Tensor,   # (batch, m)   Δy1_t − Δy1_{t-1}
        delta_y2: torch.Tensor,        # (batch, m)   evolution innovation
        hQ_prev: torch.Tensor,         # (batch, hidden_dim)
        hR_prev: torch.Tensor,         # (batch, hidden_dim)
    ):
        # GRU_Q nhận evolution innovation
        hQ_t = self.gru_Q(delta_y2, hQ_prev)

        # GRU_R nhận measurement innovation + sai phân của nó
        feat_R = torch.cat([delta_y1, delta_y1_diff], dim=-1)  # (batch, 2m)
        hR_t = self.gru_R(feat_R, hR_prev)

        # FC head → K_t ∈ R^{n×m}
        feat = torch.cat([hQ_t, hR_t], dim=-1)                 # (batch, 2·hidden)
        K_flat = self.fc_gain(feat)                             # (batch, n*m)
        K_t = K_flat.view(-1, self.state_dim, self.n_anchors)  # (batch, n, m)

        return K_t, hQ_t, hR_t


# ─────────────────────────────────────────────────────────────────────────────
#  Hàm tính h(x) — measurement function — GIỮ trong computation graph
# ─────────────────────────────────────────────────────────────────────────────

def compute_h_and_jacobian(pos: torch.Tensor, anchor_pos: torch.Tensor):
    """
    Tính h(x) = [||x - a_0||, ..., ||x - a_{m-1}||] và Jacobian H ∈ R^{m×2}.

    [FIX 3] Tất cả phép tính giữ trong computation graph — không dùng .item().
    pos:         (2,)   vị trí dự đoán (có gradient)
    anchor_pos:  (m, 2) tọa độ các anchor (constant)

    Returns:
        h_dist:  (m,)   predicted ranges
        H_jac:   (m, 2) Jacobian ∂h/∂x (để debug / logging nếu cần)
    """
    dvec = pos.unsqueeze(0) - anchor_pos          # (m, 2) — giữ grad
    dist = torch.norm(dvec, dim=1, keepdim=False) + 1e-6  # (m,)
    h_dist = dist                                  # predicted measurement
    H_jac = dvec / dist.unsqueeze(1)              # (m, 2) Jacobian
    return h_dist, H_jac


# ─────────────────────────────────────────────────────────────────────────────
#  Huấn luyện
# ─────────────────────────────────────────────────────────────────────────────

SCALE = 1000.0  # Hệ số chuẩn hóa mm -> m cho neural network

def train_kalmannet(
    model: GRUKalmanNet,
    cycles_straight: list,
    anchor_keys: list,
    anchors: dict,
    straight_info: dict,
    epochs: int = 80,
    lr: float = 1e-3
):
    """
    Huấn luyện GRU-KalmanNet trên quỹ đạo thẳng với ground truth đã biết.

    Loss: MSE giữa vị trí ước lượng x̂_t và ground truth x_t^{GT} (chuẩn hóa theo mét)
    Ground truth được nội suy tuyến tính từ encoder odometry dọc trục thẳng.
    """
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    N = len(cycles_straight)
    v_arr   = np.array([c["robot_V"]   if pd.notnull(c["robot_V"])   else 0.0 for c in cycles_straight])
    deg_arr = np.array([c["robot_deg"] if pd.notnull(c["robot_deg"]) else 0.0 for c in cycles_straight])

    # Lọc các chu kỳ đi thẳng (v > 5 mm/s, |heading| < 10°)
    straight_mask = (v_arr > 5.0) & (np.abs(deg_arr) < 10.0)
    straight_idx  = np.where(straight_mask)[0]

    # Tính dt
    dt_arr = np.zeros(N)
    for k in range(1, N):
        d = (cycles_straight[k]["dt"] - cycles_straight[k - 1]["dt"]).total_seconds()
        dt_arr[k] = d if (0.0 < d < 0.5) else 0.05

    # Ground truth: nội suy tuyến tính theo encoder dọc đoạn thẳng
    s_encoder  = np.cumsum(v_arr * dt_arr)
    s_straight = s_encoder[straight_idx]
    s_norm     = (s_straight - s_straight[0]) / (s_straight[-1] - s_straight[0] + 1e-9)

    p_start = straight_info["start"]
    p_end   = straight_info["end"]
    gt_x    = p_start[0] + s_norm * (p_end[0] - p_start[0])
    gt_y    = np.full_like(gt_x, straight_info["y_const"])
    gt_arr  = np.column_stack([gt_x, gt_y])  # (T, 2)

    # Anchor tensor (constant — không cần grad)
    anchor_pos = torch.tensor(
        np.array([anchors[aid] for aid in anchor_keys], dtype=np.float32),
        dtype=torch.float32
    )  # (m, 2)

    T = len(straight_idx)
    print(f"[*] Huấn luyện GRU-KalmanNet chuẩn (IEEE TSP 2022) trên {T} chu kỳ ({epochs} epochs)...")

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # Khởi tạo trạng thái
        curr_pos  = torch.tensor(gt_arr[0], dtype=torch.float32, requires_grad=False)
        hQ, hR    = model.init_hidden(1)

        # [FIX 1] Khởi tạo các giá trị cần cho Δy1_diff và Δy2
        prev_delta_y1 = torch.zeros(1, model.n_anchors)
        prev_h_pred   = compute_h_and_jacobian(curr_pos.clone(), anchor_pos)[0].detach()

        loss_terms = []   # thu thập từng term, stack cuối epoch để tránh NaN do tensor(0.0)

        for t_idx, k in enumerate(straight_idx):
            dt      = dt_arr[k]
            v       = v_arr[k]
            deg     = deg_arr[k]
            theta   = -deg * (math.pi / 180.0)

            # ── Bước Predict (motion model) ──────────────────────────────────
            dx       = v * math.cos(theta) * dt
            dy       = v * math.sin(theta) * dt
            pred_pos = curr_pos + torch.tensor([dx, dy], dtype=torch.float32)

            # ── Tính h(x̂_t^{-}) — GIỮ grad để backprop ──────────────────────
            # [FIX 3]: dùng torch ops thuần, không .item()
            h_pred, _ = compute_h_and_jacobian(pred_pos, anchor_pos)   # (m,)

            # ── Measurement ───────────────────────────────────────────────────
            z_meas = torch.tensor(
                [cycles_straight[k]["ranges_2d"][aid] for aid in anchor_keys],
                dtype=torch.float32
            )  # (m,)

            # ── Tính 2 loại innovation đúng theo paper (Eq. 12) ──────────────
            # [FIX 1] Bỏ raw z; chỉ dùng Δy1 và Δy2

            # Δy1_t = z_t − h(x̂_t^{-})     [measurement innovation]
            delta_y1 = (z_meas - h_pred).unsqueeze(0)              # (1, m)

            # Δy1_t − Δy1_{t-1}              [sai phân measurement innovation]
            delta_y1_diff = delta_y1 - prev_delta_y1               # (1, m)

            # Δy2_t = h(x̂_t^{-}) − h(x̂_{t-1}^{-})  [evolution innovation]
            # → phản ánh mức độ thay đổi của dự đoán = ngầm ước lượng Q
            delta_y2 = (h_pred - prev_h_pred).unsqueeze(0)         # (1, m)

            # Chuẩn hóa đầu vào của GRU (chia cho SCALE để đưa về ~ mét)
            d1_in  = delta_y1 / SCALE
            d1d_in = delta_y1_diff / SCALE
            d2_in  = delta_y2 / SCALE

            # ── Forward qua GRU-KalmanNet → K_t ∈ R^{2×m} ───────────────────
            K_t, hQ, hR = model(d1_in, d1d_in, d2_in, hQ, hR)
            # K_t: (1, 2, m)

            # ── Update ────────────────────────────────────────────────────────
            # x̂_t = x̂_t^{-} + K_t · Δy1_t
            K_sq     = torch.tanh(K_t.squeeze(0))                  # (2, m) giữ Kalman Gain ổn định
            corr     = torch.matmul(K_sq, delta_y1.squeeze(0))    # (2,) mm
            corr     = torch.clamp(corr, min=-500.0, max=500.0)    # kẹp để chống outlier divergence
            curr_pos = pred_pos + corr                             # (2,)

            # ── Loss: MSE với ground truth (tính theo mét để gradient ổn định) ───
            gt_pos = torch.tensor(gt_arr[t_idx], dtype=torch.float32)
            err_m  = (curr_pos - gt_pos) / SCALE
            loss_terms.append(torch.sum(err_m ** 2))

            # Detach curr_pos để tránh gradient graph tích lũy qua 722 bước
            # (TBPTT-1: mỗi bước là independent forward, hidden state vẫn flow)
            curr_pos = curr_pos.detach()

            # Cập nhật các giá trị prev cho bước tiếp theo
            prev_delta_y1 = delta_y1.detach()
            prev_h_pred   = h_pred.detach()

            # TBPTT: cắt computational graph của hidden states định kỳ để chống bùng nổ gradient
            if (t_idx + 1) % 20 == 0:
                hQ = hQ.detach()
                hR = hR.detach()

        loss = torch.stack(loss_terms).mean()

        # Guard NaN: nếu loss là nan thì bỏ qua bước này
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [Epoch {epoch:3d}/{epochs}] ⚠ NaN/Inf loss — skip update")
            optimizer.zero_grad()
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 20 == 0 or epoch == epochs:
            rmse = math.sqrt(max(loss.item(), 0.0)) * SCALE
            print(f"  [Epoch {epoch:3d}/{epochs}] Loss={loss.item():8.6f} | RMSE={rmse:6.2f} mm | LR={scheduler.get_last_lr()[0]:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_kalmannet_trajectory(
    model: GRUKalmanNet,
    cycles: list,
    anchor_keys: list,
    anchors: dict,
    init_pos: np.ndarray
) -> np.ndarray:
    """
    Chạy KalmanNet inference trên một quỹ đạo kín.

    Cùng cấu trúc với training: predict → compute innovations → GRU → update.
    Toàn bộ dùng torch.no_grad() để nhanh hơn.
    """
    model.eval()
    anchor_pos = torch.tensor(
        np.array([anchors[aid] for aid in anchor_keys], dtype=np.float32),
        dtype=torch.float32
    )  # (m, 2)

    N         = len(cycles)
    positions = []
    curr_pos  = torch.tensor(init_pos, dtype=torch.float32)
    hQ, hR    = model.init_hidden(1)

    prev_delta_y1 = torch.zeros(1, model.n_anchors)
    prev_h_pred   = compute_h_and_jacobian(curr_pos, anchor_pos)[0]

    with torch.no_grad():
        for k in range(N):
            # ── dt ────────────────────────────────────────────────────────────
            if k > 0:
                dt = (cycles[k]["dt"] - cycles[k - 1]["dt"]).total_seconds()
                if dt <= 0.0 or dt > 0.5:
                    dt = 0.05
            else:
                dt = 0.05

            # ── Predict ───────────────────────────────────────────────────────
            if pd.notnull(cycles[k]["robot_V"]) and pd.notnull(cycles[k]["robot_deg"]):
                v     = float(cycles[k]["robot_V"])
                deg   = float(cycles[k]["robot_deg"])
                theta = -math.radians(deg)
                pred_pos = curr_pos + torch.tensor(
                    [v * math.cos(theta) * dt, v * math.sin(theta) * dt],
                    dtype=torch.float32
                )
            else:
                pred_pos = curr_pos.clone()

            # ── h(x̂_t^{-}) ───────────────────────────────────────────────────
            h_pred, _ = compute_h_and_jacobian(pred_pos, anchor_pos)   # (m,)

            # ── Measurement ───────────────────────────────────────────────────
            z_meas = torch.tensor(
                [cycles[k]["ranges_2d"][aid] for aid in anchor_keys],
                dtype=torch.float32
            )

            # ── 2 loại innovation (Eq. 12) ────────────────────────────────────
            delta_y1      = (z_meas - h_pred).unsqueeze(0)             # (1, m)
            delta_y1_diff = delta_y1 - prev_delta_y1                   # (1, m)
            delta_y2      = (h_pred - prev_h_pred).unsqueeze(0)        # (1, m)

            # Chuẩn hóa đầu vào của GRU (chia cho SCALE để đưa về ~ mét)
            d1_in  = delta_y1 / SCALE
            d1d_in = delta_y1_diff / SCALE
            d2_in  = delta_y2 / SCALE

            # ── GRU-KalmanNet → K_t ───────────────────────────────────────────
            K_t, hQ, hR = model(d1_in, d1d_in, d2_in, hQ, hR)

            # ── Update ────────────────────────────────────────────────────────
            K_sq     = torch.tanh(K_t.squeeze(0))                       # (2, m)
            corr     = torch.matmul(K_sq, delta_y1.squeeze(0))         # (2,)
            corr     = torch.clamp(corr, min=-500.0, max=500.0)
            curr_pos = pred_pos + corr

            positions.append(curr_pos.numpy().copy())

            prev_delta_y1 = delta_y1.clone()
            prev_h_pred   = h_pred.clone()

    return np.array(positions)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    SEP = "=" * 82
    print(SEP)
    print("   THỬ NGHIỆM ĐÁNH GIÁ KALMANNET (CHUẨN IEEE TSP 2022) — UWB IPS")
    print(SEP)

    setup_path = Path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info = parse_setup_file(setup_path)

    # ── [1] Huấn luyện GRU-KalmanNet chuẩn ──────────────────────────────────
    print("\n[1/4] Huấn luyện GRU-KalmanNet chuẩn IEEE TSP 2022 trên đoạn thẳng...")
    cycles_straight, anchor_keys = load_cycles_with_features(
        Path("Data/Moving/315G2_forward_6163mm.csv"), anchors
    )
    knet_model = GRUKalmanNet(
        n_anchors=len(anchor_keys),
        state_dim=2,
        hidden_dim=64
    )
    train_kalmannet(knet_model, cycles_straight, anchor_keys, anchors, straight_info, epochs=80, lr=1e-3)

    # ── [2] Huấn luyện SPaG Regressor để đối chiếu ───────────────────────────
    print("\n[2/4] Huấn luyện SPaG Regressor (baseline đề xuất)...")
    X_tr_raw, y_tr_raw, _ = build_straight_training_data(
        cycles_straight, anchor_keys, anchors, straight_info
    )
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr_raw).astype(np.float32)
    pca    = PCA(n_components=N_CIR, random_state=SEED)
    pca.fit(X_tr[:, :N_CIR])
    P_matrix   = pca.components_.T.astype(np.float32)
    spag_model = train_spag_regressor(X_tr, y_tr_raw, P_matrix)

    # ── [3] Quỹ đạo 1: Square 2400×3618 mm ───────────────────────────────────
    print(f"\n{SEP}")
    print("[3/4] Đánh giá trên Quỹ đạo 1: Square 2400 × 3618 mm")
    print(SEP)
    cycles_sq, _ = load_cycles_with_features(
        Path("Data/Moving/Square_315G2_2400x3618mm.csv"), anchors
    )
    lse_sq      = run_lse_tracking(cycles_sq, anchor_keys, anchors)
    init_pos_sq = lse_sq[0]

    pos_base_sq  = run_fusion_ekf(cycles_sq, anchor_keys, anchors, lse_sq, correction_model=None,       use_sf=False)
    pos_sf_sq    = run_fusion_ekf(cycles_sq, anchor_keys, anchors, lse_sq, correction_model=None,       use_sf=True)
    pos_knet_sq  = run_kalmannet_trajectory(knet_model, cycles_sq, anchor_keys, anchors, init_pos_sq)
    pos_spag_sq  = run_fusion_ekf(cycles_sq, anchor_keys, anchors, lse_sq, correction_model=spag_model, scaler=scaler, use_sf=True)

    m_base_sq = evaluate_trajectory_metrics(cycles_sq, pos_base_sq,  square_info)
    m_sf_sq   = evaluate_trajectory_metrics(cycles_sq, pos_sf_sq,    square_info)
    m_knet_sq = evaluate_trajectory_metrics(cycles_sq, pos_knet_sq,  square_info)
    m_spag_sq = evaluate_trajectory_metrics(cycles_sq, pos_spag_sq,  square_info)

    def fmt(label, m):
        return (f"    {label:35s}: "
                f"MAE={m['MAE_mm']:7.2f} mm | RMSE={m['RMSE_mm']:7.2f} mm | Max={m['Max_mm']:7.2f} mm")

    print("  [Square 2400×3618 mm]")
    print(fmt("1. Baseline EKF (UWB only)",    m_base_sq))
    print(fmt("2. EKF + SF (UWB + Odom/IMU)", m_sf_sq))
    print(fmt("3. KalmanNet (IEEE TSP 2022)",  m_knet_sq))
    print(fmt("4. SPaG-SF-EKF (Đề xuất)",     m_spag_sq))

    # ── [4] Quỹ đạo 2: Rectangle 8294×3609 mm ────────────────────────────────
    print(f"\n{SEP}")
    print("[4/4] Đánh giá trên Quỹ đạo 2: Rectangle 8294 × 3609 mm")
    print(SEP)
    cycles_rect, _ = load_cycles_with_features(
        Path("Data/Moving/Rectangle_315G2_8294x3609.csv"), anchors
    )
    lse_rect      = run_lse_tracking(cycles_rect, anchor_keys, anchors)
    init_pos_rect = lse_rect[0]

    pos_base_rect  = run_fusion_ekf(cycles_rect, anchor_keys, anchors, lse_rect, correction_model=None,       use_sf=False)
    pos_sf_rect    = run_fusion_ekf(cycles_rect, anchor_keys, anchors, lse_rect, correction_model=None,       use_sf=True)
    pos_knet_rect  = run_kalmannet_trajectory(knet_model, cycles_rect, anchor_keys, anchors, init_pos_rect)
    pos_spag_rect  = run_fusion_ekf(cycles_rect, anchor_keys, anchors, lse_rect, correction_model=spag_model, scaler=scaler, use_sf=True)

    m_base_rect = evaluate_trajectory_metrics(cycles_rect, pos_base_rect,  rect_info)
    m_sf_rect   = evaluate_trajectory_metrics(cycles_rect, pos_sf_rect,    rect_info)
    m_knet_rect = evaluate_trajectory_metrics(cycles_rect, pos_knet_rect,  rect_info)
    m_spag_rect = evaluate_trajectory_metrics(cycles_rect, pos_spag_rect,  rect_info)

    print("  [Rectangle 8294×3609 mm]")
    print(fmt("1. Baseline EKF (UWB only)",    m_base_rect))
    print(fmt("2. EKF + SF (UWB + Odom/IMU)", m_sf_rect))
    print(fmt("3. KalmanNet (IEEE TSP 2022)",  m_knet_rect))
    print(fmt("4. SPaG-SF-EKF (Đề xuất)",     m_spag_rect))

    # ── Lưu kết quả ──────────────────────────────────────────────────────────
    records = [
        {"Quỹ đạo": "Square 2400x3618mm",    "Phương pháp": "1. Baseline EKF (UWB only)",    "MAE (mm)": m_base_sq["MAE_mm"],  "RMSE (mm)": m_base_sq["RMSE_mm"],  "Max (mm)": m_base_sq["Max_mm"]},
        {"Quỹ đạo": "Square 2400x3618mm",    "Phương pháp": "2. EKF + SF (UWB + Odom/IMU)", "MAE (mm)": m_sf_sq["MAE_mm"],    "RMSE (mm)": m_sf_sq["RMSE_mm"],    "Max (mm)": m_sf_sq["Max_mm"]},
        {"Quỹ đạo": "Square 2400x3618mm",    "Phương pháp": "3. KalmanNet (IEEE TSP 2022)",  "MAE (mm)": m_knet_sq["MAE_mm"],  "RMSE (mm)": m_knet_sq["RMSE_mm"],  "Max (mm)": m_knet_sq["Max_mm"]},
        {"Quỹ đạo": "Square 2400x3618mm",    "Phương pháp": "4. SPaG-SF-EKF (Đề xuất)",     "MAE (mm)": m_spag_sq["MAE_mm"],  "RMSE (mm)": m_spag_sq["RMSE_mm"],  "Max (mm)": m_spag_sq["Max_mm"]},

        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "1. Baseline EKF (UWB only)",    "MAE (mm)": m_base_rect["MAE_mm"], "RMSE (mm)": m_base_rect["RMSE_mm"], "Max (mm)": m_base_rect["Max_mm"]},
        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "2. EKF + SF (UWB + Odom/IMU)", "MAE (mm)": m_sf_rect["MAE_mm"],   "RMSE (mm)": m_sf_rect["RMSE_mm"],   "Max (mm)": m_sf_rect["Max_mm"]},
        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "3. KalmanNet (IEEE TSP 2022)",  "MAE (mm)": m_knet_rect["MAE_mm"], "RMSE (mm)": m_knet_rect["RMSE_mm"], "Max (mm)": m_knet_rect["Max_mm"]},
        {"Quỹ đạo": "Rectangle 8294x3609mm", "Phương pháp": "4. SPaG-SF-EKF (Đề xuất)",     "MAE (mm)": m_spag_rect["MAE_mm"], "RMSE (mm)": m_spag_rect["RMSE_mm"], "Max (mm)": m_spag_rect["Max_mm"]},
    ]
    out_path = Path("result/Moving/SPaG_SF_Fusion/kalmannet_comparison.csv")
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"\n[+] Đã lưu kết quả tóm tắt vào: {out_path}")

    # ── Lưu chi tiết tọa độ quỹ đạo ước lượng (x, y) ──────────────────────────
    sq_dir = Path("result/Moving/SPaG_SF_Fusion/Square")
    sq_dir.mkdir(parents=True, exist_ok=True)
    df_sq_traj = pd.DataFrame({
        "time_sec": [(c["dt"] - cycles_sq[0]["dt"]).total_seconds() for c in cycles_sq],
        "Baseline_X": pos_base_sq[:, 0],   "Baseline_Y": pos_base_sq[:, 1],
        "SF_X": pos_sf_sq[:, 0],           "SF_Y": pos_sf_sq[:, 1],
        "KalmanNet_X": pos_knet_sq[:, 0],   "KalmanNet_Y": pos_knet_sq[:, 1],
        "SPaG_SF_X": pos_spag_sq[:, 0],    "SPaG_SF_Y": pos_spag_sq[:, 1],
    })
    sq_traj_path = sq_dir / "kalmannet_trajectory_estimates.csv"
    df_sq_traj.to_csv(sq_traj_path, index=False)
    print(f"[+] Đã lưu tọa độ quỹ đạo Square vào: {sq_traj_path}")

    rect_dir = Path("result/Moving/SPaG_SF_Fusion/Rectangle")
    rect_dir.mkdir(parents=True, exist_ok=True)
    df_rect_traj = pd.DataFrame({
        "time_sec": [(c["dt"] - cycles_rect[0]["dt"]).total_seconds() for c in cycles_rect],
        "Baseline_X": pos_base_rect[:, 0], "Baseline_Y": pos_base_rect[:, 1],
        "SF_X": pos_sf_rect[:, 0],         "SF_Y": pos_sf_rect[:, 1],
        "KalmanNet_X": pos_knet_rect[:, 0], "KalmanNet_Y": pos_knet_rect[:, 1],
        "SPaG_SF_X": pos_spag_rect[:, 0],  "SPaG_SF_Y": pos_spag_rect[:, 1],
    })
    rect_traj_path = rect_dir / "kalmannet_trajectory_estimates.csv"
    df_rect_traj.to_csv(rect_traj_path, index=False)
    print(f"[+] Đã lưu tọa độ quỹ đạo Rectangle vào: {rect_traj_path}")


if __name__ == "__main__":
    main()
