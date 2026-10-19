#!/usr/bin/env python3
"""
fgo_ekf.py
==========
FGO-EKF: Factor Graph Optimization + Extended Kalman Filter
Kiến trúc đồ thị nhân tố kết hợp EKF và học sâu.

Kiến trúc FGO-EKF:
  1. Tầng CNN: Tiny 1D-CNN <10k params
     - Ước lượng Range Bias b̂_i (Huber Loss)
     - Phân loại p_LOS (LOS vs NLOS)

  2. Tầng Factor Graph Optimization:
     Xây đồ thị nhân tố qua cửa sổ trượt W bước (mặc định W=5):
     ┌─────────────────────────────────────────────────────────┐
     │  Factor 1 – Prior: p(x_0) từ EKF prediction            │
     │  Factor 2 – Odometry: p(x_k | x_{k-1}, u_k)           │
     │  Factor 3 – Ranging: p(z_ik | x_k) cho mỗi anchor i   │
     │  Factor 4 – GDOP weight: σ_i² = f(GDOP, p_LOS, NIS)   │
     └─────────────────────────────────────────────────────────┘
     Tối ưu bằng Gauss-Newton (không cần thư viện GTSAM/g2o):
       x* = argmin Σ_k [ ||e_odom_k||²_Q + Σ_i ||e_range_ik||²_R ]
     Linearize: J^T J Δx = -J^T r  →  Δx = -(J^T J)^{-1} J^T r

  3. Tầng EKF song song:
     - Chạy EKF truyền thống để tạo prior tốt cho FGO
     - Sau FGO, cập nhật lại state EKF từ kết quả FGO (hybrid)

  4. GDOP (Geometric Dilution of Precision):
     GDOP = sqrt(trace((H^T H)^{-1}))
     Dùng để tự động điều chỉnh σ đo lường:
       R_i = σ_i²_base × GDOP² × (1/p_LOS_i) × NLOS_penalty_i

  Ưu điểm của FGO-EKF:
  - Tối ưu ĐỒNG THỜI W bước thay vì update tuần tự từng anchor
  - Không tích lũy linearization error
  - GDOP weighting đúng nguyên lý trắc địa
  - Robust với NLOS vì NIS gating tác động toàn cục trong window
"""

import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve


# ─────────────────────────────────────────────────────────────────────────────
# GDOP
# ─────────────────────────────────────────────────────────────────────────────

def compute_gdop(pos, anchor_keys, anchors):
    """
    Tính GDOP (Geometric Dilution of Precision) tại vị trí pos.
    GDOP = sqrt(trace((H^T H)^{-1}))
    H là ma trận hướng đơn vị từ pos tới từng anchor.

    Giá trị GDOP nhỏ = geometry tốt (anchors phân tán đều).
    GDOP > 6: geometry xấu, tăng R đo lường mạnh.
    """
    rows = []
    for aid in anchor_keys:
        pa = anchors[aid]
        diff = pos - pa
        d = np.linalg.norm(diff)
        if d < 1e-4:
            continue
        rows.append(diff / d)
    if len(rows) < 2:
        return 6.0  # fallback xấu
    H = np.array(rows)          # shape (n_anchors, 2)
    HtH = H.T @ H              # shape (2, 2)
    try:
        inv = np.linalg.inv(HtH + np.eye(2) * 1e-8)
        gdop = float(np.sqrt(np.trace(inv)))
        return min(gdop, 20.0)  # clip để tránh numerical explosion
    except Exception:
        return 6.0


# ─────────────────────────────────────────────────────────────────────────────
# Factor Graph Optimization (Gauss-Newton, sliding window W)
# ─────────────────────────────────────────────────────────────────────────────

def build_and_solve_fgo(
    window_cycles,          # list các cycle trong cửa sổ
    window_states_prior,    # list np.array(2,) – prior từ EKF cho mỗi bước
    anchor_keys,
    anchors,
    corrected_ranges_list,  # list dict {aid: range} đã sửa bias CNN
    c_weights_list,         # list dict {aid: weight} từ NIS/GDOP
    ai_plos_list,           # list dict {aid: p_los}
    Q_odom=None,            # ma trận nhiễu odometry (2×2)
    R_base=120.0**2,
    gdop_list=None,         # list float GDOP
    n_iter=4,               # số vòng lặp Gauss-Newton
):
    """
    Gauss-Newton tối ưu đồ thị nhân tố qua cửa sổ trượt W bước.

    Biến tối ưu: x = [x_0, y_0, x_1, y_1, ..., x_{W-1}, y_{W-1}]  shape (2W,)

    Nhân tố:
      - Prior factor tại mỗi bước k:
          e_prior_k = x_k - x_k_prior    (trọng số Ω_prior = P_prior^{-1})
      - Odometry factor k→k+1:
          e_odom_k = x_{k+1} - (x_k + Δ_k)   (trọng số Q^{-1})
      - Ranging factor anchor i tại bước k:
          e_range_ik = z_ik - ||x_k - p_i||   (trọng số R_ik^{-1})

    Returns: np.array shape (W, 2) – tọa độ tối ưu cho từng bước
    """
    W = len(window_cycles)
    if W == 0:
        return np.array(window_states_prior)

    if Q_odom is None:
        Q_odom = np.eye(2) * 45.0

    Q_inv = np.linalg.inv(Q_odom + np.eye(2) * 1e-6)

    # Khởi tạo từ prior EKF
    x = np.array(window_states_prior, dtype=np.float64).flatten()  # (2W,)

    # Trọng số prior (không quá mạnh để FGO có tự do điều chỉnh)
    OMEGA_PRIOR = np.eye(2) * (1.0 / 400.0)  # σ_prior ~ 20mm

    for _iter in range(n_iter):
        dim = 2 * W
        JtJ = np.zeros((dim, dim), dtype=np.float64)
        Jtr = np.zeros(dim, dtype=np.float64)

        for k in range(W):
            pos_k = x[2*k:2*k+2]
            gdop_k = gdop_list[k] if gdop_list else 1.0

            # ── Prior factor ─────────────────────────────────────────────────
            xp = window_states_prior[k]
            e_prior = pos_k - xp           # (2,)
            # J_prior = I (2×2) at block (k, k)
            JtJ[2*k:2*k+2, 2*k:2*k+2] += OMEGA_PRIOR
            Jtr[2*k:2*k+2]             += OMEGA_PRIOR @ e_prior

            # ── Odometry factor k→k+1 ────────────────────────────────────────
            if k < W - 1:
                c = window_cycles[k]
                dt = (window_cycles[k+1]["dt"] - c["dt"]).total_seconds()
                if dt <= 0 or dt > 0.5:
                    dt = 0.05
                v   = float(c["robot_V"])   if pd.notnull(c.get("robot_V"))  else 0.0
                deg = float(c["robot_deg"]) if pd.notnull(c.get("robot_deg")) else 0.0
                theta = -np.radians(deg)
                delta = np.array([v * np.cos(theta) * dt,
                                  v * np.sin(theta) * dt])

                pos_k1 = x[2*(k+1):2*(k+1)+2]
                e_odom = pos_k1 - (pos_k + delta)   # (2,)

                # Blocks (k,k), (k,k+1), (k+1,k), (k+1,k+1)
                v_scale = 1.0 + (v / 100.0)**2
                Qk_inv = Q_inv / v_scale
                JtJ[2*k:2*k+2,     2*k:2*k+2]     += Qk_inv
                JtJ[2*(k+1):2*(k+1)+2, 2*(k+1):2*(k+1)+2] += Qk_inv
                JtJ[2*k:2*k+2,     2*(k+1):2*(k+1)+2] -= Qk_inv
                JtJ[2*(k+1):2*(k+1)+2, 2*k:2*k+2] -= Qk_inv
                Jtr[2*k:2*k+2]         -= Qk_inv @ e_odom
                Jtr[2*(k+1):2*(k+1)+2] += Qk_inv @ e_odom

            # ── Ranging factors ──────────────────────────────────────────────
            corr_ranges = corrected_ranges_list[k]
            cw          = c_weights_list[k]
            p_los_dict  = ai_plos_list[k]

            for aid in anchor_keys:
                pa = anchors[aid]
                diff = pos_k - pa
                d = float(np.linalg.norm(diff))
                if d < 1e-4:
                    continue

                h_vec = diff / d                 # Jacobian hàng (2,)
                z = corr_ranges[aid]
                e_r = z - d                      # scalar residual

                # Adaptive R: GDOP × LOS confidence × NIS weight
                p_los = float(p_los_dict.get(aid, 0.5))
                los_factor = 1.0 / max(0.05, p_los)   # NLOS → tăng R
                gdop_factor = max(1.0, gdop_k)**2
                cw_factor = 1.0 / max(0.02, cw[aid])  # NIS outlier → tăng R
                R_ik = R_base * los_factor * gdop_factor * cw_factor
                R_ik = min(R_ik, R_base * 400.0)      # clip

                omega_r = 1.0 / R_ik               # scalar information

                # Tích lũy: J^T Omega J và J^T Omega e
                JtJ[2*k:2*k+2, 2*k:2*k+2] += omega_r * np.outer(h_vec, h_vec)
                Jtr[2*k:2*k+2]             -= omega_r * e_r * h_vec

        # Tikhonov regularization nhỏ
        JtJ += np.eye(dim) * 1e-6

        # Gauss-Newton step: JtJ Δx = -Jtr  →  Δx = solve(JtJ, -Jtr)
        try:
            dx = solve(JtJ, -Jtr, assume_a='sym')
        except Exception:
            dx = np.zeros(dim)

        # Damping để ổn định
        step_norm = np.linalg.norm(dx)
        if step_norm > 500.0:
            dx = dx * (500.0 / step_norm)

        x = x + dx

        if step_norm < 0.1:
            break

    return x.reshape(W, 2)


# ─────────────────────────────────────────────────────────────────────────────
# Main FGO-EKF tracking loop
# ─────────────────────────────────────────────────────────────────────────────

def run_fgoekf_tracking(
    cycles,
    anchor_keys,
    anchors,
    init_pos,
    model=None,
    scaler=None,
    window_size=10,         # W: kích thước cửa sổ trượt FGO (chuẩn tối ưu W=10)
    n_gn_iter=4,            # số vòng lặp Gauss-Newton
    R_base=120.0**2,
    use_gdop=True,
):
    """
    FGO-EKF sliding window tracker.

    Luồng chính:
      Với mỗi bước k:
        1. EKF Predict (odometry prior)
        2. CNN inference (batch)
        3. GDOP tính tại state hiện tại
        4. NIS/consensus weight
        5. Khi đủ W bước → FGO optimize toàn cửa sổ
        6. Lấy pose cuối window làm state mới, cập nhật P_EKF từ FGO covariance

    Returns: np.array shape (N, 2)
    """
    state = np.array(init_pos, dtype=np.float64)
    P     = np.eye(2, dtype=np.float64) * 200.0
    Q_base = np.eye(2, dtype=np.float64) * 45.0

    # ── Batch CNN inference ────────────────────────────────────────────────
    ai_bias_dict  = {}
    ai_plos_dict  = {}
    ai_probs_dict = {}

    if model is not None and scaler is not None:
        flat_feats      = []
        cycle_aid_pairs = []
        for k in range(len(cycles)):
            for aid in anchor_keys:
                flat_feats.append(cycles[k]["features"][aid])
                cycle_aid_pairs.append((k, aid))
        flat_scaled = scaler.transform(np.array(flat_feats, dtype=np.float32))
        preds = model.predict(flat_scaled, batch_size=1024, verbose=0)
        if isinstance(preds, (list, tuple)):
            b_preds, cls_preds = preds[0], preds[1]
        else:
            b_preds  = preds
            cls_preds = np.full((len(b_preds), 1), 0.5, dtype=np.float32)
        for idx, pair in enumerate(cycle_aid_pairs):
            ai_bias_dict[pair] = float(b_preds[idx][0])
            cp = cls_preds[idx]
            if len(cp) >= 3:
                ai_probs_dict[pair] = np.array([float(cp[0]), float(cp[1]), float(cp[2])], dtype=np.float32)
                ai_plos_dict[pair]  = float(cp[0])
            elif len(cp) == 1:
                pl = float(cp[0])
                ai_probs_dict[pair] = np.array([pl, (1-pl)*0.5, (1-pl)*0.5], dtype=np.float32)
                ai_plos_dict[pair]  = pl
            else:
                ai_probs_dict[pair] = np.array([0.5, 0.25, 0.25], dtype=np.float32)
                ai_plos_dict[pair]  = 0.5

    # ── Buffer cửa sổ trượt ─────────────────────────────────────────────────
    buf_cycles    = []
    buf_priors    = []   # EKF predicted states
    buf_corr_r    = []   # corrected ranges per step
    buf_cw        = []   # consensus weights per step
    buf_plos      = []   # p_los per step
    buf_gdop      = []   # GDOP per step

    positions = []       # output (dùng EKF khi chưa đủ window, FGO sau đó)

    CHI2_THRESH = 3.841  # NIS gating 95%

    for k in range(len(cycles)):
        # ── 1. EKF Predict ──────────────────────────────────────────────────
        dt = 0.05
        if k > 0:
            dt_raw = (cycles[k]["dt"] - cycles[k-1]["dt"]).total_seconds()
            if 0.01 < dt_raw < 0.5:
                dt = dt_raw

        v   = 0.0
        deg = 0.0
        if pd.notnull(cycles[k].get("robot_V")):
            v = float(cycles[k]["robot_V"])
        if pd.notnull(cycles[k].get("robot_deg")):
            deg = float(cycles[k]["robot_deg"])

        theta = -np.radians(deg)
        dx_odom = v * np.cos(theta) * dt
        dy_odom = v * np.sin(theta) * dt
        state_pred = state + np.array([dx_odom, dy_odom])
        Q_k = Q_base * (1.0 + (v / 100.0)**2)
        P_pred = P + Q_k

        # ── 2. CNN bias correction ───────────────────────────────────────────
        corrected_ranges = {}
        p_los_dict       = {}
        for aid in anchor_keys:
            raw_r = cycles[k]["ranges_2d"][aid]
            if model is not None and scaler is not None:
                b_hat = ai_bias_dict[(k, aid)]
                corr_r = raw_r - b_hat
                corrected_ranges[aid] = max(10.0, corr_r)
                p_los_dict[aid]       = ai_plos_dict[(k, aid)]
            else:
                corrected_ranges[aid] = raw_r
                p_los_dict[aid]       = 0.5

        # ── 3. GDOP ─────────────────────────────────────────────────────────
        gdop_k = compute_gdop(state_pred, anchor_keys, anchors) if use_gdop else 1.0

        # ── 4. NIS-based consensus weights ──────────────────────────────────
        c_weights = {}
        for aid in anchor_keys:
            pa   = anchors[aid]
            dist = np.linalg.norm(state_pred - pa)
            if dist < 1e-4:
                c_weights[aid] = 1.0
                continue
            h_vec = (state_pred - pa) / dist
            H_row = h_vec.reshape(1, 2)
            z     = corrected_ranges[aid]
            inn   = z - dist
            S_sc  = float((H_row @ P_pred @ H_row.T + R_base)[0, 0])
            nis   = (inn**2) / max(1e-4, S_sc)
            c_weights[aid] = float(max(0.05, CHI2_THRESH / nis)) if nis > CHI2_THRESH else 1.0

        # ── Buffer đẩy vào cửa sổ ───────────────────────────────────────────
        buf_cycles.append(cycles[k])
        buf_priors.append(state_pred.copy())
        buf_corr_r.append(corrected_ranges)
        buf_cw.append(c_weights)
        buf_plos.append(p_los_dict)
        buf_gdop.append(gdop_k)

        # ── 5. FGO khi đủ W bước ─────────────────────────────────────────────
        if len(buf_cycles) >= window_size:
            # Trim buffer về đúng W
            W = window_size
            cyc_w  = buf_cycles[-W:]
            pri_w  = buf_priors[-W:]
            corr_w = buf_corr_r[-W:]
            cw_w   = buf_cw[-W:]
            plos_w = buf_plos[-W:]
            gdop_w = buf_gdop[-W:]

            # Giải FGO
            fgo_poses = build_and_solve_fgo(
                window_cycles        = cyc_w,
                window_states_prior  = pri_w,
                anchor_keys          = anchor_keys,
                anchors              = anchors,
                corrected_ranges_list = corr_w,
                c_weights_list       = cw_w,
                ai_plos_list         = plos_w,
                Q_odom               = Q_k,
                R_base               = R_base,
                gdop_list            = gdop_w,
                n_iter               = n_gn_iter,
            )

            # Lấy pose cuối cửa sổ
            state = fgo_poses[-1].copy()

            # ── 6. Cập nhật P_EKF từ FGO Hessian (approx) ──────────────────
            # Hessian FGO ≈ J^T Ω J → covariance ≈ inverse block cuối
            # Approximate bằng EKF update đơn giản từ state FGO
            innovation_fgo = state - state_pred
            inn_norm = float(np.linalg.norm(innovation_fgo))
            if inn_norm > 0.1:
                alpha = min(1.0, 50.0 / inn_norm)  # soft correction
                state = state_pred + alpha * innovation_fgo
            P = P_pred * 0.7   # FGO đã tối ưu toàn cửa sổ → P giảm

            # Dọn buffer (sliding: giữ W-1 phần tử cũ)
            buf_cycles  = buf_cycles[-(W-1):]
            buf_priors  = buf_priors[-(W-1):]
            buf_corr_r  = buf_corr_r[-(W-1):]
            buf_cw      = buf_cw[-(W-1):]
            buf_plos    = buf_plos[-(W-1):]
            buf_gdop    = buf_gdop[-(W-1):]

        else:
            # Chưa đủ window: dùng EKF sequential update
            state = state_pred.copy()
            P     = P_pred.copy()
            sorted_aids = sorted(anchor_keys, key=lambda a: c_weights[a], reverse=True)
            for aid in sorted_aids:
                pa        = anchors[aid]
                pred_dist = float(np.linalg.norm(state - pa))
                if pred_dist < 1e-4:
                    continue
                h_vec = (state - pa) / pred_dist
                H_row = h_vec.reshape(1, 2)
                R_k   = R_base / max(1e-3, c_weights[aid])
                inn   = corrected_ranges[aid] - pred_dist
                S     = (H_row @ P @ H_row.T + R_k)
                K     = P @ H_row.T / S[0, 0]
                state = state + (K * inn).flatten()
                P     = (np.eye(2) - K @ H_row) @ P

        positions.append(state.copy())

    return np.array(positions)


if __name__ == "__main__":
    import subprocess
    print("[*] Chạy đánh giá FGO-EKF thông qua run_fgoekf_evaluation.py...")
    subprocess.run([sys.executable, "run_fgoekf_evaluation.py"])

