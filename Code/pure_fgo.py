#!/usr/bin/env python3
"""
pure_fgo.py
===========
Pure Factor Graph Optimization (Thuần FGO - KHÔNG dùng bộ lọc Kalman EKF).

Nguyên lý:
  - Vẫn giữ nguyên tầng Deep Learning: Tiny 1D-CNN trích xuất đặc trưng CIR 50D + PHY 7D
    để bù trừ Range Bias b̂_i và phân loại p_LOS.
  - Vẫn sử dụng tính toán GDOP và NIS Gating để cân chỉnh ma trận trọng số thông tin (Information Matrix).
  - Hoàn toàn KHÔNG dùng EKF update: Không có phương trình Kalman Gain K, không covariance update P = (I - KH)P.
  - Tối ưu hóa đồng thời trên cửa sổ trượt Sliding Window W bước bằng thuật toán Gauss-Newton:
      x* = argmin Σ_k [ ||e_prior||²_Ωp + ||e_odom_k||²_Q_inv + Σ_i ||e_range_ik||²_R_inv ]
"""

import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve
from fgo_ekf import compute_gdop


def build_and_solve_pure_fgo(
    window_cycles,
    init_poses,             # initial guess cho W bước trong cửa sổ (shape: Wx2)
    anchor_keys,
    anchors,
    corrected_ranges_list,  # list các dict {aid: range} đã bù bias bằng CNN
    c_weights_list,         # list các dict {aid: weight} từ NIS/chi-square
    p_los_list,             # list các dict {aid: p_los} từ CNN
    prior_pose=None,        # pose chuẩn bị trước đó để ghim mỏ neo đầu cửa sổ
    prior_omega=None,       # ma trận thông tin prior
    Q_odom=None,
    R_base=120.0**2,
    gdop_list=None,
    n_iter=5,
):
    """
    Gauss-Newton tối ưu hóa đồ thị nhân tố thuần túy cho cửa sổ trượt W bước.
    Hoàn toàn không có cập nhật Kalman Filter.
    """
    W = len(window_cycles)
    if W == 0:
        return np.array(init_poses)

    if Q_odom is None:
        Q_odom = np.eye(2) * 35.0

    Q_inv = np.linalg.inv(Q_odom + np.eye(2) * 1e-6)
    x = np.array(init_poses, dtype=np.float64).flatten()  # shape (2W,)

    if prior_omega is None:
        # Độ tin cậy của prior mỏ neo ở đầu cửa sổ (~15mm)
        prior_omega = np.eye(2) * (1.0 / 225.0)

    for _iter in range(n_iter):
        dim = 2 * W
        JtJ = np.zeros((dim, dim), dtype=np.float64)
        Jtr = np.zeros(dim, dtype=np.float64)

        # ── 1. Factor 1: Prior tại nút đầu cửa sổ (Marginalized Prior) ─────
        # Ràng buộc nút x_0 với pose ước lượng tốt nhất của chu kỳ trước đó
        p0_target = prior_pose if prior_pose is not None else init_poses[0]
        e_prior = x[0:2] - p0_target
        JtJ[0:2, 0:2] += prior_omega
        Jtr[0:2]       += prior_omega @ e_prior

        # ── 2. Xây dựng các nhân tố Odometry & Ranging cho từng bước ────────
        for k in range(W):
            pos_k = x[2*k:2*k+2]
            gdop_k = gdop_list[k] if gdop_list else 1.0

            # ── Nhân tố Odometry giữa k và k+1 ──────────────────────────────
            if k < W - 1:
                c = window_cycles[k]
                dt = (window_cycles[k+1]["dt"] - c["dt"]).total_seconds()
                if dt <= 0 or dt > 0.5:
                    dt = 0.05
                v   = float(c["robot_V"])   if pd.notnull(c.get("robot_V"))   else 0.0
                deg = float(c["robot_deg"]) if pd.notnull(c.get("robot_deg")) else 0.0
                theta = -np.radians(deg)
                delta = np.array([v * np.cos(theta) * dt,
                                  v * np.sin(theta) * dt])

                pos_k1 = x[2*(k+1):2*(k+1)+2]
                e_odom = pos_k1 - (pos_k + delta)

                v_scale = 1.0 + (v / 100.0)**2
                Qk_inv = Q_inv / v_scale

                JtJ[2*k:2*k+2,         2*k:2*k+2]         += Qk_inv
                JtJ[2*(k+1):2*(k+1)+2, 2*(k+1):2*(k+1)+2] += Qk_inv
                JtJ[2*k:2*k+2,         2*(k+1):2*(k+1)+2] -= Qk_inv
                JtJ[2*(k+1):2*(k+1)+2, 2*k:2*k+2]         -= Qk_inv
                Jtr[2*k:2*k+2]         -= Qk_inv @ e_odom
                Jtr[2*(k+1):2*(k+1)+2] += Qk_inv @ e_odom

            # ── Nhân tố đo cự ly UWB tại bước k (với range đã bù CNN) ────────
            corr_ranges = corrected_ranges_list[k]
            cw_dict     = c_weights_list[k]
            plos_dict   = p_los_list[k]

            for aid in anchor_keys:
                pa = anchors[aid]
                diff = pos_k - pa
                d = float(np.linalg.norm(diff))
                if d < 1e-4:
                    continue

                h_vec = diff / d
                z = corr_ranges[aid]
                e_r = z - d

                p_los = float(plos_dict.get(aid, 0.5))
                cw = float(cw_dict.get(aid, 1.0))

                # Hiệp phương sai thích nghi R theo GDOP, p_LOS và NIS weight
                los_factor = 1.0 / max(0.05, p_los)
                gdop_factor = max(1.0, gdop_k)**2
                cw_factor = 1.0 / max(0.05, cw)

                R_ik = R_base * los_factor * gdop_factor * cw_factor
                R_ik = min(R_ik, R_base * 300.0)

                omega_r = 1.0 / R_ik

                JtJ[2*k:2*k+2, 2*k:2*k+2] += omega_r * np.outer(h_vec, h_vec)
                Jtr[2*k:2*k+2]             -= omega_r * e_r * h_vec

        # Regularization nhỏ để tránh suy biến ma trận
        JtJ += np.eye(dim) * 1e-6

        try:
            dx = solve(JtJ, -Jtr, assume_a='sym')
        except Exception:
            dx = np.zeros(dim)

        step_norm = np.linalg.norm(dx)
        if step_norm > 300.0:
            dx = dx * (300.0 / step_norm)

        x = x + dx
        if step_norm < 0.05:
            break

    return x.reshape(W, 2)


def run_pure_fgo_tracking(
    cycles,
    anchor_keys,
    anchors,
    init_pos,
    model=None,
    scaler=None,
    window_size=10,
    n_gn_iter=4,
    R_base=120.0**2,
    use_gdop=True,
):
    """
    Tracking hoàn toàn bằng Pure FGO (KHÔNG EKF).
    - Sử dụng mô hình Deep Learning Tiny 1D-CNN bù bias và trích xuất p_LOS.
    - Cửa sổ trượt Sliding Window giải tối ưu hóa đồng thời các nút.
    """
    # ── 1. Batch CNN Range Bias Correction ──────────────────────────────────
    ai_bias_dict = {}
    ai_plos_dict = {}
    if model is not None and scaler is not None:
        flat_feats = []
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
            b_preds = preds
            cls_preds = np.full((len(b_preds), 1), 0.5, dtype=np.float32)

        for idx, pair in enumerate(cycle_aid_pairs):
            ai_bias_dict[pair] = float(b_preds[idx][0])
            cp = cls_preds[idx]
            ai_plos_dict[pair] = float(cp[0]) if len(cp) >= 1 else 0.5

    # ── 2. Sequential Sliding Window Pure-FGO ────────────────────────────────
    curr_state = np.array(init_pos, dtype=np.float64)
    positions = []

    buf_cycles = []
    buf_corr_ranges = []
    buf_cw = []
    buf_plos = []
    buf_gdop = []
    buf_poses = []

    CHI2_THRESH = 3.841

    for k in range(len(cycles)):
        dt = 0.05
        if k > 0:
            dt_raw = (cycles[k]["dt"] - cycles[k-1]["dt"]).total_seconds()
            if 0.01 < dt_raw < 0.5:
                dt = dt_raw

        v = float(cycles[k]["robot_V"]) if pd.notnull(cycles[k].get("robot_V")) else 0.0
        deg = float(cycles[k]["robot_deg"]) if pd.notnull(cycles[k].get("robot_deg")) else 0.0
        theta = -np.radians(deg)
        delta_odom = np.array([v * np.cos(theta) * dt, v * np.sin(theta) * dt])

        # Prediction thuần túy từ Odometry làm initial guess
        curr_guess = curr_state + delta_odom

        # Cự ly sau khi bù bias bằng Tiny CNN
        corr_ranges = {}
        plos_dict = {}
        for aid in anchor_keys:
            raw_r = cycles[k]["ranges_2d"][aid]
            if model is not None and scaler is not None:
                b_hat = ai_bias_dict[(k, aid)]
                corr_ranges[aid] = max(10.0, raw_r - b_hat)
                plos_dict[aid] = ai_plos_dict[(k, aid)]
            else:
                corr_ranges[aid] = raw_r
                plos_dict[aid] = 0.5

        gdop_k = compute_gdop(curr_guess, anchor_keys, anchors) if use_gdop else 1.0

        # Trọng số đồng thuận NIS từ residual đo lường
        cw_k = {}
        for aid in anchor_keys:
            pa = anchors[aid]
            dist = np.linalg.norm(curr_guess - pa)
            if dist < 1e-4:
                cw_k[aid] = 1.0
                continue
            inn = corr_ranges[aid] - dist
            # Chi-square gating đơn giản dựa trên R_base
            nis = (inn**2) / R_base
            cw_k[aid] = float(max(0.05, CHI2_THRESH / nis)) if nis > CHI2_THRESH else 1.0

        buf_cycles.append(cycles[k])
        buf_corr_ranges.append(corr_ranges)
        buf_cw.append(cw_k)
        buf_plos.append(plos_dict)
        buf_gdop.append(gdop_k)
        buf_poses.append(curr_guess.copy())

        if len(buf_cycles) >= window_size:
            W = window_size
            cyc_w   = buf_cycles[-W:]
            corr_w  = buf_corr_ranges[-W:]
            cw_w    = buf_cw[-W:]
            plos_w  = buf_plos[-W:]
            gdop_w  = buf_gdop[-W:]
            guess_w = buf_poses[-W:]

            # Prior pose là nút x_0 lấy từ pose đã giải trước đó
            prior_anchor_pose = buf_poses[-W]

            optimized_poses = build_and_solve_pure_fgo(
                window_cycles=cyc_w,
                init_poses=guess_w,
                anchor_keys=anchor_keys,
                anchors=anchors,
                corrected_ranges_list=corr_w,
                c_weights_list=cw_w,
                p_los_list=plos_w,
                prior_pose=prior_anchor_pose,
                prior_omega=np.eye(2) * (1.0 / 250.0),
                Q_odom=np.eye(2) * 40.0,
                R_base=R_base,
                gdop_list=gdop_w,
                n_iter=n_gn_iter,
            )

            curr_state = optimized_poses[-1].copy()

            # Trượt buffer
            buf_cycles      = buf_cycles[-(W-1):]
            buf_corr_ranges = buf_corr_ranges[-(W-1):]
            buf_cw          = buf_cw[-(W-1):]
            buf_plos        = buf_plos[-(W-1):]
            buf_gdop        = buf_gdop[-(W-1):]
            buf_poses       = [optimized_poses[i].copy() for i in range(1, W)]
        else:
            # Khi chưa đủ W bước đầu
            optimized_poses = build_and_solve_pure_fgo(
                window_cycles=buf_cycles,
                init_poses=buf_poses,
                anchor_keys=anchor_keys,
                anchors=anchors,
                corrected_ranges_list=buf_corr_ranges,
                c_weights_list=buf_cw,
                p_los_list=buf_plos,
                prior_pose=init_pos,
                prior_omega=np.eye(2) * (1.0 / 100.0),
                Q_odom=np.eye(2) * 40.0,
                R_base=R_base,
                gdop_list=buf_gdop,
                n_iter=n_gn_iter,
            )
            curr_state = optimized_poses[-1].copy()

        positions.append(curr_state.copy())

    return np.array(positions)
