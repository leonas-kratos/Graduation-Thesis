#!/usr/bin/env python3
"""
engine.py
=========
Engine xử lý thời gian thực (Real-time Processing Engine) cho thuật toán đề xuất:
  1. TinyCNNNumpyEngine: Pure NumPy Inference cho mô hình Tiny 1D-CNN (<10k params).
  2. RealtimeFGOEKFTracker: Thuật toán định vị FGO-EKF chạy trực tuyến từng chu kỳ:
     - Tự động tìm vị trí ban đầu chu kỳ 0 bằng Multilateration Linear LSE (đã trừ CNN Bias).
     - Cập nhật Odometry Prediction từ vận tốc bánh xe và góc IMU (EKF prior).
     - Khử Range Bias b̂_i bằng Tiny 1D-CNN và tính trọng số NIS Gating / GDOP.
     - Tối ưu hóa phi tuyến Gauss-Newton trên đồ thị nhân tố cửa sổ trượt (Sliding-Window FGO).
     - Khớp 100% logic với thuật toán chuẩn đề xuất.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve


class TinyCNNNumpyEngine:
    """
    Bộ suy luận Pure NumPy Tiny 1D-CNN cho Range Bias Mitigation.
    Không phụ thuộc vào TensorFlow runtime -> Tối ưu cho hệ thống nhúng / thời gian thực.
    """
    def __init__(self, npz_path: str):
        data = np.load(npz_path)
        self.scaler_mean = data["scaler_mean"].astype(np.float32)
        self.scaler_scale = data["scaler_scale"].astype(np.float32)
        self.w_conv1 = data["w_conv1"].astype(np.float32)
        self.b_conv1 = data["b_conv1"].astype(np.float32)
        self.gamma_bn1 = data["gamma_bn1"].astype(np.float32)
        self.beta_bn1 = data["beta_bn1"].astype(np.float32)
        self.mean_bn1 = data["mean_bn1"].astype(np.float32)
        self.var_bn1 = data["var_bn1"].astype(np.float32)
        self.w_conv2 = data["w_conv2"].astype(np.float32)
        self.b_conv2 = data["b_conv2"].astype(np.float32)
        self.gamma_bn2 = data["gamma_bn2"].astype(np.float32)
        self.beta_bn2 = data["beta_bn2"].astype(np.float32)
        self.mean_bn2 = data["mean_bn2"].astype(np.float32)
        self.var_bn2 = data["var_bn2"].astype(np.float32)
        self.w_dense = data["w_dense"].astype(np.float32)
        self.b_dense = data["b_dense"].astype(np.float32)
        self.w_bias = data["w_bias"].astype(np.float32)
        self.b_bias = data["b_bias"].astype(np.float32)

    @staticmethod
    def _conv1d_same(x, w, b):
        L, C_in = x.shape
        K, _, C_out = w.shape
        pad_left = (K - 1) // 2
        pad_right = K - 1 - pad_left
        x_pad = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant")
        out = np.zeros((L, C_out), dtype=np.float32)
        for i in range(L):
            patch = x_pad[i:i + K]
            out[i] = np.sum(patch[:, :, None] * w, axis=(0, 1)) + b
        return out

    @staticmethod
    def _maxpool1d(x, pool_size=2):
        L, C = x.shape
        new_L = L // pool_size
        return x[:new_L * pool_size].reshape(new_L, pool_size, C).max(axis=1)

    @staticmethod
    def _batchnorm(x, gamma, beta, mean, var, eps=1e-3):
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    def predict_bias(self, raw_features_57d: np.ndarray) -> float:
        """
        Dự đoán sai số bias b̂ (mm) từ vector đặc trưng 57D (50 CIR + 7 PHY).
        """
        x = (raw_features_57d.astype(np.float32) - self.scaler_mean) / self.scaler_scale
        x = x.reshape(57, 1)

        # Block 1
        x = self._conv1d_same(x, self.w_conv1, self.b_conv1)
        x = self._batchnorm(x, self.gamma_bn1, self.beta_bn1, self.mean_bn1, self.var_bn1)
        x = np.maximum(x, 0.0)
        x = self._maxpool1d(x, 2)  # 57 -> 28

        # Block 2
        x = self._conv1d_same(x, self.w_conv2, self.b_conv2)
        x = self._batchnorm(x, self.gamma_bn2, self.beta_bn2, self.mean_bn2, self.var_bn2)
        x = np.maximum(x, 0.0)
        x = self._maxpool1d(x, 2)  # 28 -> 14

        # Dense
        flat = x.flatten()  # 14 * 32 = 448
        dense = np.maximum(flat @ self.w_dense + self.b_dense, 0.0)
        pred_b = float((dense @ self.w_bias + self.b_bias)[0])
        return pred_b


def solve_linear_lse_4anchors(anchors: dict, ranges_2d: dict, cnn_biases: dict = None) -> np.ndarray:
    """
    Multilateration tuyến tính (Linear LSE) dùng 4 anchor để tìm vị trí ban đầu (x, y) ngay tại chu kỳ 0.
    Khử Range Bias bằng CNN để loại bỏ hoàn toàn hiện tượng nhảy từ tâm phòng.
    """
    corr_ranges = {}
    for aid, r in ranges_2d.items():
        aid_clean = str(aid).lower()
        if aid_clean in anchors and r is not None and r > 10.0:
            b_hat = float(cnn_biases.get(aid, 0.0)) if cnn_biases else 0.0
            corr_ranges[aid_clean] = max(10.0, float(r) - b_hat)

    keys = list(corr_ranges.keys())
    if len(keys) < 3:
        pts = [anchors[k] for k in keys] if keys else list(anchors.values())
        return np.mean(pts, axis=0)

    A, b = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ki, kj = keys[i], keys[j]
            pi, pj = anchors[ki], anchors[kj]
            ri, rj = corr_ranges[ki], corr_ranges[kj]
            A.append([2.0 * (pj[0] - pi[0]), 2.0 * (pj[1] - pi[1])])
            b.append((ri**2 - rj**2) + (pj[0]**2 + pj[1]**2) - (pi[0]**2 + pi[1]**2))

    try:
        x_lin, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if not np.isnan(x_lin).any():
            return x_lin
    except Exception:
        pass
    return np.mean(list(anchors.values()), axis=0)


def build_and_solve_fgo(
    window_u,               # list tuple (v, deg, dt) trong cửa sổ W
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
    Gauss-Newton tối ưu đồ thị nhân tố qua cửa sổ trượt W bước (Chuẩn Paper/Code gốc).
    """
    W = len(window_states_prior)
    if W == 0:
        return np.array(window_states_prior)

    if Q_odom is None:
        Q_odom = np.eye(2) * 45.0

    Q_inv = np.linalg.inv(Q_odom + np.eye(2) * 1e-6)
    x = np.array(window_states_prior, dtype=np.float64).flatten()  # (2W,)
    OMEGA_PRIOR = np.eye(2) * (1.0 / 400.0)  # σ_prior ~ 20mm

    for _iter in range(n_iter):
        dim = 2 * W
        JtJ = np.zeros((dim, dim), dtype=np.float64)
        Jtr = np.zeros(dim, dtype=np.float64)

        for k in range(W):
            pos_k = x[2 * k:2 * k + 2]
            gdop_k = gdop_list[k] if gdop_list else 1.0

            # Prior factor
            xp = window_states_prior[k]
            e_prior = pos_k - xp
            JtJ[2 * k:2 * k + 2, 2 * k:2 * k + 2] += OMEGA_PRIOR
            Jtr[2 * k:2 * k + 2] += OMEGA_PRIOR @ e_prior

            # Odometry factor k -> k+1
            if k < W - 1:
                v, deg, dt = window_u[k]
                theta = -np.radians(deg)
                delta = np.array([v * np.cos(theta) * dt, v * np.sin(theta) * dt])

                pos_k1 = x[2 * (k + 1):2 * (k + 1) + 2]
                e_odom = pos_k1 - (pos_k + delta)

                v_scale = 1.0 + (abs(v) / 100.0)**2
                Qk_inv = Q_inv / v_scale
                JtJ[2 * k:2 * k + 2, 2 * k:2 * k + 2] += Qk_inv
                JtJ[2 * (k + 1):2 * (k + 1) + 2, 2 * (k + 1):2 * (k + 1) + 2] += Qk_inv
                JtJ[2 * k:2 * k + 2, 2 * (k + 1):2 * (k + 1) + 2] -= Qk_inv
                JtJ[2 * (k + 1):2 * (k + 1) + 2, 2 * k:2 * k + 2] -= Qk_inv
                Jtr[2 * k:2 * k + 2] -= Qk_inv @ e_odom
                Jtr[2 * (k + 1):2 * (k + 1) + 2] += Qk_inv @ e_odom

            # Ranging factors
            corr_ranges = corrected_ranges_list[k]
            cw = c_weights_list[k]
            p_los_dict = ai_plos_list[k]

            for aid in anchor_keys:
                if aid not in corr_ranges:
                    continue
                pa = anchors[aid]
                diff = pos_k - pa
                d = float(np.linalg.norm(diff))
                if d < 1e-4:
                    continue

                h_vec = diff / d
                z = corr_ranges[aid]
                e_r = z - d

                p_los = float(p_los_dict.get(aid, 0.5))
                los_factor = 1.0 / max(0.05, p_los)
                gdop_factor = max(1.0, gdop_k)**2
                cw_factor = 1.0 / max(0.02, cw.get(aid, 1.0))
                R_ik = R_base * los_factor * gdop_factor * cw_factor
                R_ik = min(R_ik, R_base * 400.0)

                omega_r = 1.0 / R_ik
                JtJ[2 * k:2 * k + 2, 2 * k:2 * k + 2] += omega_r * np.outer(h_vec, h_vec)
                Jtr[2 * k:2 * k + 2] -= omega_r * e_r * h_vec

        JtJ += np.eye(dim) * 1e-6
        try:
            dx = solve(JtJ, -Jtr, assume_a='sym')
        except Exception:
            dx = np.zeros(dim)

        step_norm = np.linalg.norm(dx)
        if step_norm > 500.0:
            dx = dx * (500.0 / step_norm)

        x = x + dx
        if step_norm < 0.1:
            break

    return x.reshape(W, 2)


class RealtimeFGOEKFTracker:
    """
    Thuật toán định vị FGO-EKF chạy trực tuyến (Online):
      - Cập nhật EKF Prior từ Odometry bánh xe và góc IMU.
      - Khử Range Bias b̂ dự đoán từ Tiny 1D-CNN.
      - Tầng Consensus kiểm định Chi-bình phương (NIS Gating) và GDOP.
      - Cửa sổ trượt W bước tối ưu hóa đồ thị nhân tố Gauss-Newton trực tuyến.
    """
    def __init__(self, anchors: dict, init_pos=None, window_size=10):
        self.anchors = {str(k).lower(): np.array(v[:2], dtype=np.float64) for k, v in anchors.items()}
        self.anchor_keys = sorted(list(self.anchors.keys()))
        self.window_size = window_size

        if init_pos is not None:
            self.state = np.array(init_pos, dtype=np.float64)
            self.initialized = True
        else:
            self.state = np.mean(list(self.anchors.values()), axis=0)
            self.initialized = False

        self.P = np.eye(2, dtype=np.float64) * 200.0
        self.Q_base = np.eye(2, dtype=np.float64) * 45.0
        self.R_base = 120.0**2
        self.CHI2_THRESH = 3.841

        # Buffer cửa sổ trượt
        self.buf_u = []        # (v, deg, dt)
        self.buf_priors = []   # EKF predicted states
        self.buf_corr_r = []   # corrected ranges
        self.buf_cw = []       # consensus weights
        self.buf_plos = []     # p_los
        self.buf_gdop = []     # gdop

        self.last_ts = None
        self.total_cycles = 0

    def compute_gdop(self, pos: np.ndarray) -> float:
        rows = []
        for aid in self.anchor_keys:
            pa = self.anchors[aid]
            diff = pos - pa
            d = np.linalg.norm(diff)
            if d > 1e-4:
                rows.append(diff / d)
        if len(rows) < 2:
            return 6.0
        H = np.array(rows)
        HtH = H.T @ H
        try:
            inv = np.linalg.inv(HtH + np.eye(2) * 1e-8)
            gdop = float(np.sqrt(np.trace(inv)))
            return min(gdop, 15.0)
        except Exception:
            return 6.0

    def step(self, ranges_2d: dict, robot_v: float = 0.0, robot_deg: float = 0.0,
             cnn_biases: dict = None, timestamp: float = None) -> tuple:
        t_start = time.perf_counter()
        now = time.time() if timestamp is None else timestamp
        dt = 0.05
        if self.last_ts is not None:
            dt_raw = now - self.last_ts
            if 0.005 < dt_raw < 0.5:
                dt = dt_raw
        self.last_ts = now

        # 0. Khởi tạo vị trí ban đầu bằng LSE nếu chưa có init_pos
        if not self.initialized:
            self.state = solve_linear_lse_4anchors(self.anchors, ranges_2d, cnn_biases)
            self.initialized = True

        # 1. EKF Predict
        v = float(robot_v) if robot_v is not None else 0.0
        deg = float(robot_deg) if robot_deg is not None else 0.0
        theta = -np.radians(deg)
        dx_odom = v * np.cos(theta) * dt
        dy_odom = v * np.sin(theta) * dt
        state_pred = self.state + np.array([dx_odom, dy_odom])

        Q_k = self.Q_base * (1.0 + (abs(v) / 100.0)**2)
        P_pred = self.P + Q_k

        # 2. CNN bias correction
        corrected_ranges = {}
        p_los_dict = {}
        for aid in self.anchor_keys:
            raw_r = float(ranges_2d.get(aid, 0.0))
            if cnn_biases and aid in cnn_biases:
                b_hat = float(cnn_biases[aid])
                corr_r = max(10.0, raw_r - b_hat)
            else:
                corr_r = max(10.0, raw_r)
            corrected_ranges[aid] = corr_r
            p_los_dict[aid] = 0.5

        # 3. GDOP
        gdop_k = self.compute_gdop(state_pred)

        # 4. NIS-based consensus weights
        c_weights = {}
        for aid in self.anchor_keys:
            pa = self.anchors[aid]
            dist = np.linalg.norm(state_pred - pa)
            if dist < 1e-4:
                c_weights[aid] = 1.0
                continue
            h_vec = (state_pred - pa) / dist
            H_row = h_vec.reshape(1, 2)
            z = corrected_ranges[aid]
            inn = z - dist
            S_sc = float((H_row @ P_pred @ H_row.T + self.R_base)[0, 0])
            nis = (inn**2) / max(1e-4, S_sc)
            c_weights[aid] = float(max(0.05, self.CHI2_THRESH / nis)) if nis > self.CHI2_THRESH else 1.0

        # Buffer đẩy vào cửa sổ
        self.buf_u.append((v, deg, dt))
        self.buf_priors.append(state_pred.copy())
        self.buf_corr_r.append(corrected_ranges)
        self.buf_cw.append(c_weights)
        self.buf_plos.append(p_los_dict)
        self.buf_gdop.append(gdop_k)

        # 5. FGO khi đủ W bước
        if len(self.buf_priors) >= self.window_size:
            W = self.window_size
            u_w = self.buf_u[-W:]
            pri_w = self.buf_priors[-W:]
            corr_w = self.buf_corr_r[-W:]
            cw_w = self.buf_cw[-W:]
            plos_w = self.buf_plos[-W:]
            gdop_w = self.buf_gdop[-W:]

            fgo_poses = build_and_solve_fgo(
                window_u=u_w,
                window_states_prior=pri_w,
                anchor_keys=self.anchor_keys,
                anchors=self.anchors,
                corrected_ranges_list=corr_w,
                c_weights_list=cw_w,
                ai_plos_list=plos_w,
                Q_odom=Q_k,
                R_base=self.R_base,
                gdop_list=gdop_w,
                n_iter=4
            )
            # Lấy pose cuối cửa sổ
            new_state = fgo_poses[-1].copy()

            # Soft correction
            innovation_fgo = new_state - state_pred
            inn_norm = float(np.linalg.norm(innovation_fgo))
            if inn_norm > 0.1:
                alpha = min(1.0, 50.0 / inn_norm)
                self.state = state_pred + alpha * innovation_fgo
            else:
                self.state = new_state

            self.P = P_pred * 0.7

            # Dọn buffer
            self.buf_u = self.buf_u[-(W - 1):]
            self.buf_priors = self.buf_priors[-(W - 1):]
            self.buf_corr_r = self.buf_corr_r[-(W - 1):]
            self.buf_cw = self.buf_cw[-(W - 1):]
            self.buf_plos = self.buf_plos[-(W - 1):]
            self.buf_gdop = self.buf_gdop[-(W - 1):]

        else:
            # Chưa đủ window: sequential EKF
            curr_state = state_pred.copy()
            curr_P = P_pred.copy()
            sorted_aids = sorted(self.anchor_keys, key=lambda a: c_weights[a], reverse=True)
            for aid in sorted_aids:
                pa = self.anchors[aid]
                pred_dist = float(np.linalg.norm(curr_state - pa))
                if pred_dist < 1e-4:
                    continue
                h_vec = (curr_state - pa) / pred_dist
                H_row = h_vec.reshape(1, 2)
                R_val = (self.R_base / max(1e-3, c_weights[aid])) * max(1.0, gdop_k)**2
                S_sc = float((H_row @ curr_P @ H_row.T + R_val)[0, 0])
                K_gain = (curr_P @ H_row.T / max(1e-4, S_sc)).flatten()
                y_inn = corrected_ranges[aid] - pred_dist
                curr_state = curr_state + K_gain * y_inn
                curr_P = (np.eye(2) - np.outer(K_gain, H_row)) @ curr_P
            self.state = curr_state
            self.P = curr_P

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self.total_cycles += 1

        info = {
            "cycle": self.total_cycles,
            "gdop": gdop_k,
            "weights": c_weights,
            "n_anchors": len(corrected_ranges),
            "dt": dt
        }
        return self.state.copy(), latency_ms, info
