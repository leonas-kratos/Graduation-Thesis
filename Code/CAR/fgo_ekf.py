#!/usr/bin/env python3
"""
fgo_ekf.py  (v2 – corrected)
=============================
FGO-EKF: Factor Graph Optimization + Extended Kalman Filter

Các lỗi nguyên lý đã sửa so với v1:
  1. OMEGA_PRIOR cứng hằng số → dùng P_pred⁻¹ (information từ EKF thực)
     Lý do: prior phải phản ánh uncertainty thực của EKF, không phải hằng số
     tùy chọn. Prior quá cứng khiến GN hội tụ ngay vòng 1 về EKF, bỏ qua
     toàn bộ thông tin ranging trong window.

  2. Soft-correction cắt kết quả FGO bị bỏ
     Lý do: FGO đã tối ưu MAP đầy đủ trên window. Kéo nó về state_pred là
     phủ nhận kết quả tối ưu. Nếu FGO lệch rất xa thì là vấn đề của prior
     hoặc ranging, không nên hack ở đây.

  3. P = P_pred * 0.7 (heuristic) → lấy block cuối của (J^T Ω J)⁻¹
     Lý do: covariance sau FGO là Cramér-Rao bound của window tối ưu,
     không phải P_pred nhân hằng số.

  4. Dấu Jtr odometry viết nhất quán với convention e = f(x) − 0
     (thay vì hai lần đảo dấu triệt tiêu nhau như v1)

Kiến trúc FGO-EKF:
  1. Tầng CNN: Tiny 1D-CNN <10k params
     - Ước lượng Range Bias b̂_i (Huber Loss)
     - Phân loại p_LOS (LOS vs NLOS)

  2. Tầng Factor Graph Optimization:
     Xây đồ thị nhân tố qua cửa sổ trượt W bước:
     ┌─────────────────────────────────────────────────────────┐
     │  Factor 1 – Prior:    e_k  = x_k − x̄_k,  Ω = P_k⁻¹  │
     │  Factor 2 – Odometry: e_k  = x_{k+1} − (x_k + δ_k)   │
     │  Factor 3 – Ranging:  e_ik = z_ik − ||x_k − p_i||     │
     └─────────────────────────────────────────────────────────┘
     Convention dấu nhất quán:
       residual r_j = e_j  (dương khi state lệch dương)
       gradient  g  = Σ_j J_j^T Ω_j r_j
       normal eq:   (J^T Ω J) Δx = −g   →  Δx = −(J^T Ω J)⁻¹ g

  3. Tầng EKF song song:
     - EKF Predict cung cấp (x̄_k, P_k) làm prior cho FGO
     - Sau FGO: state ← pose cuối window, P ← block cuối Hessian⁻¹

  4. GDOP weighting: R_ik = R_base × GDOP² × (1/p_LOS) × NIS_scale
"""

import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve, LinAlgError


# ─────────────────────────────────────────────────────────────────────────────
# GDOP
# ─────────────────────────────────────────────────────────────────────────────

def compute_gdop(pos: np.ndarray, anchor_keys, anchors) -> float:
    """
    GDOP = sqrt(trace((H^T H)^{-1}))
    H: ma trận unit-direction từ pos đến từng anchor, shape (n, 2).
    """
    rows = []
    for aid in anchor_keys:
        pa   = anchors[aid]
        diff = pos - pa
        d    = np.linalg.norm(diff)
        if d < 1e-4:
            continue
        rows.append(diff / d)

    if len(rows) < 2:
        return 6.0

    H   = np.array(rows)               # (n, 2)
    HtH = H.T @ H                      # (2, 2)
    try:
        inv  = np.linalg.inv(HtH + np.eye(2) * 1e-8)
        gdop = float(np.sqrt(np.trace(inv)))
        return min(gdop, 20.0)
    except Exception:
        return 6.0


# ─────────────────────────────────────────────────────────────────────────────
# Factor Graph Optimization — Gauss-Newton, sliding window W
# ─────────────────────────────────────────────────────────────────────────────

def build_and_solve_fgo(
    window_cycles,           # list[dict]  – cycle data mỗi bước
    window_priors,           # list[array(2,)] – x̄_k từ EKF predict
    window_P_preds,          # list[array(2,2)] – P_k từ EKF predict  ← MỚI
    anchor_keys,
    anchors,
    corrected_ranges_list,   # list[dict {aid: range}]
    c_weights_list,          # list[dict {aid: weight}]  NIS weights
    ai_plos_list,            # list[dict {aid: p_los}]
    Q_odom: np.ndarray,      # (2,2) process noise
    R_base: float = 14400.0,
    gdop_list=None,
    n_iter: int = 4,
) -> tuple:
    """
    Gauss-Newton tối ưu FGO trên cửa sổ W bước.

    Biến tối ưu: x = [x0,y0, x1,y1, ..., x_{W-1},y_{W-1}]  shape (2W,)

    Convention dấu (nhất quán, không đảo ngược):
      residual  r_j = e_j(x)  (e dương ↔ state lệch dương)
      gradient  g   = J^T Ω r
      solve:    JtJ Δx = −g

    Returns
    -------
    poses : np.ndarray shape (W, 2)
    P_last: np.ndarray shape (2, 2)  – covariance block cuối window từ Hessian
    JtJ_final: np.ndarray shape (2W, 2W) – Hessian đầy đủ (để caller lưu nếu cần)
    """
    W = len(window_cycles)
    if W == 0:
        return np.array(window_priors), np.eye(2) * 400.0, None

    Q_inv = np.linalg.inv(Q_odom + np.eye(2) * 1e-6)

    # Khởi tạo từ EKF priors
    x = np.array(window_priors, dtype=np.float64).flatten()   # (2W,)

    JtJ_final = None

    for _iter in range(n_iter):
        dim = 2 * W
        JtJ = np.zeros((dim, dim))
        g   = np.zeros(dim)           # gradient = J^T Ω r

        for k in range(W):
            pos_k  = x[2*k : 2*k+2]
            gdop_k = gdop_list[k] if gdop_list else 1.0
            s      = slice(2*k, 2*k+2)

            # ── Factor 1: Prior  e_prior = x_k − x̄_k ──────────────────────
            # Ω_prior = P_k⁻¹  (information từ EKF thực — KHÔNG phải hằng số)
            P_k    = window_P_preds[k]
            Omega_prior = np.linalg.inv(P_k + np.eye(2) * 1e-8)
            e_prior = pos_k - window_priors[k]          # (2,)
            # J_prior = I  →  J^T Ω J = Ω,  J^T Ω r = Ω e
            JtJ[s, s] += Omega_prior
            g[s]      += Omega_prior @ e_prior

            # ── Factor 2: Odometry  e_odom = x_{k+1} − (x_k + δ_k) ─────────
            if k < W - 1:
                c    = window_cycles[k]
                c1   = window_cycles[k + 1]
                dt   = (c1["dt"] - c["dt"]).total_seconds()
                if not (0.01 < dt < 0.5):
                    dt = 0.05

                v     = float(c["robot_V"])   if pd.notnull(c.get("robot_V"))   else 0.0
                deg   = float(c["robot_deg"]) if pd.notnull(c.get("robot_deg")) else 0.0
                theta = -np.radians(deg)
                delta = np.array([v * np.cos(theta) * dt,
                                  v * np.sin(theta) * dt])

                pos_k1 = x[2*(k+1) : 2*(k+1)+2]
                s1     = slice(2*(k+1), 2*(k+1)+2)

                # Tăng Q khi tốc độ cao (slip, vibration)
                v_scale  = 1.0 + (v / 100.0) ** 2
                Qk_inv   = Q_inv / v_scale

                e_odom = pos_k1 - (pos_k + delta)      # (2,)
                # J_odom: ∂e/∂x_k = −I,  ∂e/∂x_{k+1} = +I
                # J^T Ω J blocks:
                JtJ[s,  s ]  += Qk_inv        # (+I)^T Ω (+I)  → wait, see below
                JtJ[s1, s1]  += Qk_inv
                JtJ[s,  s1]  -= Qk_inv        # (−I)^T Ω (+I)
                JtJ[s1, s ]  -= Qk_inv
                # gradient g = J^T Ω e:
                #   ∂/∂x_k     → (−I)^T Ω e = −Qk_inv @ e_odom
                #   ∂/∂x_{k+1} → (+I)^T Ω e = +Qk_inv @ e_odom
                g[s]  -= Qk_inv @ e_odom
                g[s1] += Qk_inv @ e_odom

            # ── Factor 3: Ranging  e_r = ||x_k − p_i|| − z_ik ──────────────
            # Chú ý: dùng e_r = h(x) − z  (residual theo hướng model-minus-obs)
            # để gradient g = J^T Ω e nhất quán với convention trên.
            corr_ranges = corrected_ranges_list[k]
            cw_dict     = c_weights_list[k]
            p_los_dict  = ai_plos_list[k]

            for aid in anchor_keys:
                pa   = anchors[aid]
                diff = pos_k - pa
                d    = float(np.linalg.norm(diff))
                if d < 1e-4:
                    continue

                h_vec = diff / d                        # Jacobian hàng (2,)
                z     = corr_ranges[aid]
                e_r   = d - z                           # h(x) − z, scalar

                # Adaptive R
                p_los      = float(p_los_dict.get(aid, 0.5))
                los_factor = 1.0 / max(0.05, p_los)
                gdop_fac   = max(1.0, gdop_k) ** 2
                nis_scale  = 1.0 / max(0.02, cw_dict[aid])
                R_ik       = R_base * los_factor * gdop_fac * nis_scale
                R_ik       = min(R_ik, R_base * 400.0)

                omega_r = 1.0 / R_ik

                JtJ[s, s] += omega_r * np.outer(h_vec, h_vec)
                g[s]      += omega_r * e_r * h_vec     # J^T Ω e (dấu dương)

        # Tikhonov regularization nhỏ
        JtJ += np.eye(dim) * 1e-6
        JtJ_final = JtJ.copy()

        # Gauss-Newton: solve (J^T Ω J) Δx = −g
        try:
            dx = solve(JtJ, -g, assume_a='sym')
        except LinAlgError:
            dx = np.zeros(dim)

        # Damping để ổn định (line-search đơn giản)
        step_norm = np.linalg.norm(dx)
        if step_norm > 500.0:
            dx *= 500.0 / step_norm

        x += dx

        if step_norm < 0.05:    # convergence tighter hơn v1 (0.1 → 0.05)
            break

    # ── Covariance: block cuối của Hessian⁻¹ ────────────────────────────────
    # P_last ≈ [( J^T Ω J )⁻¹]_{(W-1),(W-1)}  — Cramér-Rao của pose cuối
    P_last = _extract_last_block_cov(JtJ_final, W)

    return x.reshape(W, 2), P_last, JtJ_final


def _extract_last_block_cov(JtJ: np.ndarray, W: int) -> np.ndarray:
    """
    Trích block (2×2) cuối của Hessian⁻¹ làm covariance cho pose cuối window.
    Dùng Schur complement để tránh invert toàn bộ ma trận lớn.
    """
    if JtJ is None:
        return np.eye(2) * 400.0
    try:
        # Schur complement: C⁻¹ block cuối = (C_nn − C_n0 C_00⁻¹ C_0n)⁻¹
        # Đơn giản hơn: invert toàn bộ rồi lấy block cuối (W nhỏ, OK)
        dim  = JtJ.shape[0]
        full_inv = np.linalg.inv(JtJ)
        P_last   = full_inv[dim-2:, dim-2:]
        # Clip eigenvalues để P không âm
        eigvals, eigvecs = np.linalg.eigh(P_last)
        eigvals = np.maximum(eigvals, 1e-4)
        return eigvecs @ np.diag(eigvals) @ eigvecs.T
    except Exception:
        return np.eye(2) * 400.0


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
    window_size: int  = 4,
    n_gn_iter:   int  = 4,
    R_base:      float = 120.0 ** 2,
    use_gdop:    bool  = True,
):
    """
    FGO-EKF sliding-window tracker.

    Luồng chính mỗi bước k:
      1. EKF Predict  →  (x̄_k, P_k)
      2. CNN inference (batch, trước vòng lặp)
      3. GDOP tại x̄_k
      4. NIS consensus weight mỗi anchor
      5. Push vào buffer cửa sổ
      6. Khi đủ W bước → FGO optimize toàn window
         - state  ← pose cuối window (KHÔNG soft-correct)
         - P      ← block covariance cuối window từ Hessian⁻¹
      7. Slide buffer: giữ W−1 phần tử

    Returns
    -------
    np.ndarray shape (N, 2)
    """
    state  = np.array(init_pos, dtype=np.float64)
    P      = np.eye(2) * 200.0
    Q_base = np.eye(2) * 45.0

    # ── Batch CNN inference (một lần trước vòng lặp) ──────────────────────
    ai_bias_dict  = {}
    ai_plos_dict  = {}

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
            b_preds   = preds
            cls_preds = np.full((len(b_preds), 1), 0.5, dtype=np.float32)

        for idx, pair in enumerate(cycle_aid_pairs):
            ai_bias_dict[pair] = float(b_preds[idx][0])
            cp = cls_preds[idx]
            if len(cp) >= 3:
                ai_plos_dict[pair] = float(cp[0])
            elif len(cp) == 1:
                ai_plos_dict[pair] = float(cp[0])
            else:
                ai_plos_dict[pair] = 0.5

    # ── Sliding-window buffers ─────────────────────────────────────────────
    buf_cycles  = []
    buf_priors  = []   # x̄_k từ EKF predict
    buf_P_preds = []   # P_k từ EKF predict  ← MỚI
    buf_corr_r  = []
    buf_cw      = []
    buf_plos    = []
    buf_gdop    = []

    positions    = []
    CHI2_THRESH  = 3.841   # χ²(1, 95%)

    for k in range(len(cycles)):
        # ── 1. EKF Predict ──────────────────────────────────────────────────
        dt = 0.05
        if k > 0:
            dt_raw = (cycles[k]["dt"] - cycles[k-1]["dt"]).total_seconds()
            if 0.01 < dt_raw < 0.5:
                dt = dt_raw

        v   = float(cycles[k]["robot_V"])   if pd.notnull(cycles[k].get("robot_V"))   else 0.0
        deg = float(cycles[k]["robot_deg"]) if pd.notnull(cycles[k].get("robot_deg")) else 0.0

        theta      = -np.radians(deg)
        state_pred = state + np.array([v * np.cos(theta) * dt,
                                       v * np.sin(theta) * dt])
        Q_k        = Q_base * (1.0 + (v / 100.0) ** 2)
        P_pred     = P + Q_k                              # (2,2)

        # ── 2. CNN bias correction ───────────────────────────────────────────
        corrected_ranges = {}
        p_los_dict       = {}
        for aid in anchor_keys:
            raw_r = cycles[k]["ranges_2d"][aid]
            if model is not None and scaler is not None:
                corr_r = raw_r - ai_bias_dict[(k, aid)]
                corrected_ranges[aid] = max(10.0, corr_r)
                p_los_dict[aid]       = ai_plos_dict[(k, aid)]
            else:
                corrected_ranges[aid] = raw_r
                p_los_dict[aid]       = 0.5

        # ── 3. GDOP ─────────────────────────────────────────────────────────
        gdop_k = compute_gdop(state_pred, anchor_keys, anchors) if use_gdop else 1.0

        # ── 4. NIS consensus weights ─────────────────────────────────────────
        c_weights = {}
        for aid in anchor_keys:
            pa   = anchors[aid]
            dist = float(np.linalg.norm(state_pred - pa))
            if dist < 1e-4:
                c_weights[aid] = 1.0
                continue
            h_vec = (state_pred - pa) / dist
            H_row = h_vec.reshape(1, 2)
            inn   = corrected_ranges[aid] - dist
            S_sc  = float((H_row @ P_pred @ H_row.T + R_base)[0, 0])
            nis   = (inn ** 2) / max(1e-4, S_sc)
            c_weights[aid] = float(max(0.05, CHI2_THRESH / nis)) if nis > CHI2_THRESH else 1.0

        # ── 5. Push buffer ───────────────────────────────────────────────────
        buf_cycles.append(cycles[k])
        buf_priors.append(state_pred.copy())
        buf_P_preds.append(P_pred.copy())          # ← lưu P_pred thực
        buf_corr_r.append(corrected_ranges)
        buf_cw.append(c_weights)
        buf_plos.append(p_los_dict)
        buf_gdop.append(gdop_k)

        # ── 6. FGO khi đủ W bước ────────────────────────────────────────────
        if len(buf_cycles) >= window_size:
            W      = window_size
            cyc_w  = buf_cycles[-W:]
            pri_w  = buf_priors[-W:]
            pp_w   = buf_P_preds[-W:]              # ← truyền vào FGO
            corr_w = buf_corr_r[-W:]
            cw_w   = buf_cw[-W:]
            plos_w = buf_plos[-W:]
            gdop_w = buf_gdop[-W:]

            fgo_poses, P_last, _ = build_and_solve_fgo(
                window_cycles          = cyc_w,
                window_priors          = pri_w,
                window_P_preds         = pp_w,     # ← tham số mới
                anchor_keys            = anchor_keys,
                anchors                = anchors,
                corrected_ranges_list  = corr_w,
                c_weights_list         = cw_w,
                ai_plos_list           = plos_w,
                Q_odom                 = Q_k,
                R_base                 = R_base,
                gdop_list              = gdop_w,
                n_iter                 = n_gn_iter,
            )

            # Lấy pose cuối window — KHÔNG soft-correct, tin tưởng FGO
            state = fgo_poses[-1].copy()

            # Covariance từ Hessian FGO (đúng nguyên lý, không phải P*0.7)
            P = P_last

            # Slide buffer
            buf_cycles  = buf_cycles[-(W-1):]
            buf_priors  = buf_priors[-(W-1):]
            buf_P_preds = buf_P_preds[-(W-1):]
            buf_corr_r  = buf_corr_r[-(W-1):]
            buf_cw      = buf_cw[-(W-1):]
            buf_plos    = buf_plos[-(W-1):]
            buf_gdop    = buf_gdop[-(W-1):]

        else:
            # Chưa đủ window: EKF sequential update thông thường
            state = state_pred.copy()
            P     = P_pred.copy()
            for aid in sorted(anchor_keys, key=lambda a: c_weights[a], reverse=True):
                pa        = anchors[aid]
                pred_dist = float(np.linalg.norm(state - pa))
                if pred_dist < 1e-4:
                    continue
                h_vec = (state - pa) / pred_dist
                H_row = h_vec.reshape(1, 2)
                R_k   = R_base / max(1e-3, c_weights[aid])
                inn   = corrected_ranges[aid] - pred_dist
                S     = float((H_row @ P @ H_row.T + R_k)[0, 0])
                K     = (P @ H_row.T) / S
                state = state + (K * inn).flatten()
                P     = (np.eye(2) - K @ H_row) @ P

        positions.append(state.copy())

    return np.array(positions)


# ─────────────────────────────────────────────────────────────────────────────
# ONLINE (realtime) — tái hiện 100% luồng offline, từng chu kỳ một
# ─────────────────────────────────────────────────────────────────────────────

class CycleAssembler:
    """
    Gom gói tin từng anchor thành chu kỳ GIỐNG HỆT ``load_cycles_with_features``
    (eval_pipeline.py): ghi đè giá trị mới nhất của mỗi anchor, khi đủ tất cả
    anchor thì phát ra 1 chu kỳ rồi reset bộ đệm. robot_V / robot_deg lấy giá trị
    hợp lệ gần nhất tại gói tin hoàn tất chu kỳ.
    """

    def __init__(self, anchor_keys, anchor_height: float = 1200.0):
        self.anchor_keys = sorted(anchor_keys)
        self.anchor_height = anchor_height
        self.last_v = np.nan
        self.last_deg = np.nan
        self._reset()

    def _reset(self):
        self.ranges_2d, self.ranges_3d, self.bias, self.plos, self.extra = {}, {}, {}, {}, {}

    def add(self, aid, range_3d, timestamp, robot_v=None, robot_deg=None,
            bias_hat=0.0, p_los=0.5, extra=None):
        """Trả về dict chu kỳ khi đủ anchor, ngược lại None."""
        if aid not in self.anchor_keys:
            return None
        r3d = float(range_3d)
        self.ranges_3d[aid] = r3d
        self.ranges_2d[aid] = np.sqrt(max(10.0, r3d ** 2 - self.anchor_height ** 2))
        self.bias[aid] = float(bias_hat)
        self.plos[aid] = float(p_los)
        self.extra[aid] = extra
        if robot_v is not None and pd.notnull(robot_v):
            self.last_v = float(robot_v)
        if robot_deg is not None and pd.notnull(robot_deg):
            self.last_deg = float(robot_deg)

        if len(self.ranges_2d) != len(self.anchor_keys):
            return None
        ts = pd.Timestamp(timestamp, unit="s") if isinstance(timestamp, (int, float)) else pd.Timestamp(timestamp)
        cyc = {
            "timestamp": ts, "dt": ts,
            "robot_V": self.last_v, "robot_deg": self.last_deg,
            "ranges_2d": {k: self.ranges_2d[k] for k in self.anchor_keys},
            "ranges_3d": {k: self.ranges_3d[k] for k in self.anchor_keys},
            "bias": {k: self.bias[k] for k in self.anchor_keys},
            "p_los": {k: self.plos[k] for k in self.anchor_keys},
            "extra": {k: self.extra[k] for k in self.anchor_keys},
        }
        self._reset()
        return cyc


class OnlineFGOEKF:
    """
    Phiên bản từng-bước của ``run_fgoekf_tracking`` — cùng công thức, cùng thứ tự
    phép tính, cùng tham số. Gọi ``step(cycle)`` mỗi khi ``CycleAssembler`` phát
    ra một chu kỳ. cycle["bias"] / cycle["p_los"] là đầu ra CNN cho từng anchor
    (None ⇒ không dùng AI, như model=None ở offline).
    """

    CHI2_THRESH = 3.841

    def __init__(self, anchor_keys, anchors, init_pos=None, window_size: int = 4,
                 n_gn_iter: int = 4, R_base: float = 120.0 ** 2, use_gdop: bool = True,
                 use_ai: bool = True):
        self.anchor_keys = sorted(anchor_keys)
        self.anchors = anchors
        self.window_size = window_size
        self.n_gn_iter = n_gn_iter
        self.R_base = R_base
        self.use_gdop = use_gdop
        self.use_ai = use_ai
        self.state = None if init_pos is None else np.array(init_pos, dtype=np.float64)
        self.P = np.eye(2) * 200.0
        self.Q_base = np.eye(2) * 45.0
        self.prev_cycle = None
        self.buf = {k: [] for k in ("cyc", "pri", "pp", "corr", "cw", "plos", "gdop")}

    def step(self, cycle) -> np.ndarray:
        anchor_keys, anchors, R_base = self.anchor_keys, self.anchors, self.R_base
        if self.state is None:
            # Offline: init_pos = solve_lse_full(ranges_2d THÔ của chu kỳ đầu)
            self.state = solve_lse_full(anchor_keys, anchors, cycle["ranges_2d"])
        state, P = self.state, self.P

        # 1. EKF Predict
        dt = 0.05
        if self.prev_cycle is not None:
            dt_raw = (cycle["dt"] - self.prev_cycle["dt"]).total_seconds()
            if 0.01 < dt_raw < 0.5:
                dt = dt_raw
        v = float(cycle["robot_V"]) if pd.notnull(cycle.get("robot_V")) else 0.0
        deg = float(cycle["robot_deg"]) if pd.notnull(cycle.get("robot_deg")) else 0.0
        theta = -np.radians(deg)
        state_pred = state + np.array([v * np.cos(theta) * dt, v * np.sin(theta) * dt])
        Q_k = self.Q_base * (1.0 + (v / 100.0) ** 2)
        P_pred = P + Q_k

        # 2. CNN bias correction
        corrected_ranges, p_los_dict = {}, {}
        for aid in anchor_keys:
            raw_r = cycle["ranges_2d"][aid]
            if self.use_ai and cycle.get("bias") is not None:
                corrected_ranges[aid] = max(10.0, raw_r - cycle["bias"][aid])
                p_los_dict[aid] = cycle["p_los"][aid]
            else:
                corrected_ranges[aid] = raw_r
                p_los_dict[aid] = 0.5

        # 3. GDOP
        gdop_k = compute_gdop(state_pred, anchor_keys, anchors) if self.use_gdop else 1.0

        # 4. NIS consensus weights
        c_weights = {}
        for aid in anchor_keys:
            pa = anchors[aid]
            dist = float(np.linalg.norm(state_pred - pa))
            if dist < 1e-4:
                c_weights[aid] = 1.0
                continue
            H_row = ((state_pred - pa) / dist).reshape(1, 2)
            inn = corrected_ranges[aid] - dist
            S_sc = float((H_row @ P_pred @ H_row.T + R_base)[0, 0])
            nis = (inn ** 2) / max(1e-4, S_sc)
            c_weights[aid] = float(max(0.05, self.CHI2_THRESH / nis)) if nis > self.CHI2_THRESH else 1.0

        # 5. Push buffer
        b = self.buf
        for key, val in (("cyc", cycle), ("pri", state_pred.copy()), ("pp", P_pred.copy()),
                         ("corr", corrected_ranges), ("cw", c_weights), ("plos", p_los_dict),
                         ("gdop", gdop_k)):
            b[key].append(val)

        # 6. FGO khi đủ W bước
        W = self.window_size
        if len(b["cyc"]) >= W:
            fgo_poses, P_last, _ = build_and_solve_fgo(
                window_cycles=b["cyc"][-W:], window_priors=b["pri"][-W:],
                window_P_preds=b["pp"][-W:], anchor_keys=anchor_keys, anchors=anchors,
                corrected_ranges_list=b["corr"][-W:], c_weights_list=b["cw"][-W:],
                ai_plos_list=b["plos"][-W:], Q_odom=Q_k, R_base=R_base,
                gdop_list=b["gdop"][-W:], n_iter=self.n_gn_iter,
            )
            state = fgo_poses[-1].copy()
            P = P_last
            for key in b:
                b[key] = b[key][-(W - 1):]
        else:
            state = state_pred.copy()
            P = P_pred.copy()
            for aid in sorted(anchor_keys, key=lambda a: c_weights[a], reverse=True):
                pa = anchors[aid]
                pred_dist = float(np.linalg.norm(state - pa))
                if pred_dist < 1e-4:
                    continue
                H_row = ((state - pa) / pred_dist).reshape(1, 2)
                R_k = R_base / max(1e-3, c_weights[aid])
                inn = corrected_ranges[aid] - pred_dist
                S = float((H_row @ P @ H_row.T + R_k)[0, 0])
                K = (P @ H_row.T) / S
                state = state + (K * inn).flatten()
                P = (np.eye(2) - K @ H_row) @ P

        self.state, self.P, self.prev_cycle = state, P, cycle
        return state.copy()


def solve_lse_full(anchor_keys, anchors, ranges_2d, init_pos=None):
    """Bản sao y hệt run_fgoekf_evaluation.solve_lse_full (Linear LSE 4 anchor → LM)."""
    from scipy.optimize import least_squares
    keys = list(anchor_keys)
    if init_pos is not None and not np.isnan(init_pos).any():
        x0 = np.array(init_pos, dtype=np.float64)
    else:
        A, bb = [], []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pi, pj = anchors[keys[i]], anchors[keys[j]]
                ri, rj = ranges_2d[keys[i]], ranges_2d[keys[j]]
                A.append([2.0 * (pj[0] - pi[0]), 2.0 * (pj[1] - pi[1])])
                bb.append((ri**2 - rj**2) + (pj[0]**2 + pj[1]**2) - (pi[0]**2 + pi[1]**2))
        try:
            x0, _, _, _ = np.linalg.lstsq(np.array(A, dtype=np.float64),
                                          np.array(bb, dtype=np.float64), rcond=None)
            if np.isnan(x0).any():
                raise ValueError
        except Exception:
            w = np.array([1.0 / max(1.0, ranges_2d[k]) for k in keys])
            w /= w.sum()
            x0 = sum(w[i] * anchors[k] for i, k in enumerate(keys))

    def residuals(p):
        return [np.linalg.norm(p - anchors[k]) - ranges_2d[k] for k in anchor_keys]
    try:
        res = least_squares(residuals, x0, method="lm", max_nfev=200)
        if res.success and not np.isnan(res.x).any():
            return res.x
        return x0
    except Exception:
        return x0


if __name__ == "__main__":
    import subprocess
    print("[*] Chạy đánh giá FGO-EKF thông qua run_fgoekf_evaluation.py...")
    subprocess.run([sys.executable, "run_fgoekf_evaluation.py"])