#!/usr/bin/env python3
"""
run_fgoekf_evaluation.py
========================
Đánh giá hoàn chỉnh 4 phương pháp:
  1. SF-EKF: Sensor Fusion EKF (UWB + Odometry/IMU)
  2. CNN-EKF: Tiny 1D-CNN Range Bias Correction + SF-EKF
  3. KalmanNet: GRU-KalmanNet (IEEE TSP 2022)
  4. FGO-EKF: Factor Graph Optimization + EKF (Đề xuất)
Xuất đầy đủ:
  - Point-to-Point (P2P Euclidean Error) + timestamp trục thời gian thực
  - Contour (Cross-Track Error tới chu vi hình học)
  - CSV trajectory_estimates.csv có cột time_sec đệ quy từ timestamp thực
  - Bảng tổng hợp p2p_vs_contour_comparison.csv & p2p_vs_contour_fgoekf_comparison.csv
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

# ── Import từ file gốc ──────────────────────────────────────────────────────
try:
    from eval_pipeline import (
        get_path, parse_setup_file,
        load_cycles_with_features,
        build_straight_training_data,
        train_fgo_ekf_model,
        build_loop_ground_truth,
        run_lse_tracking,
        run_cnn_ekf_tracking,
        dist_to_rect,
        PHY_COLS, CIR_COLS, FEATURE_COLS, N_IN,
    )
    try:
        from exp_kalmannet import GRUKalmanNet, train_kalmannet, run_kalmannet_trajectory
        HAS_KALMANNET = True
    except ImportError:
        HAS_KALMANNET = False
    HAS_ORIGINAL = True
except ImportError as e:
    HAS_ORIGINAL = False
    HAS_KALMANNET = False
    print(f"[WARN] Import lỗi: {e}")

from fgo_ekf import run_fgoekf_tracking, compute_gdop
from pure_fgo import run_pure_fgo_tracking
from scipy.optimize import least_squares as scipy_least_squares

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

# ── Style cho các phương pháp ────────────────────────────────────────────────
METHOD_STYLES = {
    "1. SF-EKF":                    ("#3498db", "-.",  1.8),
    "2. CNN-EKF":                   ("#e67e22", "--",  2.0),
    "3. KalmanNet":                 ("#9b59b6", ":",   2.0),
    "4. Pure-FGO (Không EKF)":      ("#e74c3c", "--",  2.2),
    "5. FGO-EKF (Đề xuất)":         ("#27ae60", "-",   2.5),
    "SF-EKF":                       ("#3498db", "-.",  1.8),
    "CNN-EKF":                      ("#e67e22", "--",  2.0),
    "KalmanNet":                    ("#9b59b6", ":",   2.0),
    "Pure-FGO (Không EKF)":         ("#e74c3c", "--",  2.2),
    "FGO-EKF (Đề xuất)":            ("#27ae60", "-",   2.5),
    "FGO-EKF":                      ("#27ae60", "-",   2.5),
}


# ─────────────────────────────────────────────────────────────────────────────
# Thuật toán LSE dùng đủ 4 anchor (Linear LSE All-Pairs + Ước lượng phi tuyến LM)
# ─────────────────────────────────────────────────────────────────────────────

def solve_linear_lse_4anchors(anchor_keys, anchors, ranges_2d):
    """
    Multilateration tuyến tính (Linear LSE) dùng ĐỦ 4 anchor (hoặc toàn bộ N anchor).
    Thay vì chỉ dùng 1 anchor cố định làm mốc trừ (như anchor_keys[0] trong solve_linear_lse),
    hàm này thiết lập hệ phương trình hiệu khoảng cách cho TẤT CẢ các cặp anchor (i, j) với i < j:
      C(N, 2) = 6 cặp phương trình đối xứng:
        (x - x_i)^2 + (y - y_i)^2 = r_i^2
        (x - x_j)^2 + (y - y_j)^2 = r_j^2
      Trừ hai vế triệt tiêu x^2 + y^2:
        2*(x_j - x_i)*x + 2*(y_j - y_i)*y = (r_i^2 - r_j^2) + (x_j^2 + y_j^2) - (x_i^2 + y_i^2)
    Hệ A*x = b gồm 6 phương trình, vai trò của 4 anchor là hoàn toàn bình đẳng và đối xứng,
    không phụ thuộc hay bị ảnh hưởng xấu nếu 1 anchor cụ thể bị NLOS.
    """
    keys = list(anchor_keys)
    n = len(keys)
    A = []
    b = []
    for i in range(n):
        for j in range(i + 1, n):
            ki, kj = keys[i], keys[j]
            pi, pj = anchors[ki], anchors[kj]
            ri, rj = ranges_2d[ki], ranges_2d[kj]
            A.append([2.0 * (pj[0] - pi[0]), 2.0 * (pj[1] - pi[1])])
            b.append((ri**2 - rj**2) + (pj[0]**2 + pj[1]**2) - (pi[0]**2 + pi[1]**2))

    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)

    try:
        x_lin, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if np.isnan(x_lin).any():
            raise ValueError("Linear LSE output NaN")
        return x_lin
    except Exception:
        # Fallback: centroid có trọng số 1/r_i
        w = np.array([1.0 / max(1.0, ranges_2d[k]) for k in keys])
        w /= w.sum()
        return sum(w[i] * anchors[k] for i, k in enumerate(keys))


def solve_lse_full(anchor_keys, anchors, ranges_2d, init_pos=None):
    """
    Quy trình ước lượng định vị LSE hoàn chỉnh:
      Bước 1: Dùng ĐỦ 4 anchor giải Linear LSE (toàn bộ các cặp anchor, không dùng 1 con cố định)
              để tìm nghiệm vị trí ban đầu x_linear.
      Bước 2: Xong từ nghiệm x_linear đó mới ước lượng tối ưu phi tuyến (Nonlinear Least Squares / Levenberg-Marquardt):
                x* = argmin Σ_i ( ||x - p_i|| - r_i )²
              với warm-start từ x_linear để đạt độ chính xác tối ưu.
    """
    if init_pos is not None and not np.isnan(init_pos).any():
        x0 = np.array(init_pos, dtype=np.float64)
    else:
        # Bước 1: Dùng đủ 4 anchor làm Linear LSE
        x0 = solve_linear_lse_4anchors(anchor_keys, anchors, ranges_2d)

    # Bước 2: Từ đó mới ước lượng tối ưu hóa phi tuyến Levenberg-Marquardt
    def residuals(p):
        return [np.linalg.norm(p - anchors[k]) - ranges_2d[k] for k in anchor_keys]

    try:
        res = scipy_least_squares(residuals, x0, method="lm", max_nfev=200)
        if res.success and not np.isnan(res.x).any():
            return res.x
        return x0
    except Exception:
        return x0


def run_lse_full_tracking(cycles, anchor_keys, anchors):
    """
    Chạy LSE full 4 anchor cho toàn bộ cycles:
    Từng cycle đều dùng đủ 4 anchor làm Linear LSE, xong từ đó ước lượng phi tuyến LM.
    """
    positions = []
    prev_pos  = None
    for c in cycles:
        r2d   = c["ranges_2d"]
        p_est = solve_lse_full(anchor_keys, anchors, r2d, init_pos=prev_pos)
        positions.append(p_est)
        prev_pos = p_est
    return np.array(positions)


# ─────────────────────────────────────────────────────────────────────────────
# Xây dựng time_axis từ timestamp thực của cycles (đệ quy theo loop_idx)
# ─────────────────────────────────────────────────────────────────────────────

def build_time_axis(cycles, loop_idx):
    """
    Tính trục thời gian tích lũy (giây) từ timestamp thực của từng cycle.
    t[0] = 0, t[k] = t[k-1] + Δt thực đo.
    Đệ quy: t_k = Σ_{j=loop_idx[0]}^{loop_idx[k]} Δt_j
    """
    t0 = cycles[loop_idx[0]]["dt"]
    time_ax = np.array(
        [(cycles[k]["dt"] - t0).total_seconds() for k in loop_idx],
        dtype=np.float64
    )
    return time_ax


# ─────────────────────────────────────────────────────────────────────────────
# P2P evaluation (mở rộng từ hàm gốc, hỗ trợ 6 method + FGO style)
# ─────────────────────────────────────────────────────────────────────────────

def plot_p2p_evaluation_6(output_dir: Path, loop_name: str, loop_info: dict,
                           anchors: dict, time_axis: np.ndarray,
                           gt_loop: np.ndarray, methods_dict: dict):
    """
    P2P Euclidean Error evaluation cho 6 phương pháp.
    Xuất:
      trajectory_2d_comparison.png
      p2p_error_cdf.png / error_cdf_distribution.png
      p2p_error_over_time.png / error_over_time.png
      tracking_xy_time.png
      p2p_metrics_bar_chart.png / metrics_bar_chart.png
      trajectory_estimates.csv  (có cột time_sec đệ quy)
      p2p_metrics_summary.csv / metrics_summary.csv
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
    P5 = loop_info.get("p5", None)
    labels = list(methods_dict.keys())

    p2p_errors = {name: np.linalg.norm(pos - gt_loop, axis=1)
                  for name, pos in methods_dict.items()}

    # ── 1. Trajectory 2D ────────────────────────────────────────────────────
    plt.figure(figsize=(12, 7), dpi=300)
    plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0],
             "k--", alpha=0.3, label="Phòng 315-G2 (10.2m × 5.9m)")
    for aid, pa in anchors.items():
        plt.scatter(pa[0], pa[1], marker="^", s=180, c="red",
                    edgecolors="black", zorder=5)
        plt.text(pa[0]+100, pa[1]+100, aid.upper(),
                 fontsize=9, weight="bold", color="darkred")
    if P5 is not None:
        rect_x = [P1[0], P2[0], P3[0], P4[0], P5[0]]
        rect_y = [P1[1], P2[1], P3[1], P4[1], P5[1]]
    else:
        closed = loop_info.get("closed", True)
        rect_x = [P1[0], P2[0], P3[0], P4[0]] + ([P1[0]] if closed else [])
        rect_y = [P1[1], P2[1], P3[1], P4[1]] + ([P1[1]] if closed else [])
    gt_label = f"Ground Truth ({int(loop_info['dim_x'])}×{int(loop_info['dim_y'])} mm)"
    plt.plot(rect_x, rect_y, "k-", linewidth=3.2, label=gt_label, zorder=4)
    for name, pos in methods_dict.items():
        col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        plt.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls,
                 linewidth=lw, label=name)
    plt.title(f"Quỹ đạo 2D (Point-to-Point) – {loop_name}",
              fontsize=13, weight="bold", pad=12)
    plt.xlabel("Tọa độ X (mm)", fontsize=11)
    plt.ylabel("Tọa độ Y (mm)", fontsize=11)
    plt.xlim(-500, 11000); plt.ylim(-500, 6500)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", framealpha=0.9, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_2d_comparison.png", dpi=300)
    plt.close()

    # ── 2. CDF ──────────────────────────────────────────────────────────────
    plt.figure(figsize=(9, 6), dpi=300)
    for name, err in p2p_errors.items():
        col, ls, _ = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        s = np.sort(err)
        cdf = np.arange(1, len(s)+1) / len(s)
        rmse_v = np.sqrt(np.mean(err**2))
        med_v  = np.median(err)
        plt.plot(s, cdf, color=col, linestyle=ls, linewidth=2.2,
                 label=f"{name} (Med:{med_v:.0f} RMSE:{rmse_v:.0f} mm)")
    plt.title(f"CDF Sai số P2P – {loop_name}", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Sai số Point-to-Point (mm)", fontsize=11)
    plt.ylabel("P(Error ≤ x)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(output_dir / "p2p_error_cdf.png", dpi=300)
    plt.savefig(output_dir / "error_cdf_distribution.png", dpi=300)
    plt.close()

    # ── 3. Error over time (trục X = timestamp đệ quy thực) ─────────────────
    plt.figure(figsize=(12, 5.5), dpi=300)
    for name, err in p2p_errors.items():
        col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        plt.plot(time_axis, err, color=col, linestyle=ls, linewidth=lw, label=name)
    plt.xlabel("Thời gian thực (giây) – tích lũy từ timestamp cycle", fontsize=11)
    plt.ylabel("Sai số P2P (mm)", fontsize=11)
    plt.title(f"Biến thiên sai số P2P theo thời gian – {loop_name}",
              fontsize=13, weight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "p2p_error_over_time.png", dpi=300)
    plt.savefig(output_dir / "error_over_time.png", dpi=300)
    plt.close()

    # ── 4. X(t) và Y(t) tracking ────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), dpi=300, sharex=True)
    ax1.plot(time_axis, gt_loop[:, 0], "k-", linewidth=2.5, label="Ground Truth X(t)")
    ax2.plot(time_axis, gt_loop[:, 1], "k-", linewidth=2.5, label="Ground Truth Y(t)")
    for name, pos in methods_dict.items():
        col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        ax1.plot(time_axis, pos[:, 0], color=col, linestyle=ls, linewidth=lw, label=name)
        ax2.plot(time_axis, pos[:, 1], color=col, linestyle=ls, linewidth=lw, label=name)
    ax1.set_ylabel("X (mm)", fontsize=11)
    ax1.set_title(f"Bám tọa độ X(t) và Y(t) – {loop_name}", fontsize=13, weight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6); ax1.legend(fontsize=7.5, loc="upper left")
    ax2.set_xlabel("Thời gian thực (giây)", fontsize=11)
    ax2.set_ylabel("Y (mm)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6); ax2.legend(fontsize=7.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "tracking_xy_time.png", dpi=300)
    plt.close()

    # ── 5. Metrics bar chart ────────────────────────────────────────────────
    plt.figure(figsize=(12, 5.5), dpi=300)
    short = [k.split(". ")[-1][:28] for k in labels]
    mae_v  = [np.mean(p2p_errors[m]) for m in labels]
    rmse_v = [np.sqrt(np.mean(p2p_errors[m]**2)) for m in labels]
    x = np.arange(len(labels)); w = 0.35
    bars1 = plt.bar(x - w/2, mae_v,  w, label="MAE (mm)",  color="#3498db", edgecolor="black")
    bars2 = plt.bar(x + w/2, rmse_v, w, label="RMSE (mm)", color="#e74c3c", edgecolor="black")
    # Ghi giá trị lên cột
    for b in bars1:
        plt.text(b.get_x()+b.get_width()/2, b.get_height()+3,
                 f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    for b in bars2:
        plt.text(b.get_x()+b.get_width()/2, b.get_height()+3,
                 f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    plt.ylabel("Sai số P2P (mm)", fontsize=11)
    plt.title(f"So sánh P2P MAE & RMSE – {loop_name}", fontsize=13, weight="bold", pad=12)
    plt.xticks(x, short, fontsize=9, weight="bold", rotation=12)
    plt.grid(axis="y", linestyle=":", alpha=0.7); plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "p2p_metrics_bar_chart.png", dpi=300)
    plt.savefig(output_dir / "metrics_bar_chart.png", dpi=300)
    plt.close()

    # ── 6. CSV trajectory_estimates (có time_sec đệ quy) ────────────────────
    est = {"time_sec": time_axis, "GT_X": gt_loop[:, 0], "GT_Y": gt_loop[:, 1]}
    for name, pos in methods_dict.items():
        tag = name.split(". ")[-1].replace(" ", "_").replace("(", "").replace(")", "").replace(":", "")
        est[f"{tag}_X"]   = pos[:, 0]
        est[f"{tag}_Y"]   = pos[:, 1]
        est[f"{tag}_Err"] = p2p_errors[name]
    pd.DataFrame(est).to_csv(output_dir / "trajectory_estimates.csv", index=False)

    # ── 7. Summary CSV ──────────────────────────────────────────────────────
    recs = []
    for name in labels:
        err = p2p_errors[name]
        recs.append({
            "Quỹ đạo":   loop_name,
            "Method":    name.split(". ")[-1],
            "MAE_mm":    round(float(np.mean(err)), 2),
            "RMSE_mm":   round(float(np.sqrt(np.mean(err**2))), 2),
            "Max_mm":    round(float(np.max(err)), 2),
            "P90_mm":    round(float(np.percentile(err, 90)), 2),
            "Median_mm": round(float(np.median(err)), 2),
        })
    pd.DataFrame(recs).to_csv(output_dir / "p2p_metrics_summary.csv", index=False)
    pd.DataFrame(recs).to_csv(output_dir / "metrics_summary.csv", index=False)
    return recs


# ─────────────────────────────────────────────────────────────────────────────
# Contour evaluation (Cross-Track Error tới chu vi hình học)
# ─────────────────────────────────────────────────────────────────────────────

def plot_contour_evaluation_6(output_dir: Path, loop_name: str, loop_info: dict,
                               anchors: dict, time_axis: np.ndarray,
                               methods_dict: dict):
    """
    Contour / Cross-Track Error (khoảng cách vuông góc từ điểm ước lượng
    tới chu vi hình chữ nhật ground truth).
    Xuất:
      contour_trajectory_2d.png
      contour_error_cdf.png
      contour_error_over_time.png   (trục X = timestamp thực đệ quy)
      contour_metrics_bar_chart.png
      contour_metrics_summary.csv
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    P1, P2, P3, P4 = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
    P5 = loop_info.get("p5", None)
    labels = list(methods_dict.keys())

    contour_errors = {
        name: np.array([dist_to_rect(p, P1, P2, P3, P4, P5) for p in pos])
        for name, pos in methods_dict.items()
    }

    # ── 1. Trajectory 2D Contour ─────────────────────────────────────────────
    plt.figure(figsize=(12, 7), dpi=300)
    plt.plot([0, 10236, 10236, 0, 0], [0, 0, 5909, 5909, 0],
             "k--", alpha=0.3, label="Phòng 315-G2")
    for aid, pa in anchors.items():
        plt.scatter(pa[0], pa[1], marker="^", s=180, c="red",
                    edgecolors="black", zorder=5)
        plt.text(pa[0]+100, pa[1]+100, aid.upper(),
                 fontsize=9, weight="bold", color="darkred")
    if P5 is not None:
        rect_x = [P1[0], P2[0], P3[0], P4[0], P5[0]]
        rect_y = [P1[1], P2[1], P3[1], P4[1], P5[1]]
    else:
        closed = loop_info.get("closed", True)
        rect_x = [P1[0], P2[0], P3[0], P4[0]] + ([P1[0]] if closed else [])
        rect_y = [P1[1], P2[1], P3[1], P4[1]] + ([P1[1]] if closed else [])
    ct_label = f"Đường bao danh định ({int(loop_info['dim_x'])}×{int(loop_info['dim_y'])} mm)"
    plt.plot(rect_x, rect_y, "k-", linewidth=3.5, label=ct_label, zorder=4)
    for name, pos in methods_dict.items():
        col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        plt.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls,
                 linewidth=lw, label=name)
    plt.title(f"Bám chu vi 2D (Contour) – {loop_name}", fontsize=13, weight="bold", pad=12)
    plt.xlabel("X (mm)", fontsize=11); plt.ylabel("Y (mm)", fontsize=11)
    plt.xlim(-500, 11000); plt.ylim(-500, 6500)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", framealpha=0.9, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "contour_trajectory_2d.png", dpi=300)
    plt.close()

    # ── 2. Contour CDF ───────────────────────────────────────────────────────
    plt.figure(figsize=(9, 6), dpi=300)
    for name, err in contour_errors.items():
        col, ls, _ = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        s = np.sort(err); cdf = np.arange(1, len(s)+1) / len(s)
        plt.plot(s, cdf, color=col, linestyle=ls, linewidth=2.2,
                 label=f"{name} (Med:{np.median(err):.0f} RMSE:{np.sqrt(np.mean(err**2)):.0f} mm)")
    plt.title(f"CDF Sai số Contour – {loop_name}", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Sai số vuông góc tới chu vi (mm)", fontsize=11)
    plt.ylabel("P(Error ≤ x)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(output_dir / "contour_error_cdf.png", dpi=300)
    plt.close()

    # ── 3. Contour error over time (timestamp đệ quy) ───────────────────────
    plt.figure(figsize=(12, 5.5), dpi=300)
    for name, err in contour_errors.items():
        col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
        plt.plot(time_axis, err, color=col, linestyle=ls, linewidth=lw, label=name)
    plt.xlabel("Thời gian thực (giây) – tích lũy từ timestamp cycle", fontsize=11)
    plt.ylabel("Sai số bám đường (mm)", fontsize=11)
    plt.title(f"Biến thiên sai số Contour theo thời gian – {loop_name}",
              fontsize=13, weight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "contour_error_over_time.png", dpi=300)
    plt.close()

    # ── 4. Bar chart Contour ─────────────────────────────────────────────────
    plt.figure(figsize=(12, 5.5), dpi=300)
    short = [k.split(". ")[-1][:28] for k in labels]
    mae_v  = [np.mean(contour_errors[m]) for m in labels]
    rmse_v = [np.sqrt(np.mean(contour_errors[m]**2)) for m in labels]
    x = np.arange(len(labels)); w = 0.35
    bars1 = plt.bar(x - w/2, mae_v,  w, label="Contour MAE (mm)",  color="#2ecc71", edgecolor="black")
    bars2 = plt.bar(x + w/2, rmse_v, w, label="Contour RMSE (mm)", color="#e67e22", edgecolor="black")
    for b in bars1:
        plt.text(b.get_x()+b.get_width()/2, b.get_height()+2,
                 f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    for b in bars2:
        plt.text(b.get_x()+b.get_width()/2, b.get_height()+2,
                 f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    plt.ylabel("Sai số bám đường (mm)", fontsize=11)
    plt.title(f"So sánh Contour MAE & RMSE – {loop_name}", fontsize=13, weight="bold", pad=12)
    plt.xticks(x, short, fontsize=9, weight="bold", rotation=12)
    plt.grid(axis="y", linestyle=":", alpha=0.7); plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "contour_metrics_bar_chart.png", dpi=300)
    plt.close()

    # ── 5. Contour CSV ───────────────────────────────────────────────────────
    recs = []
    for name in labels:
        err = contour_errors[name]
        recs.append({
            "Quỹ đạo":          loop_name,
            "Method":           name.split(". ")[-1],
            "Contour_MAE_mm":   round(float(np.mean(err)), 2),
            "Contour_RMSE_mm":  round(float(np.sqrt(np.mean(err**2))), 2),
            "Contour_Max_mm":   round(float(np.max(err)), 2),
            "Contour_P90_mm":   round(float(np.percentile(err, 90)), 2),
            "Contour_Median_mm":round(float(np.median(err)), 2),
        })
    pd.DataFrame(recs).to_csv(output_dir / "contour_metrics_summary.csv", index=False)
    return recs


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 90)
    print("   EVALUATION  –  P2P & Contour với 4 phương pháp")
    print("   (SF-EKF, CNN-EKF, KalmanNet, FGO-EKF)")
    print("=" * 90)

    if not HAS_ORIGINAL:
        print("[ERROR] Thiếu eval_pipeline.py hoặc exp_kalmannet.py.")
        return

    # ── Thư mục output ──────────────────────────────────────────────────────
    base_out    = Path("result/Moving")
    if not base_out.exists() and Path("../result/Moving").exists():
        base_out = Path("../result/Moving")

    p2p_root     = base_out / "Point_to_Point"
    contour_root = base_out / "Contour"
    fgo_root     = base_out / "FGO_EKF"
    for d in [p2p_root, contour_root, fgo_root]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Setup ────────────────────────────────────────────────────────────────
    setup_path = get_path("Data/Moving/setup.txt")
    anchors, straight_info, square_info, rect_info, board_info = \
        parse_setup_file(setup_path, return_board=True)
    anchor_keys = sorted(list(anchors.keys()))

    # Đánh dấu quỹ đạo khép kín (closed=True).
    square_info["closed"] = True
    rect_info["closed"]   = True
    board_info["closed"]  = True

    # ── [1/5] Huấn luyện CNN ────────────────────────────────────────────────
    print("\n[1/5] Huấn luyện Tiny 1D-CNN range bias (<10k params)...")
    cycles_straight, _ = load_cycles_with_features(
        get_path("Data/Moving/315G2_forward_6163mm.csv"), anchors)
    X_tr_raw, y_tr_raw = build_straight_training_data(
        cycles_straight, anchor_keys, anchors, straight_info)

    scaler = StandardScaler()
    split_path = get_path("Data/splits/split_random_14sessions_phy7.npz")
    if split_path.exists():
        split_data = np.load(split_path)
        scaler.fit(split_data["X_tr"])
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
    else:
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)

    fgo_cnn_model = train_fgo_ekf_model(X_tr, y_tr_raw, scaler)
    print(f"  -> CNN: {fgo_cnn_model.count_params():,} params")

    # ── [2/5] KalmanNet ─────────────────────────────────────────────────────
    if HAS_KALMANNET:
        print("\n[2/5] Huấn luyện GRU-KalmanNet (IEEE TSP 2022)...")
        knet_model = GRUKalmanNet(n_anchors=len(anchor_keys), state_dim=2, hidden_dim=64)
        train_kalmannet(knet_model, cycles_straight, anchor_keys, anchors,
                        straight_info, epochs=80, lr=1e-3)
        print("  -> KalmanNet sẵn sàng.")
    else:
        knet_model = None
        print("\n[2/5] Bỏ qua KalmanNet (do không tìm thấy module exp_kalmannet).")

    # ── [3–5] 3 quỹ đạo ─────────────────────────────────────────────────────
    TRAJS = [
        ("Square",          "Data/Moving/Square_315G2_2400x3618mm.csv",         square_info, "Square 2400×3618 mm"),
        ("Rectangle",       "Data/Moving/Rectangle_315G2_8294x3609.csv",        rect_info,   "Rectangle 8294×3609 mm (Table obstacle)"),
        ("Board_Rectangle", "Data/Moving/Moving_Rectangle_Board_3and4.csv",     board_info,  "Board Rectangle (Board 3&4 obstacle)"),
    ]

    all_p2p     = []
    all_contour = []

    for step_i, (traj_key, csv_rel, loop_info, traj_name) in enumerate(TRAJS, start=3):
        print(f"\n[{step_i}/5] Quỹ đạo: {traj_name}")
        csv_path = get_path(csv_rel)
        if not csv_path.exists():
            print(f"  [SKIP] {csv_path} không tồn tại.")
            continue

        cycles, _ = load_cycles_with_features(csv_path, anchors)

        gt_all, loop_idx = build_loop_ground_truth(cycles, loop_info)
        gt_loop  = gt_all[loop_idx]

        # ── Timestamp đệ quy từ timestamp thực ──────────────────────────────
        time_ax = build_time_axis(cycles, loop_idx)

        # Khởi tạo vị trí bằng LSE dùng đủ 4 anchor tại cycle đầu tiên của quỹ đạo
        # (Linear LSE trên đủ 4 anchor, xong từ đó mới ước lượng phi tuyến LM)
        init_pos = solve_lse_full(anchor_keys, anchors,
                                  cycles[loop_idx[0]]["ranges_2d"])

        # ── Chạy các phương pháp ─────────────────────────────────────────────
        print(f"  Đang tính các phương pháp (SF-EKF, CNN-EKF, KalmanNet, Pure-FGO, FGO-EKF)...")
        pos_sf     = run_cnn_ekf_tracking(cycles, anchor_keys, anchors, init_pos,
                                          model=None, scaler=None,
                                          use_sf=True,  use_consensus=False)[loop_idx]
        pos_cnn    = run_cnn_ekf_tracking(cycles, anchor_keys, anchors, init_pos,
                                          model=fgo_cnn_model, scaler=scaler,
                                          use_sf=True, use_consensus=False,
                                          prioritize_los=False)[loop_idx]
        if HAS_KALMANNET and knet_model is not None:
            pos_knet   = run_kalmannet_trajectory(knet_model, cycles, anchor_keys,
                                                  anchors, init_pos)[loop_idx]
        else:
            pos_knet   = None
        pos_pure_fgo = run_pure_fgo_tracking(
                        cycles, anchor_keys, anchors, init_pos,
                        model=fgo_cnn_model, scaler=scaler,
                        window_size=10, n_gn_iter=4, use_gdop=True,
                     )[loop_idx]
        pos_fgo    = run_fgoekf_tracking(
                        cycles, anchor_keys, anchors, init_pos,
                        model=fgo_cnn_model, scaler=scaler,
                        window_size=10, n_gn_iter=4, use_gdop=True,
                     )[loop_idx]

        methods = {
            "1. SF-EKF":               pos_sf,
            "2. CNN-EKF":              pos_cnn,
            "4. Pure-FGO (Không EKF)": pos_pure_fgo,
            "5. FGO-EKF (Đề xuất)":    pos_fgo,
        }
        if pos_knet is not None:
            methods["3. KalmanNet"] = pos_knet

        # ── In bảng nhanh ────────────────────────────────────────────────────
        print(f"  {'Method':<46} {'P2P MAE':>9} {'P2P RMSE':>9} {'CTR MAE':>9} {'CTR RMSE':>9}")
        print(f"  {'-'*84}")
        P1c, P2c, P3c, P4c = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
        P5c = loop_info.get("p5", None)
        for name, pos in methods.items():
            e_p2p = np.linalg.norm(pos - gt_loop, axis=1)
            e_ctr = np.array([dist_to_rect(p, P1c, P2c, P3c, P4c, P5c) for p in pos])
            print(f"  {name:<46} "
                  f"{np.mean(e_p2p):>8.1f}  {np.sqrt(np.mean(e_p2p**2)):>8.1f}  "
                  f"{np.mean(e_ctr):>8.1f}  {np.sqrt(np.mean(e_ctr**2)):>8.1f}  mm")

        # ── Xuất P2P ────────────────────────────────────────────────────────
        rec_p2p = plot_p2p_evaluation_6(
            p2p_root / traj_key, traj_name, loop_info, anchors,
            time_ax, gt_loop, methods)
        # Xuất thêm vào thư mục FGO riêng để dễ so sánh
        plot_p2p_evaluation_6(
            fgo_root / traj_key / "P2P", traj_name, loop_info, anchors,
            time_ax, gt_loop, methods)

        # ── Xuất Contour ─────────────────────────────────────────────────────
        rec_contour = plot_contour_evaluation_6(
            contour_root / traj_key, traj_name, loop_info, anchors,
            time_ax, methods)
        plot_contour_evaluation_6(
            fgo_root / traj_key / "Contour", traj_name, loop_info, anchors,
            time_ax, methods)

        all_p2p.extend(rec_p2p)
        all_contour.extend(rec_contour)

    # ── [5/5] Bảng tổng hợp đối chiếu P2P + Contour ────────────────────────
    print("\n[5/5] Lưu bảng tổng hợp...")
    df_p2p     = pd.DataFrame(all_p2p)
    df_contour = pd.DataFrame(all_contour)
    df_p2p.to_csv(p2p_root / "p2p_overall_summary.csv", index=False)
    df_contour.to_csv(contour_root / "contour_overall_summary.csv", index=False)

    # Bảng đối chiếu ghép P2P + Contour
    comp_rows = []
    for rp, rc in zip(all_p2p, all_contour):
        comp_rows.append({
            "Quỹ đạo":         rp["Quỹ đạo"],
            "Method":          rp["Method"],
            "P2P_MAE_mm":      rp["MAE_mm"],
            "P2P_RMSE_mm":     rp["RMSE_mm"],
            "P2P_P90_mm":      rp["P90_mm"],
            "Contour_MAE_mm":  rc["Contour_MAE_mm"],
            "Contour_RMSE_mm": rc["Contour_RMSE_mm"],
            "Contour_P90_mm":  rc["Contour_P90_mm"],
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(base_out / "p2p_vs_contour_fgoekf_comparison.csv", index=False)
    comp_df.to_csv(base_out / "p2p_vs_contour_comparison.csv", index=False)
    comp_df.to_csv(fgo_root  / "fgoekf_p2p_and_contour_summary.csv", index=False)

    print("\n" + "=" * 90)
    print("BẢNG TỔNG HỢP SO SÁNH P2P & CONTOUR (mm):")
    print(comp_df.to_string(index=False))
    print("=" * 90)
    print(f"\n[HOÀN TẤT] Kết quả:")
    print(f"  P2P     : {p2p_root.resolve()}")
    print(f"  Contour : {contour_root.resolve()}")
    print(f"  FGO_EKF : {fgo_root.resolve()}")
    print(f"  So sánh : {(base_out / 'p2p_vs_contour_fgoekf_comparison.csv').resolve()}")


if __name__ == "__main__":
    main()
