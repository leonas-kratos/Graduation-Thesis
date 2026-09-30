#!/usr/bin/env python3
"""
run_fgoekf_evaluation.py
========================
Đánh giá hoàn chỉnh FGO-EKF vs CC-EKF và 4 baseline.
Xuất đầy đủ:
  - Point-to-Point (P2P Euclidean Error) + timestamp trục thời gian
  - Contour (Cross-Track Error tới chu vi hình học)
  - CSV trajectory_estimates.csv có cột time_sec đệ quy từ timestamp thực
  - Bảng tổng hợp p2p_vs_contour_comparison.csv

Phương pháp (6 tổng):
  1. Baseline EKF
  2. EKF + SF
  3. KalmanNet (IEEE TSP 2022)
  4. CNN-SF-EKF (Không Consensus)
  5. CC-EKF   (Đề xuất: Có Consensus)
  6. FGO-EKF  (Đề xuất 2: GDOP + Factor Graph)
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
    from run_ccekf_evaluation import (
        get_path, parse_setup_file,
        load_cycles_with_features,
        build_straight_training_data,
        train_ccekf_model,
        build_loop_ground_truth,
        run_lse_tracking,
        run_ccekf_tracking,
        dist_to_rect,
        PHY_COLS, CIR_COLS, FEATURE_COLS, N_IN,
    )
    from exp_kalmannet import GRUKalmanNet, train_kalmannet, run_kalmannet_trajectory
    HAS_ORIGINAL = True
except ImportError as e:
    HAS_ORIGINAL = False
    print(f"[WARN] Import lỗi: {e}")

from fgo_ekf import run_fgoekf_tracking, compute_gdop
from scipy.optimize import least_squares as scipy_least_squares

SEED = 456
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

# ── Style cho 6 phương pháp ─────────────────────────────────────────────────
METHOD_STYLES = {
    "1. Baseline EKF":                      ("#e74c3c", "--",  1.5),
    "2. EKF + SF":                          ("#3498db", "-.",  1.7),
    "3. KalmanNet (IEEE TSP 2022)":         ("#9b59b6", ":",   1.9),
    "4. CNN-SF-EKF (Không Consensus)":      ("#e67e22", "--",  2.0),
    "5. CC-EKF (Đề xuất: Có Consensus)":    ("#27ae60", "-",   2.5),
    "6. FGO-EKF (Đề xuất 2: GDOP+Graph)":  ("#c0392b", "-",   2.8),
}


# ─────────────────────────────────────────────────────────────────────────────
# LSE full 4 anchor – khởi tạo vị trí dùng đồng thời tất cả anchor
# ─────────────────────────────────────────────────────────────────────────────

def solve_lse_full(anchor_keys, anchors, ranges_2d):
    """
    Nonlinear LSE dùng đồng thời toàn bộ N anchor (không ưu tiên anchor nào).
    Warm-start từ centroid có-trọng-số nghịch-đảo-range (điểm gần → tin hơn).

    Hàm gốc solve_linear_lse() chỉ dùng anchor_keys[0] làm điểm tham chiếu
    (linearization point), các anchor còn lại tính hiệu range so với anchor 0.
    → Khi anchor 0 bị NLOS hoặc ở góc không thuận lợi, sai số khởi tạo rất lớn.

    Hàm này thay bằng:
      x* = argmin Σ_i ( ||x - p_i|| - r_i )²
    tối ưu bằng Levenberg-Marquardt trên toàn bộ anchor.
    """
    # Warm-start: centroid có trọng số 1/r_i (anchor gần → trọng số cao hơn)
    w = np.array([1.0 / max(1.0, ranges_2d[k]) for k in anchor_keys])
    w /= w.sum()
    x0 = sum(w[i] * anchors[k] for i, k in enumerate(anchor_keys))

    def residuals(p):
        return [np.linalg.norm(p - anchors[k]) - ranges_2d[k] for k in anchor_keys]

    try:
        res = scipy_least_squares(residuals, x0, method="lm", max_nfev=200)
        return res.x
    except Exception:
        # Fallback: centroid đơn giản
        return np.mean([anchors[k] for k in anchor_keys], axis=0)


def run_lse_full_tracking(cycles, anchor_keys, anchors):
    """
    Chạy LSE full 4 anchor cho toàn bộ cycles.
    Thay thế run_lse_tracking() gốc (vốn dùng solve_linear_lse với 1 anchor tham chiếu).
    Mỗi cycle: warm-start từ kết quả cycle trước (không phải cold-start từ linear approx).
    """
    positions = []
    prev_pos  = None
    for c in cycles:
        r2d  = c["ranges_2d"]
        x0   = prev_pos if prev_pos is not None else solve_lse_full(anchor_keys, anchors, r2d)

        def residuals(p, _r2d=r2d):
            return [np.linalg.norm(p - anchors[k]) - _r2d[k] for k in anchor_keys]

        try:
            res      = scipy_least_squares(residuals, x0, method="lm", max_nfev=100)
            p_est    = res.x
        except Exception:
            p_est    = x0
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
    closed = loop_info.get("closed", True)
    rect_x = [P1[0], P2[0], P3[0], P4[0]] + ([P1[0]] if closed else [])
    rect_y = [P1[1], P2[1], P3[1], P4[1]] + ([P1[1]] if closed else [])
    gt_label = f"Ground Truth ({int(loop_info['dim_x'])}×{int(loop_info['dim_y'])} mm)"
    if not closed:
        gt_label += " [hở]"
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
    labels = list(methods_dict.keys())

    contour_errors = {
        name: np.array([dist_to_rect(p, P1, P2, P3, P4) for p in pos])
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
    closed = loop_info.get("closed", True)
    rect_x = [P1[0], P2[0], P3[0], P4[0]] + ([P1[0]] if closed else [])
    rect_y = [P1[1], P2[1], P3[1], P4[1]] + ([P1[1]] if closed else [])
    ct_label = f"Đường bao danh định ({int(loop_info['dim_x'])}×{int(loop_info['dim_y'])} mm)"
    if not closed:
        ct_label += " [hở]"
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
    print("   FGO-EKF EVALUATION  –  P2P & Contour với 6 phương pháp")
    print("   (Factor Graph + GDOP + CNN Bias + LOS-Consensus)")
    print("=" * 90)

    if not HAS_ORIGINAL:
        print("[ERROR] Thiếu run_ccekf_evaluation.py hoặc exp_kalmannet.py.")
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

    # Đánh dấu quỹ đạo nào khép kín (closed=True) hay hở (closed=False).
    # Board Rectangle: robot đi p1→p2→p3→p4 rồi dừng, KHÔNG quay về p1.
    square_info["closed"] = True
    rect_info["closed"]   = True
    board_info["closed"]  = False   # ← hình thang hở, không nối p4→p1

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

    ccekf_model = train_ccekf_model(X_tr, y_tr_raw, scaler)
    print(f"  -> CNN: {ccekf_model.count_params():,} params")

    # ── [2/5] KalmanNet ─────────────────────────────────────────────────────
    print("\n[2/5] Huấn luyện GRU-KalmanNet (IEEE TSP 2022)...")
    knet_model = GRUKalmanNet(n_anchors=len(anchor_keys), state_dim=2, hidden_dim=64)
    train_kalmannet(knet_model, cycles_straight, anchor_keys, anchors,
                    straight_info, epochs=80, lr=1e-3)
    print("  -> KalmanNet sẵn sàng.")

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

        # Khởi tạo vị trí bằng LSE full 4 anchor tại cycle đầu tiên của quỹ đạo
        # (không dùng run_lse_tracking gốc vì nó linearize quanh anchor_keys[0])
        init_pos = solve_lse_full(anchor_keys, anchors,
                                  cycles[loop_idx[0]]["ranges_2d"])

        # ── Chạy 6 phương pháp ───────────────────────────────────────────────
        print(f"  Đang tính 6 phương pháp...")
        pos_base   = run_ccekf_tracking(cycles, anchor_keys, anchors, init_pos,
                                        model=None, scaler=None,
                                        use_sf=False, use_consensus=False)[loop_idx]
        pos_sf     = run_ccekf_tracking(cycles, anchor_keys, anchors, init_pos,
                                        model=None, scaler=None,
                                        use_sf=True,  use_consensus=False)[loop_idx]
        pos_knet   = run_kalmannet_trajectory(knet_model, cycles, anchor_keys,
                                              anchors, init_pos)[loop_idx]
        pos_nocons = run_ccekf_tracking(cycles, anchor_keys, anchors, init_pos,
                                        model=ccekf_model, scaler=scaler,
                                        use_sf=True, use_consensus=False,
                                        prioritize_los=False)[loop_idx]
        pos_ccekf  = run_ccekf_tracking(cycles, anchor_keys, anchors, init_pos,
                                        model=ccekf_model, scaler=scaler,
                                        use_sf=True, use_consensus=True,
                                        prioritize_los=True)[loop_idx]
        pos_fgo    = run_fgoekf_tracking(
                        cycles, anchor_keys, anchors, init_pos,
                        model=ccekf_model, scaler=scaler,
                        window_size=5, n_gn_iter=4, use_gdop=True,
                     )[loop_idx]

        methods = {
            "1. Baseline EKF":                     pos_base,
            "2. EKF + SF":                         pos_sf,
            "3. KalmanNet (IEEE TSP 2022)":        pos_knet,
            "4. CNN-SF-EKF (Không Consensus)":     pos_nocons,
            "5. CC-EKF (Đề xuất: Có Consensus)":   pos_ccekf,
            "6. FGO-EKF (Đề xuất 2: GDOP+Graph)": pos_fgo,
        }

        # ── In bảng nhanh ────────────────────────────────────────────────────
        print(f"  {'Method':<46} {'P2P MAE':>9} {'P2P RMSE':>9} {'CTR MAE':>9} {'CTR RMSE':>9}")
        print(f"  {'-'*84}")
        P1c, P2c, P3c, P4c = loop_info["p1"], loop_info["p2"], loop_info["p3"], loop_info["p4"]
        for name, pos in methods.items():
            e_p2p = np.linalg.norm(pos - gt_loop, axis=1)
            e_ctr = np.array([dist_to_rect(p, P1c, P2c, P3c, P4c) for p in pos])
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
