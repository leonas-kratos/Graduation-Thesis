#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tái tạo TOÀN BỘ 12 đồ thị (Quỹ đạo 2D P2P, Quỹ đạo 2D Contour, CDF P2P, CDF Contour)
cho cả 3 kịch bản quỹ đạo, chuẩn hóa 100% sang đơn vị MÉT (m).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Cấu hình font và hiển thị Unicode
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent

METHOD_STYLES = {
    "SF-EKF":                   ("#3498db", "-.",  1.8),
    "CNN-EKF":                  ("#e67e22", "--",  2.0),
    "KalmanNet":                ("#9b59b6", ":",   2.0),
    "Pure-FGO (Không EKF)":     ("#e74c3c", "--",  2.2),
    "FGO-EKF (Đề xuất)":        ("#27ae60", "-",   2.5),
}

METHOD_COLS = {
    "SF-EKF":                   ("SF-EKF_X", "SF-EKF_Y", "SF-EKF_Err"),
    "CNN-EKF":                  ("CNN-EKF_X", "CNN-EKF_Y", "CNN-EKF_Err"),
    "KalmanNet":                ("KalmanNet_X", "KalmanNet_Y", "KalmanNet_Err"),
    "Pure-FGO (Không EKF)":     ("Pure-FGO_Không_EKF_X", "Pure-FGO_Không_EKF_Y", "Pure-FGO_Không_EKF_Err"),
    "FGO-EKF (Đề xuất)":        ("FGO-EKF_Đề_xuất_X", "FGO-EKF_Đề_xuất_Y", "FGO-EKF_Đề_xuất_Err"),
}

ANCHORS = {
    "A1": np.array([0.0, 0.0]) / 1000.0,
    "A2": np.array([0.0, 5909.0]) / 1000.0,
    "A3": np.array([10236.0, 5909.0]) / 1000.0,
    "A4": np.array([10236.0, 0.0]) / 1000.0,
}

def dist_to_segment(p, a, b):
    ab = b - a
    norm_ab = np.linalg.norm(ab)
    if norm_ab == 0:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / (norm_ab ** 2), 0.0, 1.0)
    proj = a + t * ab
    return np.linalg.norm(p - proj)

def dist_to_rect(p, P1, P2, P3, P4, P5=None):
    p_np = np.asarray(p, dtype=np.float64)
    if P5 is not None:
        d1 = dist_to_segment(p_np, P1, P2)
        d2 = dist_to_segment(p_np, P2, P3)
        d3 = dist_to_segment(p_np, P3, P4)
        d4 = dist_to_segment(p_np, P4, P5)
        return min(d1, d2, d3, d4)

    x, y = p_np[0], p_np[1]
    x_min, x_max = min(P1[0], P2[0]), max(P1[0], P2[0])
    y_min, y_max = min(P1[1], P3[1]), max(P1[1], P3[1])

    d_bottom = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_min)**2)
    d_top    = np.sqrt((x - np.clip(x, x_min, x_max))**2 + (y - y_max)**2)
    d_left   = np.sqrt((x - x_min)**2 + (y - np.clip(y, y_min, y_max))**2)
    d_right  = np.sqrt((x - x_max)**2 + (y - np.clip(y, y_min, y_max))**2)
    return min(d_bottom, d_top, d_left, d_right)

CONFIGS = {
    "Square": {
        "name": "Quỹ đạo Vuông (2,40 × 3,62 m)",
        "csv": BASE_DIR / "result/Moving/Point_to_Point/Square/trajectory_estimates.csv",
        "p1": np.array([6163.0, 789.0]) / 1000.0,
        "p2": np.array([8563.0, 789.0]) / 1000.0,
        "p3": np.array([8563.0, 4407.0]) / 1000.0,
        "p4": np.array([6163.0, 4407.0]) / 1000.0,
        "p5": None,
        "gt_dim": "2,40 × 3,62 m",
        "p2p_cdf_img": "square_error_cdf.png",
        "ctr_cdf_img": "square_contour_error_cdf.png",
        "p2p_traj_img": "square_trajectory_2d.png",
        "ctr_traj_img": "square_contour_trajectory_2d.png",
        "p2p_dir": BASE_DIR / "result/Moving/Point_to_Point/Square",
        "ctr_dir": BASE_DIR / "result/Moving/Contour/Square",
    },
    "Rectangle": {
        "name": "Quỹ đạo Chữ nhật (8,29 × 3,61 m - Bàn cản)",
        "csv": BASE_DIR / "result/Moving/Point_to_Point/Rectangle/trajectory_estimates.csv",
        "p1": np.array([301.0, 789.0]) / 1000.0,
        "p2": np.array([8595.0, 789.0]) / 1000.0,
        "p3": np.array([8595.0, 4398.0]) / 1000.0,
        "p4": np.array([301.0, 4398.0]) / 1000.0,
        "p5": None,
        "gt_dim": "8,29 × 3,61 m",
        "p2p_cdf_img": "rectangle_error_cdf.png",
        "ctr_cdf_img": "rectangle_contour_error_cdf.png",
        "p2p_traj_img": "rectangle_trajectory_2d.png",
        "ctr_traj_img": "rectangle_contour_trajectory_2d.png",
        "p2p_dir": BASE_DIR / "result/Moving/Point_to_Point/Rectangle",
        "ctr_dir": BASE_DIR / "result/Moving/Contour/Rectangle",
    },
    "Board_Rectangle": {
        "name": "Quỹ đạo Chữ nhật (Vật cản tấm bảng NLOS 3&4)",
        "csv": BASE_DIR / "result/Moving/Point_to_Point/Board_Rectangle/trajectory_estimates.csv",
        "p1": np.array([301.0, 789.0]) / 1000.0,
        "p2": np.array([6331.0, 789.0]) / 1000.0,
        "p3": np.array([6191.0, 4229.0]) / 1000.0,
        "p4": np.array([211.0, 4099.0]) / 1000.0,
        "p5": np.array([431.0, 849.0]) / 1000.0,
        "gt_dim": "6,03 × 3,44 m",
        "p2p_cdf_img": "board_rectangle_error_cdf.png",
        "ctr_cdf_img": "board_rectangle_contour_error_cdf.png",
        "p2p_traj_img": "board_rectangle_trajectory_2d.png",
        "ctr_traj_img": "board_rectangle_contour_trajectory_2d.png",
        "p2p_dir": BASE_DIR / "result/Moving/Point_to_Point/Board_Rectangle",
        "ctr_dir": BASE_DIR / "result/Moving/Contour/Board_Rectangle",
    },
}

THEORY_IMG_DIR = BASE_DIR / "Theory/images"
THEORY_IMG_DIR.mkdir(parents=True, exist_ok=True)

def generate_all_plots():
    for key, cfg in CONFIGS.items():
        print(f"\n=======================================================")
        print(f" Đang xử lý: {cfg['name']}")
        print(f"=======================================================")
        df = pd.read_csv(cfg["csv"])

        p2p_errors_m = {}
        contour_errors_m = {}
        positions_m = {}

        gt_x_m = df["GT_X"].values / 1000.0
        gt_y_m = df["GT_Y"].values / 1000.0

        for m_name, (col_x, col_y, col_err) in METHOD_COLS.items():
            err_p2p = df[col_err].values / 1000.0
            p2p_errors_m[m_name] = err_p2p

            pos_m = np.column_stack([df[col_x].values / 1000.0, df[col_y].values / 1000.0])
            positions_m[m_name] = pos_m

            err_ctr = np.array([dist_to_rect(p, cfg["p1"], cfg["p2"], cfg["p3"], cfg["p4"], cfg["p5"]) for p in pos_m])
            contour_errors_m[m_name] = err_ctr

        # ── 1. Đồ thị Quỹ đạo 2D Point-to-Point (m) ─────────────────────────
        plt.figure(figsize=(11, 6.5), dpi=300)
        plt.plot([0, 10.236, 10.236, 0, 0], [0, 0, 5.909, 5.909, 0], "k--", alpha=0.3, label="Phòng 315-G2")
        for aid, pa in ANCHORS.items():
            plt.scatter(pa[0], pa[1], marker="^", s=180, c="red", edgecolors="black", zorder=5)
            plt.text(pa[0] + 0.12, pa[1] + 0.12, aid, fontsize=9.5, weight="bold", color="darkred")

        if cfg["p5"] is not None:
            rect_x = [cfg["p1"][0], cfg["p2"][0], cfg["p3"][0], cfg["p4"][0], cfg["p5"][0]]
            rect_y = [cfg["p1"][1], cfg["p2"][1], cfg["p3"][1], cfg["p4"][1], cfg["p5"][1]]
        else:
            rect_x = [cfg["p1"][0], cfg["p2"][0], cfg["p3"][0], cfg["p4"][0], cfg["p1"][0]]
            rect_y = [cfg["p1"][1], cfg["p2"][1], cfg["p3"][1], cfg["p4"][1], cfg["p1"][1]]

        gt_label = f"Ground Truth ({cfg['gt_dim']})"
        plt.plot(rect_x, rect_y, "k-", linewidth=3.2, label=gt_label, zorder=4)

        for name, pos in positions_m.items():
            col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
            plt.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls, linewidth=lw, label=name)

        plt.title(f"Quỹ đạo 2D (Point-to-Point) – {cfg['name']}", fontsize=13, weight="bold", pad=12)
        plt.xlabel("Tọa độ X (m)", fontsize=11)
        plt.ylabel("Tọa độ Y (m)", fontsize=11)
        plt.xlim(-0.5, 11.0); plt.ylim(-0.5, 6.5)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="upper right", framealpha=0.9, fontsize=8)
        plt.tight_layout()

        p2p_traj_path = THEORY_IMG_DIR / cfg["p2p_traj_img"]
        plt.savefig(p2p_traj_path, dpi=300)
        plt.savefig(cfg["p2p_dir"] / "trajectory_2d_comparison.png", dpi=300)
        plt.close()
        print(f"  [+] Đã lưu Quỹ đạo P2P (m): {p2p_traj_path}")

        # ── 2. Đồ thị Quỹ đạo 2D Contour (m) ─────────────────────────────────
        plt.figure(figsize=(11, 6.5), dpi=300)
        plt.plot([0, 10.236, 10.236, 0, 0], [0, 0, 5.909, 5.909, 0], "k--", alpha=0.3, label="Phòng 315-G2")
        for aid, pa in ANCHORS.items():
            plt.scatter(pa[0], pa[1], marker="^", s=180, c="red", edgecolors="black", zorder=5)
            plt.text(pa[0] + 0.12, pa[1] + 0.12, aid, fontsize=9.5, weight="bold", color="darkred")

        ct_label = f"Đường bao danh định ({cfg['gt_dim']})"
        plt.plot(rect_x, rect_y, "k-", linewidth=3.5, label=ct_label, zorder=4)

        for name, pos in positions_m.items():
            col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
            plt.plot(pos[:, 0], pos[:, 1], color=col, linestyle=ls, linewidth=lw, label=name)

        plt.title(f"Bám chu vi 2D (Contour) – {cfg['name']}", fontsize=13, weight="bold", pad=12)
        plt.xlabel("X (m)", fontsize=11); plt.ylabel("Y (m)", fontsize=11)
        plt.xlim(-0.5, 11.0); plt.ylim(-0.5, 6.5)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="upper right", framealpha=0.9, fontsize=8)
        plt.tight_layout()

        ctr_traj_path = THEORY_IMG_DIR / cfg["ctr_traj_img"]
        plt.savefig(ctr_traj_path, dpi=300)
        plt.savefig(cfg["ctr_dir"] / "contour_trajectory_2d.png", dpi=300)
        plt.close()
        print(f"  [+] Đã lưu Quỹ đạo Contour (m): {ctr_traj_path}")

        # ── 3. Đồ thị CDF Sai số P2P (m) ────────────────────────────────────
        plt.figure(figsize=(9, 6), dpi=300)
        for name, err in p2p_errors_m.items():
            col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
            s = np.sort(err)
            cdf = np.arange(1, len(s) + 1) / len(s)
            rmse_v = np.sqrt(np.mean(err**2))
            med_v  = np.median(err)
            plt.plot(s, cdf, color=col, linestyle=ls, linewidth=2.2,
                     label=f"{name} (Med: {med_v:.3f} m, RMSE: {rmse_v:.3f} m)")

        plt.title(f"CDF Sai số P2P – {cfg['name']}", fontsize=13, weight="bold", pad=12)
        plt.xlabel("Sai số Point-to-Point (m)", fontsize=11)
        plt.ylabel("P(Sai số ≤ x)", fontsize=11)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
        plt.tight_layout()

        p2p_cdf_path = THEORY_IMG_DIR / cfg["p2p_cdf_img"]
        plt.savefig(p2p_cdf_path, dpi=300)
        plt.savefig(cfg["p2p_dir"] / "p2p_error_cdf.png", dpi=300)
        plt.savefig(cfg["p2p_dir"] / "error_cdf_distribution.png", dpi=300)
        plt.close()
        print(f"  [+] Đã lưu CDF P2P (m): {p2p_cdf_path}")

        # ── 4. Đồ thị CDF Sai số Contour (m) ────────────────────────────────
        plt.figure(figsize=(9, 6), dpi=300)
        for name, err in contour_errors_m.items():
            col, ls, lw = METHOD_STYLES.get(name, ("#1abc9c", "-", 1.5))
            s = np.sort(err)
            cdf = np.arange(1, len(s) + 1) / len(s)
            rmse_v = np.sqrt(np.mean(err**2))
            med_v  = np.median(err)
            plt.plot(s, cdf, color=col, linestyle=ls, linewidth=2.2,
                     label=f"{name} (Med: {med_v:.3f} m, RMSE: {rmse_v:.3f} m)")

        plt.title(f"CDF Sai số Contour – {cfg['name']}", fontsize=13, weight="bold", pad=12)
        plt.xlabel("Sai số vuông góc tới chu vi (m)", fontsize=11)
        plt.ylabel("P(Sai số ≤ x)", fontsize=11)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
        plt.tight_layout()

        ctr_cdf_path = THEORY_IMG_DIR / cfg["ctr_cdf_img"]
        plt.savefig(ctr_cdf_path, dpi=300)
        plt.savefig(cfg["ctr_dir"] / "contour_error_cdf.png", dpi=300)
        plt.close()
        print(f"  [+] Đã lưu CDF Contour (m): {ctr_cdf_path}")

    print("\n[THÀNH CÔNG] Toàn bộ 12 đồ thị (Quỹ đạo 2D và CDF) đã được đồng bộ 100% sang đơn vị MÉT (m)!")

if __name__ == "__main__":
    generate_all_plots()
