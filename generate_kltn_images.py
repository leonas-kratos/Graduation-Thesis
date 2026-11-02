#!/usr/bin/env python3
"""
generate_kltn_images.py
Tạo lại bộ ảnh chuẩn cho khóa luận KLTN (CNN-EKF):
1. fig_trajectories_2d.png
2. fig_cdf_p2p_contour.png
3. fig_position_xy_time.png
4. fig_error_comparisons_time.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(".")
KLTN_IMG = ROOT / "KLTN/images"
KLTN_IMG.mkdir(parents=True, exist_ok=True)

TRAJ_FILES = {
    "Square": ROOT / "result/Moving/Point_to_Point/Square/trajectory_estimates.csv",
    "Rectangle": ROOT / "result/Moving/Point_to_Point/Rectangle/trajectory_estimates.csv",
    "Board_Rectangle": ROOT / "result/Moving/Point_to_Point/Board_Rectangle/trajectory_estimates.csv",
}

TRAJ_TITLES = {
    "Square": "Quỹ đạo 1 (2,4 m × 3,6 m)",
    "Rectangle": "Quỹ đạo 2 (8,3 m × 3,6 m)",
    "Board_Rectangle": "Quỹ đạo 3 (6,0 m × 3,4 m)",
}

ANCHORS = {
    "A1 (0, 0)": np.array([0.0, 0.0]),
    "A2 (0, 5.91)": np.array([0.0, 5.909]),
    "A3 (10.24, 5.91)": np.array([10.236, 5.909]),
    "A4 (10.24, 0)": np.array([10.236, 0.0]),
}

TRAJ_WAYPOINTS = {
    "Square": [
        ("P1", np.array([6163, 789]) * 0.001),
        ("P2", np.array([8563, 789]) * 0.001),
        ("P3", np.array([8563, 4407]) * 0.001),
        ("P4", np.array([6163, 4407]) * 0.001),
    ],
    "Rectangle": [
        ("P1", np.array([301, 789]) * 0.001),
        ("P2", np.array([8595, 789]) * 0.001),
        ("P3", np.array([8595, 4398]) * 0.001),
        ("P4", np.array([301, 4398]) * 0.001),
    ],
    "Board_Rectangle": [
        ("P1", np.array([301, 789]) * 0.001),
        ("P2", np.array([6331, 789]) * 0.001),
        ("P3", np.array([6191, 4229]) * 0.001),
        ("P4", np.array([211, 4099]) * 0.001),
        ("P5", np.array([431, 849]) * 0.001),
    ],
}

METHODS = [
    ("Baseline EKF", "SF-EKF", "#e74c3c", 1.5, 0.8),
    ("CNN-EKF (Đề xuất)", "CNN-EKF", "#27ae60", 2.2, 0.95),
]

MM2M = 0.001
MM2CM = 0.1

def dist_to_segment(p, a, b):
    ab = b - a
    ab_len_sq = np.dot(ab, ab)
    if ab_len_sq < 1e-9:
        return np.linalg.norm(p - a)
    t = max(0.0, min(1.0, np.dot(p - a, ab) / ab_len_sq))
    return np.linalg.norm(p - (a + t * ab))

def calc_contour_err_cm(pts_m, wps):
    poly = [w[1] * 1000.0 for w in wps]
    if len(poly) > 0 and not np.allclose(poly[0], poly[-1]):
        poly.append(poly[0])
    errs = []
    for p in pts_m * 1000.0:
        d_min = min(dist_to_segment(p, poly[j], poly[j+1]) for j in range(len(poly)-1))
        errs.append(d_min * MM2CM)
    return np.array(errs)

def load_data():
    data = {}
    for tn, path in TRAJ_FILES.items():
        df = pd.read_csv(path)
        # Bỏ đoạn xoay cuối ở Quỹ đạo 2: time_sec <= 110.0s
        if tn == "Rectangle":
            df = df[df["time_sec"] <= 110.0].copy()
            
        t = df["time_sec"].values
        gt = df[["GT_X", "GT_Y"]].values
        gt_m = gt * MM2M
        
        rec = {"time": t, "gt_m": gt_m}
        for lab, col, color, lw, alpha in METHODS:
            est = df[[f"{col}_X", f"{col}_Y"]].values
            est_m = est * MM2M
            p2p_cm = np.linalg.norm(est - gt, axis=1) * MM2CM
            contour_cm = calc_contour_err_cm(est_m, TRAJ_WAYPOINTS[tn])
            rec[lab] = {
                "est_m": est_m,
                "ex_m": (est[:, 0] - gt[:, 0]) * MM2M,
                "ey_m": (est[:, 1] - gt[:, 1]) * MM2M,
                "p2p_cm": p2p_cm,
                "contour_cm": contour_cm,
            }
        data[tn] = rec
    return data

def plot_fig_trajectories_2d(data):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=250)
    sub_tags = ["(a)", "(b)", "(c)"]
    for idx, (tn, rec) in enumerate(data.items()):
        ax = axes[idx]
        gt_m = rec["gt_m"]
        ax.plot([0, 10.236, 10.236, 0, 0], [0, 0, 5.909, 5.909, 0],
                color="#7f8c8d", ls=":", lw=1.2, alpha=0.7, zorder=1)
        ax.plot(gt_m[:, 0], gt_m[:, 1], "k--", lw=2.2, label="Tham chiếu (GT)", zorder=4)
        
        for wname, wpos in TRAJ_WAYPOINTS.get(tn, []):
            color = "#d35400" if wname in ["P1", "P5"] else "black"
            ax.plot(wpos[0], wpos[1], "o", color=color, ms=6, markeredgecolor="white", mew=1.0, zorder=6)
            dx = 0.24 if "2" in wname or "3" in wname else -0.35
            dy = -0.35 if "1" in wname or "2" in wname or "5" in wname else 0.24
            if tn == "Board_Rectangle" and wname == "P5":
                dx, dy = 0.35, 0.22
            ax.text(wpos[0] + dx, wpos[1] + dy, wname, fontsize=8.5, weight="bold", color=color, zorder=7,
                    bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor=color, alpha=0.88))
                    
        for lab, col, color, lw, alpha in METHODS:
            est_m = rec[lab]["est_m"]
            ax.plot(est_m[:, 0], est_m[:, 1], color=color, lw=lw, alpha=alpha, label=lab, zorder=5 if "CNN" in lab else 2)
            
        for aname, apos in ANCHORS.items():
            ax.plot(apos[0], apos[1], "^", color="#c0392b", ms=9.5, markeredgecolor="black", zorder=8)
            dy_anc = 0.26 if apos[1] > 3.0 else -0.42
            ax.text(apos[0], apos[1] + dy_anc, aname, fontsize=8, ha="center", weight="bold", color="#962d22")
            
        ax.set_xlim(-1.0, 11.4)
        ax.set_ylim(-0.9, 7.1)
        ax.set_aspect("equal")
        ax.grid(True, ls="--", alpha=0.4)
        ax.set_title(TRAJ_TITLES[tn], fontsize=11.5, weight="bold", pad=8)
        ax.set_xlabel("Tọa độ X (m)", fontsize=10.5, weight="bold")
        if idx == 0:
            ax.set_ylabel("Tọa độ Y (m)", fontsize=10.5, weight="bold")
        ax.text(0.03, 0.92, sub_tags[idx], transform=ax.transAxes, fontsize=12, weight="bold",
                bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=8.2, framealpha=0.92)
        
    fig.tight_layout()
    fig.savefig(KLTN_IMG / "fig_trajectories_2d.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved: KLTN/images/fig_trajectories_2d.png")

def plot_fig_position_xy_time(data):
    fig, axes = plt.subplots(3, 2, figsize=(15, 10.5), dpi=220)
    sub_tags = [["(a)", "(b)"], ["(c)", "(d)"], ["(e)", "(f)"]]
    for r, (tn, rec) in enumerate(data.items()):
        t = rec["time"]
        gt_m = rec["gt_m"]
        
        # X
        ax_x = axes[r, 0]
        ax_x.plot(t, gt_m[:, 0], "k--", lw=2.0, label="Tham chiếu (GT)", zorder=5)
        for lab, col, color, lw, alpha in METHODS:
            ax_x.plot(t, rec[lab]["est_m"][:, 0], color=color, lw=lw, alpha=alpha, label=lab)
        ax_x.set_ylabel(f"{TRAJ_TITLES[tn]}\nTọa độ $x(t)$ (m)", fontsize=10, weight="bold")
        ax_x.text(0.02, 0.88, sub_tags[r][0], transform=ax_x.transAxes, fontsize=10.5, weight="bold",
                  bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_x.grid(True, ls="--", alpha=0.4)
        if r == 2: ax_x.set_xlabel("Thời gian (s)", fontsize=10.5)
        ax_x.legend(loc="upper right", fontsize=8, framealpha=0.9)
        
        # Y
        ax_y = axes[r, 1]
        ax_y.plot(t, gt_m[:, 1], "k--", lw=2.0, label="Tham chiếu (GT)", zorder=5)
        for lab, col, color, lw, alpha in METHODS:
            ax_y.plot(t, rec[lab]["est_m"][:, 1], color=color, lw=lw, alpha=alpha, label=lab)
        ax_y.set_ylabel(f"Tọa độ $y(t)$ (m)", fontsize=10, weight="bold")
        ax_y.text(0.02, 0.88, sub_tags[r][1], transform=ax_y.transAxes, fontsize=10.5, weight="bold",
                  bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
        ax_y.grid(True, ls="--", alpha=0.4)
        if r == 2: ax_y.set_xlabel("Thời gian (s)", fontsize=10.5)
        ax_y.legend(loc="upper right", fontsize=8, framealpha=0.9)
        
    fig.tight_layout()
    fig.savefig(KLTN_IMG / "fig_position_xy_time.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved: KLTN/images/fig_position_xy_time.png")

def plot_fig_error_comparisons_time(data):
    fig, axes = plt.subplots(3, 3, figsize=(18, 10.5), dpi=220)
    sub_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"], ["(g)", "(h)", "(i)"]]
    for r, (tn, rec) in enumerate(data.items()):
        t = rec["time"]
        for c, (err_key, err_title, unit) in enumerate([
            ("ex_m", "Sai số $e_x(t)$ (m)", "m"),
            ("ey_m", "Sai số $e_y(t)$ (m)", "m"),
            ("contour_cm", "Sai số Contour $e_{\\text{contour}}(t)$ (cm)", "cm"),
        ]):
            ax = axes[r, c]
            for lab, col, color, lw, alpha in METHODS:
                val = rec[lab][err_key]
                ax.plot(t, val, color=color, lw=lw, alpha=alpha, label=lab)
            if c < 2:
                ax.axhline(0, color="black", ls=":", lw=1.0)
            ax.set_ylabel(f"{TRAJ_TITLES[tn]}\n{err_title}", fontsize=9.5, weight="bold")
            ax.text(0.02, 0.88, sub_tags[r][c], transform=ax.transAxes, fontsize=10.5, weight="bold",
                      bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9), zorder=10)
            ax.grid(True, ls="--", alpha=0.4)
            if r == 2: ax.set_xlabel("Thời gian (s)", fontsize=10.5)
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
            
    fig.tight_layout()
    fig.savefig(KLTN_IMG / "fig_error_comparisons_time.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved: KLTN/images/fig_error_comparisons_time.png")

def plot_fig_cdf_p2p_contour(data):
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5), dpi=220)
    sub_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]
    for row, (err_key, ttl) in enumerate([("p2p_cm", "Sai số P2P"), ("contour_cm", "Sai số Contour")]):
        for idx, (tn, rec) in enumerate(data.items()):
            ax = axes[row, idx]
            xmax = 0.0
            for lab, col, color, lw, alpha in METHODS:
                val = np.sort(rec[lab][err_key])
                cdf = np.linspace(0, 1, len(val))
                ax.plot(val, cdf, color=color, lw=lw, label=lab)
                xmax = max(xmax, np.percentile(val, 99))
            ax.axhline(0.5, c="gray", ls="--", lw=0.9)
            ax.axhline(0.95, c="k", ls="--", lw=0.9)
            ax.set_xlim(0, max(xmax * 1.05, 30.0))
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{sub_tags[row][idx]} {ttl} CDF: {TRAJ_TITLES[tn]}", weight="bold", fontsize=11)
            ax.set_xlabel(f"{ttl} (cm)", fontsize=10)
            if idx == 0:
                ax.set_ylabel("Xác suất tích lũy", fontsize=10.5, weight="bold")
            ax.grid(True, ls="--", alpha=0.4)
            ax.legend(fontsize=8.5, loc="lower right")
            
    fig.tight_layout()
    fig.savefig(KLTN_IMG / "fig_cdf_p2p_contour.png", bbox_inches="tight")
    plt.close(fig)
    print("[+] Saved: KLTN/images/fig_cdf_p2p_contour.png")

if __name__ == "__main__":
    D = load_data()
    plot_fig_trajectories_2d(D)
    plot_fig_position_xy_time(D)
    plot_fig_error_comparisons_time(D)
    plot_fig_cdf_p2p_contour(D)
    print("[✓] All figures generated and updated in KLTN/images/!")
